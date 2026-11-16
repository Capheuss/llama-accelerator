#include "dp_accel_dma.h"
#include <cstring>
#include <limits>
#include <algorithm>

using namespace sc_core;
constexpr unsigned DpAccelDma::end_batch_; // C++14 storage for sc_fifo::write's const reference.

static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559,
              "The register ABI requires IEEE 754 binary32 float");
static_assert(ACCEL_LOCAL_INPUT_BYTES + (ACCEL_MAX_BLOCKS + 2 * ACCEL_MAX_ROWS + 2) * sizeof(float) +
              6 * sizeof(unsigned) <
              216u * 36u * 1024u / 8u, "Accelerator storage exceeds the BRAM budget");

static_assert(ACCEL_BATCH_X + ACCEL_MAX_ROWS * ACCEL_WEIGHT_BANK_BYTES <= ACCEL_BATCH_OUT,
              "Compact batch weights overlap the output buffer");

namespace {
std::uint32_t read_le32(const unsigned char *data) {
    return std::uint32_t(data[0]) | (std::uint32_t(data[1]) << 8) |
           (std::uint32_t(data[2]) << 16) | (std::uint32_t(data[3]) << 24);
}
void write_le32(unsigned char *data, std::uint32_t value) {
    for (unsigned i = 0; i < 4; ++i) data[i] = (value >> (8 * i)) & 0xffu;
}
}

DpAccelDma::DpAccelDma(sc_module_name name)
    : sc_module(name), socket("socket"), master_socket("master_socket"), irq("irq"),
      free_banks_("free_banks", 2), ready_banks_("ready_banks", 2) {
    socket.register_b_transport(this, &DpAccelDma::b_transport);
    SC_REPORT_INFO(name, "Measured compute timing; two FIFO-managed DMA weight banks.");
    SC_THREAD(run);
    SC_THREAD(load_store);
    // One writer drives irq, even when bus accesses and computation overlap.
    SC_METHOD(update_irq);
    sensitive << irq_event_;
}

void DpAccelDma::update_irq() {
    irq.write(irq_enabled_ && done_);
}

std::uint32_t DpAccelDma::read_register(std::uint64_t address) const {
    switch (address) {
    case ACCEL_CTRL:       return 0; // START and ACK are write strobes.
    case ACCEL_STATUS:     return (busy_ ? ACCEL_BUSY : 0u) |
                                  (done_ ? ACCEL_DONE : 0u) |
                                  (error_ ? ACCEL_ERROR : 0u);
    case ACCEL_N:          return n_;
    case ACCEL_RESULT:     return result_;
    case ACCEL_IRQ_ENABLE: return irq_enabled_;
    case ACCEL_ERROR_CODE: return error_;
    case ACCEL_CYCLES:     return dp_accel_compute_cycles(n_); // Per row, including batch mode.
    case ACCEL_CLOCK_NS:   return ACCEL_V3_CLOCK_NS;
    case ACCEL_MODE:       return mode_ | ACCEL_MODE_CAP_BATCH8 | ACCEL_MODE_CAP_REUSE_Y |
                                  ACCEL_MODE_CAP_WEIGHT_STREAM;
    case ACCEL_REUSE_Y:    return reuse_y_;
    case ACCEL_PHASE:      return phase_;
    case ACCEL_ROWS:       return rows_;
    case ACCEL_X_STRIDE:   return x_stride_;
    case ACCEL_DX_STRIDE:  return dx_stride_;
    case ACCEL_X_ADDR: case ACCEL_Y_ADDR: case ACCEL_DX_ADDR:
    case ACCEL_DY_ADDR: case ACCEL_DST_ADDR:
        return addresses_[(address - ACCEL_X_ADDR) / 4];
    default:               return 0;
    }
}

bool DpAccelDma::write_register(std::uint64_t address, std::uint32_t value) {
    switch (address) {
    case ACCEL_MODE:
        if (busy_ || value > ACCEL_MODE_BATCH) return false;
        mode_ = value;
        reuse_y_ = false; // Legacy clients write MODE each job and always load Y/DY.
        if (mode_ == ACCEL_MODE_PIO) activation_valid_ = false;
        return true;
    case ACCEL_REUSE_Y:
        if (busy_ || value > 1) return false;
        reuse_y_ = value != 0;
        return true;
    case ACCEL_ROWS: case ACCEL_X_STRIDE: case ACCEL_DX_STRIDE:
        if (busy_) return false;
        if (address == ACCEL_ROWS) rows_ = value;
        else if (address == ACCEL_X_STRIDE) x_stride_ = value;
        else dx_stride_ = value;
        return true;
    case ACCEL_X_ADDR: case ACCEL_Y_ADDR: case ACCEL_DX_ADDR:
    case ACCEL_DY_ADDR: case ACCEL_DST_ADDR:
        if (busy_) return false;
        if ((address == ACCEL_Y_ADDR || address == ACCEL_DY_ADDR) &&
            addresses_[(address - ACCEL_X_ADDR) / 4] != value) activation_valid_ = false;
        addresses_[(address - ACCEL_X_ADDR) / 4] = value;
        return true;
    case ACCEL_N:
        if (busy_) return false;
        n_ = value;
        return true;
    case ACCEL_IRQ_ENABLE:
        if (value > 1) return false;
        irq_enabled_ = value != 0;
        irq_event_.notify(SC_ZERO_TIME);
        return true;
    case ACCEL_CTRL:
        if (value & ~(ACCEL_START | ACCEL_ACK)) return false;
        if ((value & ACCEL_START) && busy_) return false;
        if (value & (ACCEL_START | ACCEL_ACK)) {
            done_ = false;
            error_ = 0;
            irq_event_.notify(SC_ZERO_TIME);
        }
        if (value & ACCEL_START) {
            if (n_ > ACCEL_MAX_ELEMENTS || n_ % ACCEL_BLOCK_SIZE != 0) {
                // Same zero result as the HLS invalid-length contract; no input reads.
                finish(ACCEL_BAD_LENGTH);
            } else if (mode_ == ACCEL_MODE_BATCH && (!rows_ || rows_ > ACCEL_MAX_ROWS)) {
                finish(ACCEL_BAD_ROWS);
            } else if (mode_ != ACCEL_MODE_PIO && !valid_addresses()) {
                finish(ACCEL_BAD_ADDRESS);
            } else if (mode_ != ACCEL_MODE_PIO && master_socket.size() == 0) {
                finish(ACCEL_NO_MASTER);
            } else if (mode_ != ACCEL_MODE_PIO && reuse_y_ &&
                       (!activation_valid_ || activation_n_ != n_)) {
                finish(ACCEL_BAD_ACTIVATION);
            } else {
                if (mode_ == ACCEL_MODE_PIO || !reuse_y_) activation_valid_ = false;
                busy_ = true; // Reserve the scratchpad before notifying the worker.
                load_failed_ = false;
                phase_ = mode_ != ACCEL_MODE_PIO ? ACCEL_LOAD : ACCEL_COMPUTE;
                if (mode_ != ACCEL_MODE_PIO) load_event_.notify(SC_ZERO_TIME);
                start_event_.notify(SC_ZERO_TIME);
            }
        }
        return true;
    default:
        return false; // All remaining registers are read-only.
    }
}

void DpAccelDma::b_transport(tlm::tlm_generic_payload &trans, sc_time &delay) {
    trans.set_dmi_allowed(false);
    const auto command = trans.get_command();
    const auto address = trans.get_address();
    const unsigned length = trans.get_data_length();
    auto *data = trans.get_data_ptr();
    if (command != tlm::TLM_READ_COMMAND && command != tlm::TLM_WRITE_COMMAND) {
        trans.set_response_status(tlm::TLM_COMMAND_ERROR_RESPONSE);
        return;
    }
    if (trans.get_byte_enable_ptr()) {
        trans.set_response_status(tlm::TLM_BYTE_ENABLE_ERROR_RESPONSE);
        return;
    }
    if (!data || !length || trans.get_streaming_width() < length) {
        trans.set_response_status(tlm::TLM_BURST_ERROR_RESPONSE);
        return;
    }
    const bool scratch = address >= ACCEL_X && address < ACCEL_SCRATCH_END &&
                         length <= ACCEL_SCRATCH_END - address;
    const bool reg = address <= ACCEL_REUSE_Y && address % 4 == 0;
    if (!scratch && !reg) {
        trans.set_response_status(tlm::TLM_ADDRESS_ERROR_RESPONSE);
        return;
    }
    if (reg && length != 4) {
        trans.set_response_status(tlm::TLM_BURST_ERROR_RESPONSE);
        return;
    }

    // Synchronize a temporally decoupled initiator before touching device state.
    // Consume only timing supplied by the initiator; add no MMIO service delay.
    if (delay != SC_ZERO_TIME) wait(delay);
    delay = SC_ZERO_TIME;
    bool accepted = true;
    if (scratch) {
        auto *storage = scratch_.data() + (address - ACCEL_X);
        if (command == tlm::TLM_READ_COMMAND) std::memcpy(data, storage, length);
        else if (busy_) accepted = false;
        else {
            activation_valid_ = false; // PIO/debug writes can change the shared activation.
            std::memcpy(storage, data, length);
        }
    } else if (command == tlm::TLM_READ_COMMAND) {
        write_le32(data, read_register(address));
    } else {
        accepted = write_register(address, read_le32(data));
    }
    trans.set_response_status(accepted ? tlm::TLM_OK_RESPONSE :
                                        tlm::TLM_GENERIC_ERROR_RESPONSE);
}

float DpAccelDma::scale_at(const std::uint8_t *scales, unsigned block) {
    const unsigned index = 2 * block;
    const std::uint16_t bits = scales[index] | (std::uint16_t(scales[index + 1]) << 8);
    const unsigned exponent = (bits >> 10) & 31u;
    const unsigned fraction = bits & 1023u;
    if (exponent == 0) {
        // Preserve V3's subnormal path, including its treatment of signed zero.
        const auto mantissa = static_cast<std::int32_t>(fraction);
        return float(bits & 0x8000u ? -mantissa : mantissa) *
               0.000000059604644775390625f; // 2^-24
    }
    const std::uint32_t wide = (std::uint32_t(bits & 0x8000u) << 16) |
        ((exponent == 31 ? 255u : exponent + 112u) << 23) | (fraction << 13);
    float value;
    std::memcpy(&value, &wide, sizeof(value));
    return value;
}

std::uint8_t *DpAccelDma::weight_values(unsigned bank) {
    return bank == 0 ? scratch_.data() : weight_bank_b_.data();
}

std::uint8_t *DpAccelDma::weight_scales(unsigned bank) {
    return bank == 0 ? scratch_.data() + ACCEL_DX - ACCEL_X :
                       weight_bank_b_.data() + ACCEL_MAX_ELEMENTS;
}

std::uint32_t DpAccelDma::compute_row(unsigned bank) {
    const auto *x = weight_values(bank);
    const auto *dx = weight_scales(bank);
    const auto *y = scratch_.data() + ACCEL_Y - ACCEL_X;
    const auto *dy = scratch_.data() + ACCEL_DY - ACCEL_X;
    const unsigned blocks = n_ / ACCEL_BLOCK_SIZE;
    float sum_block[ACCEL_MAX_BLOCKS];
    for (unsigned b = 0; b < blocks; ++b) {
        std::int32_t dot = 0;
        for (unsigned j = 0; j < ACCEL_BLOCK_SIZE; ++j) {
            const unsigned index = b * ACCEL_BLOCK_SIZE + j;
            const unsigned raw_x = x[index];
            const unsigned raw_y = y[index];
            const int sx = raw_x < 128 ? int(raw_x) : int(raw_x) - 256;
            const int sy = raw_y < 128 ? int(raw_y) : int(raw_y) - 256;
            dot += sx * sy;
        }
        const float sx = scale_at(dx, b);
        const float sy = scale_at(dy, b);
        const float scale = sx * sy;
        sum_block[b] = float(dot) * scale;
    }
    float sum = 0.0f;
    for (unsigned b = 0; b < blocks; ++b) sum += sum_block[b];
    computing_ = true;
    phase_ = ACCEL_COMPUTE;
    wait(sc_time(dp_accel_compute_cycles(n_) * ACCEL_V3_CLOCK_NS, SC_NS));
    computing_ = false;
    phase_ = ACCEL_LOAD;
    std::uint32_t result;
    std::memcpy(&result, &sum, sizeof(result));
    return result;
}

void DpAccelDma::run() {
    // Only the compute process writes free_banks_; the loader consumes it.
    free_banks_.write(0);
    free_banks_.write(1);
    while (true) {
        wait(start_event_);
        if (mode_ == ACCEL_MODE_PIO) {
            pending_result_ = compute_row(0);
            finish(0, pending_result_);
            continue;
        }
        while (true) {
            const unsigned bank = ready_banks_.read();
            if (bank == end_batch_) break;
            // On a read error, drain queued banks without computing them. A row
            // already in flight finishes before its bank is returned.
            if (!load_failed_) row_results_[bank_rows_[bank]] = compute_row(bank);
            free_banks_.write(bank);
        }
        compute_done_event_.notify(SC_ZERO_TIME);
    }
}

void DpAccelDma::finish(std::uint32_t error, std::uint32_t result) {
    if (error) activation_valid_ = false;
    result_ = result;
    error_ = error;
    busy_ = false;
    done_ = true;
    phase_ = ACCEL_IDLE;
    irq_event_.notify(SC_ZERO_TIME);
}

bool DpAccelDma::valid_addresses() const {
    const unsigned rows = mode_ == ACCEL_MODE_BATCH ? rows_ : 1;
    const unsigned lengths[] = {n_, n_, n_ / 16, n_ / 16, rows * 4};
    for (unsigned r = 0; r < rows; ++r) {
        for (unsigned i = 0; i < 5; ++i) {
            if (!lengths[i]) continue; // N=0 reads no inputs.
            const std::uint64_t stride = i == 0 ? x_stride_ : i == 2 ? dx_stride_ : 0;
            const std::uint64_t a = addresses_[i] +
                (mode_ == ACCEL_MODE_BATCH ? r * stride : 0);
            const std::uint64_t end = a + lengths[i];
            if (!((a < ACCEL_DDR_END && end <= ACCEL_DDR_END) ||
                  (a >= ACCEL_OCM_BASE && end <= ACCEL_OCM_END))) return false;
            if ((i == 2 || i == 3) && (a & 1)) return false;
            if (i == 4 && (a & 3)) return false;
        }
    }
    return true;
}

bool DpAccelDma::transfer(tlm::tlm_command command, std::uint64_t address,
                                 unsigned char *data, unsigned length) {
    while (length) {
        // Bounded bursts never cross an AXI 4 KiB boundary. No DMI bypass.
        const unsigned count = std::min({length, ACCEL_DMA_BURST,
                                        unsigned(4096 - (address & 4095))});
        // The memory target/bridge supplies transfer timing; add no local beat delay.
        tlm::tlm_generic_payload trans;
        trans.set_command(command);
        trans.set_address(address);
        trans.set_data_ptr(data);
        trans.set_data_length(count);
        trans.set_streaming_width(count);
        trans.set_response_status(tlm::TLM_INCOMPLETE_RESPONSE);
        sc_time delay = SC_ZERO_TIME;
        master_socket->b_transport(trans, delay);
        // Both blocking remote-port targets and annotated mock memories work.
        if (delay != SC_ZERO_TIME) wait(delay);
        if (trans.get_response_status() != tlm::TLM_OK_RESPONSE) return false;
        address += count;
        data += count;
        length -= count;
    }
    return true;
}

void DpAccelDma::load_store() {
    while (true) {
        wait(load_event_);
        const bool batch = mode_ == ACCEL_MODE_BATCH;
        const unsigned rows = batch ? rows_ : 1;
        unsigned char output[ACCEL_MAX_ROWS * 4];
        // Activation is immutable until every queued computation has drained.
        bool loaded = reuse_y_ || (transfer(tlm::TLM_READ_COMMAND, addresses_[1],
                              scratch_.data() + ACCEL_Y - ACCEL_X, n_) &&
                      transfer(tlm::TLM_READ_COMMAND, addresses_[3],
                              scratch_.data() + ACCEL_DY - ACCEL_X, n_ / 16));
        activation_valid_ = loaded;
        if (loaded) activation_n_ = n_;
        // Recognize the negotiated compact layout without changing the MMIO ABI.
        // Read ahead across row boundaries, but never outside this batch's span.
        const unsigned row_bytes = n_ + n_ / 16;
        const bool stream = batch && x_stride_ == row_bytes && dx_stride_ == row_bytes &&
                            std::uint64_t(addresses_[2]) == std::uint64_t(addresses_[0]) + n_;
        unsigned stream_offset = 0, stream_count = 0, stream_next = 0;
        const unsigned stream_bytes = rows * row_bytes;
        auto copy_stream = [&](unsigned char *destination, unsigned length) {
            while (length) {
                if (stream_offset == stream_count) {
                    const std::uint64_t address = std::uint64_t(addresses_[0]) + stream_next;
                    stream_count = std::min({stream_bytes - stream_next, ACCEL_DMA_BURST,
                                             unsigned(4096 - (address & 4095))});
                    if (!transfer(tlm::TLM_READ_COMMAND, address, weight_stream_.data(), stream_count))
                        return false;
                    stream_next += stream_count;
                    stream_offset = 0;
                }
                const unsigned count = std::min(length, stream_count - stream_offset);
                std::memcpy(destination, weight_stream_.data() + stream_offset, count);
                destination += count; length -= count; stream_offset += count;
            }
            return true;
        };
        for (unsigned r = 0; r < rows && loaded; ++r) {
            const unsigned bank = free_banks_.read(); // Backpressure: never overwrite a busy bank.
            if (!computing_) phase_ = ACCEL_LOAD; // COMPUTE takes priority while stages overlap.
            loaded = stream ? (copy_stream(weight_values(bank), n_) &&
                               copy_stream(weight_scales(bank), n_ / 16)) :
                     (transfer(tlm::TLM_READ_COMMAND, std::uint64_t(addresses_[0]) +
                              (batch ? std::uint64_t(r) * x_stride_ : 0),
                              weight_values(bank), n_) &&
                     transfer(tlm::TLM_READ_COMMAND, std::uint64_t(addresses_[2]) +
                              (batch ? std::uint64_t(r) * dx_stride_ : 0),
                              weight_scales(bank), n_ / 16));
            bank_rows_[bank] = r;
            load_failed_ = !loaded;
            // Even a failed load returns its bank through the consumer. This
            // leaves both ownership FIFOs clean before publishing ERROR.
            ready_banks_.write(bank);
        }
        load_failed_ = !loaded;
        ready_banks_.write(end_batch_);
        wait(compute_done_event_); // Drain all banks before result publication or the next START.
        if (!loaded) {
            finish(ACCEL_READ_ERROR);
            continue;
        }
        for (unsigned r = 0; r < rows; ++r) write_le32(output + r * 4, row_results_[r]);
        phase_ = ACCEL_STORE;
        const bool stored = transfer(tlm::TLM_WRITE_COMMAND, addresses_[4], output, rows * 4);
        if (!stored) finish(ACCEL_WRITE_ERROR);
        else finish(0, read_le32(output));
    }
}
