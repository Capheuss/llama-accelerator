#include "dp_accel.h"
#include <cstring>
#include <limits>

using namespace sc_core;

static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559,
              "The register ABI requires IEEE 754 binary32 float");
static_assert(ACCEL_SCRATCH_BYTES + ACCEL_MAX_BLOCKS * sizeof(float) <
              216u * 36u * 1024u / 8u, "Accelerator storage exceeds the BRAM budget");

namespace {
std::uint32_t read_le32(const unsigned char *data) {
    return std::uint32_t(data[0]) | (std::uint32_t(data[1]) << 8) |
           (std::uint32_t(data[2]) << 16) | (std::uint32_t(data[3]) << 24);
}
void write_le32(unsigned char *data, std::uint32_t value) {
    for (unsigned i = 0; i < 4; ++i) data[i] = (value >> (8 * i)) & 0xffu;
}
}

DpAccel::DpAccel(sc_module_name name)
    : sc_module(name), socket("socket"), irq("irq") {
    socket.register_b_transport(this, &DpAccel::b_transport);
    SC_REPORT_INFO(name, "Measured per-length compute timing; TLM/event synchronization retained.");
    SC_THREAD(run);
    // One writer drives irq, even when bus accesses and computation overlap.
    SC_METHOD(update_irq);
    sensitive << irq_event_;
}

void DpAccel::update_irq() {
    irq.write(irq_enabled_ && done_);
}

std::uint32_t DpAccel::read_register(std::uint64_t address) const {
    switch (address) {
    case ACCEL_CTRL:       return 0; // START and ACK are write strobes.
    case ACCEL_STATUS:     return (busy_ ? ACCEL_BUSY : 0u) |
                                  (done_ ? ACCEL_DONE : 0u) |
                                  (error_ ? ACCEL_ERROR : 0u);
    case ACCEL_N:          return n_;
    case ACCEL_RESULT:     return result_;
    case ACCEL_IRQ_ENABLE: return irq_enabled_;
    case ACCEL_ERROR_CODE: return error_;
    case ACCEL_CYCLES:     return dp_accel_compute_cycles(n_);
    case ACCEL_CLOCK_NS:   return ACCEL_V3_CLOCK_NS;
    default:               return 0;
    }
}

bool DpAccel::write_register(std::uint64_t address, std::uint32_t value) {
    switch (address) {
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
                result_ = 0;
                error_ = ACCEL_BAD_LENGTH;
                done_ = true;
            } else {
                busy_ = true; // Reserve the scratchpad before notifying the worker.
                start_event_.notify(SC_ZERO_TIME);
            }
        }
        return true;
    default:
        return false; // All remaining registers are read-only.
    }
}

void DpAccel::b_transport(tlm::tlm_generic_payload &trans, sc_time &delay) {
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
    const bool reg = address <= ACCEL_CLOCK_NS && address % 4 == 0;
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
        else std::memcpy(storage, data, length);
    } else if (command == tlm::TLM_READ_COMMAND) {
        write_le32(data, read_register(address));
    } else {
        accepted = write_register(address, read_le32(data));
    }
    trans.set_response_status(accepted ? tlm::TLM_OK_RESPONSE :
                                        tlm::TLM_GENERIC_ERROR_RESPONSE);
}

float DpAccel::scale_at(unsigned offset, unsigned block) const {
    const unsigned index = offset - ACCEL_X + 2 * block;
    const std::uint16_t bits = scratch_[index] | (std::uint16_t(scratch_[index + 1]) << 8);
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

void DpAccel::run() {
    while (true) {
        wait(start_event_);
        const unsigned blocks = n_ / ACCEL_BLOCK_SIZE;
        float sum_block[ACCEL_MAX_BLOCKS];
        for (unsigned b = 0; b < blocks; ++b) {
            std::int32_t dot = 0;
            for (unsigned j = 0; j < ACCEL_BLOCK_SIZE; ++j) {
                const unsigned index = b * ACCEL_BLOCK_SIZE + j;
                const unsigned raw_x = scratch_[index];
                const unsigned raw_y = scratch_[ACCEL_Y - ACCEL_X + index];
                const int x = raw_x < 128 ? int(raw_x) : int(raw_x) - 256;
                const int y = raw_y < 128 ? int(raw_y) : int(raw_y) - 256;
                dot += x * y;
            }
            const float sx = scale_at(ACCEL_DX, b);
            const float sy = scale_at(ACCEL_DY, b);
            const float scale = sx * sy;
            sum_block[b] = float(dot) * scale;
        }
        float sum = 0.0f;
        for (unsigned b = 0; b < blocks; ++b) sum += sum_block[b];

        wait(sc_time(dp_accel_compute_cycles(n_) * ACCEL_V3_CLOCK_NS, SC_NS));
        std::memcpy(&result_, &sum, sizeof(result_));
        busy_ = false;
        done_ = true;
        irq_event_.notify(SC_ZERO_TIME);
    }
}
