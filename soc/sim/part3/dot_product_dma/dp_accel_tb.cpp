// One native SystemC runner for the PIO model and both DMA-model test suites.
#define SC_INCLUDE_DYNAMIC_PROCESSES
#include "dp_accel_dma.h"
#include "../dot_product/dp_accel.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <unordered_map>
#include <vector>
using namespace sc_core;
#include "soc/interconnect/iconnect.h"

extern "C" float accel_reference(int, const int8_t *, const int8_t *,
                                  const uint16_t *, const uint16_t *);
sc_event suite_finished;
namespace pio_suite {
namespace {
std::uint32_t bits(float value) {
    std::uint32_t word;
    std::memcpy(&word, &value, sizeof(word));
    return word;
}
std::uint32_t random_word(std::uint32_t &state) {
    state ^= state << 13; state ^= state >> 17; state ^= state << 5;
    return state;
}
std::uint16_t finite_scale(std::uint32_t &state) {
    const auto r = random_word(state);
    return (r & 0x8000u) | (((r >> 16) % 31) << 10) | (r & 1023u);
}
}

SC_MODULE(Testbench) {
    tlm_utils::simple_initiator_socket<Testbench> socket;
    sc_in<bool> irq;
    unsigned cases = 0, failures = 0;
    bool completed = false;
    std::array<int8_t, ACCEL_MAX_ELEMENTS> x{}, y{};
    std::array<uint16_t, ACCEL_MAX_BLOCKS> dx{}, dy{};
    std::array<unsigned char, ACCEL_SCRATCH_BYTES> packed{};

    SC_CTOR(Testbench) : socket("socket"), irq("irq") {
        SC_THREAD(run);
        SC_THREAD(watchdog);
    }
    void expect(bool condition, const char *description) {
        if (!condition) {
            ++failures;
            std::fprintf(stderr, "FAIL [%u @ %s]: %s\n", cases,
                         sc_time_stamp().to_string().c_str(), description);
        }
    }
    tlm::tlm_response_status access(tlm::tlm_command command, unsigned offset,
                                  unsigned char *data, unsigned length,
                                  sc_time delay = SC_ZERO_TIME, bool byte_enable = false,
                                  unsigned width = 0) {
        tlm::tlm_generic_payload transaction;
        unsigned char enabled = 0xff;
        transaction.set_command(command);
        transaction.set_address(ACCEL_BASE + offset);
        transaction.set_data_ptr(data);
        transaction.set_data_length(length);
        transaction.set_streaming_width(width ? width : length);
        if (byte_enable) {
            transaction.set_byte_enable_ptr(&enabled);
            transaction.set_byte_enable_length(1);
        }
        socket->b_transport(transaction, delay);
        expect(!transaction.is_dmi_allowed(), "DMI must not bypass synchronization");
        if (transaction.is_response_ok()) expect(delay == SC_ZERO_TIME, "delay consumed once");
        return transaction.get_response_status();
    }
    tlm::tlm_response_status write(unsigned offset, uint32_t value) {
        unsigned char data[4];
        for (unsigned i = 0; i < 4; ++i) data[i] = value >> (i * 8);
        return access(tlm::TLM_WRITE_COMMAND, offset, data, sizeof(data));
    }
    uint32_t read(unsigned offset) {
        unsigned char data[4] = {};
        expect(access(tlm::TLM_READ_COMMAND, offset, data, sizeof(data)) == tlm::TLM_OK_RESPONSE,
               "register read accepted");
        return uint32_t(data[0]) | (uint32_t(data[1]) << 8) |
               (uint32_t(data[2]) << 16) | (uint32_t(data[3]) << 24);
    }
    void upload() {
        std::memcpy(packed.data(), x.data(), x.size());
        std::memcpy(packed.data() + ACCEL_Y - ACCEL_X, y.data(), y.size());
        for (unsigned b = 0; b < ACCEL_MAX_BLOCKS; ++b) {
            for (unsigned i = 0; i < 2; ++i) {
                packed[ACCEL_DX - ACCEL_X + b * 2 + i] = dx[b] >> (8 * i);
                packed[ACCEL_DY - ACCEL_X + b * 2 + i] = dy[b] >> (8 * i);
            }
        }
        expect(access(tlm::TLM_WRITE_COMMAND, ACCEL_X, packed.data(), packed.size()) ==
               tlm::TLM_OK_RESPONSE, "load bounded input SRAM");
    }
    void check_case(int n) {
        ++cases;
        const bool valid = n >= 0 && n <= int(ACCEL_MAX_ELEMENTS) &&
                           n % ACCEL_BLOCK_SIZE == 0;
        const float expected = valid ? accel_reference(n, x.data(), y.data(), dx.data(), dy.data()) : 0;
        upload();
        expect(write(ACCEL_N, uint32_t(n)) == tlm::TLM_OK_RESPONSE, "set n");
        expect(read(ACCEL_CYCLES) == dp_accel_compute_cycles(uint32_t(n)), "CYCLES reports measured per-row timing");
        expect(write(ACCEL_CTRL, ACCEL_START) == tlm::TLM_OK_RESPONSE, "start accepted");
        const sc_time started = sc_time_stamp();
        if (valid) {
            expect(read(ACCEL_STATUS) == ACCEL_BUSY, "BUSY while running");
            wait(irq.posedge_event());
            expect(sc_time_stamp() - started == sc_time(dp_accel_compute_cycles(n) * ACCEL_V3_CLOCK_NS, SC_NS), "compute completes after measured per-length delay");
        }
        const auto status = read(ACCEL_STATUS);
        expect(status == (valid ? ACCEL_DONE : ACCEL_DONE | ACCEL_ERROR), "completion status");
        const auto actual = read(ACCEL_RESULT);
        if (actual != bits(expected)) {
            float value;
            std::memcpy(&value, &actual, sizeof(value));
            std::fprintf(stderr, "n=%d expected=%.9g actual=%.9g\n", n, expected, value);
            expect(false, "bit-exact C reference comparison");
        }
        expect(read(ACCEL_ERROR_CODE) == (valid ? 0u : ACCEL_BAD_LENGTH), "length error code");
        wait(SC_ZERO_TIME); wait(SC_ZERO_TIME);
        expect(irq.read(), "DONE raises enabled completion interrupt");
        expect(write(ACCEL_CTRL, ACCEL_ACK) == tlm::TLM_OK_RESPONSE, "acknowledge completion");
        wait(SC_ZERO_TIME); wait(SC_ZERO_TIME);
        expect(!irq.read(), "ACK lowers interrupt");
        expect(read(ACCEL_STATUS) == 0, "ACK clears sticky status");
    }
    void run() {
        expect(read(ACCEL_STATUS) == 0, "initial idle state");
        expect(read(ACCEL_CYCLES) == dp_accel_compute_cycles(0) && read(ACCEL_CLOCK_NS) == 10,
               "measured cycle count and calibration clock");
        expect(dp_accel_compute_cycles(1) == 0 && dp_accel_compute_cycles(4128) == 0,
               "timing lookup rejects invalid lengths");
        expect(write(ACCEL_IRQ_ENABLE, 1) == tlm::TLM_OK_RESPONSE, "enable interrupts");
        x.fill(1); y.fill(1); dx.fill(0x3c00); dy.fill(0x3c00);
        for (unsigned blocks = 0; blocks <= ACCEL_MAX_BLOCKS; ++blocks)
            check_case(blocks * ACCEL_BLOCK_SIZE);
        x.fill(-128); y.fill(-128); dx.fill(0x7bff); dy.fill(0x7bff);
        check_case(ACCEL_MAX_ELEMENTS);
        x.fill(0); y.fill(0); x[0] = y[0] = 1;
        // Every finite FP16 encoding, in each scale input. This catches any
        // flushed subnormal; an absolute-error tolerance could hide that bug.
        for (unsigned h = 0; h < 65536; ++h) {
            if ((h & 0x7c00u) == 0x7c00u) continue;
            dx[0] = h; dy[0] = 0x3c00; check_case(32);
            dx[0] = 0x3c00; dy[0] = h; check_case(32);
        }
        std::uint32_t rng = 0x3822026u;
        for (unsigned trial = 0; trial < 512; ++trial) {
            for (unsigned i = 0; i < ACCEL_MAX_ELEMENTS; ++i) {
                x[i] = int(random_word(rng) % 256) - 128;
                y[i] = int(random_word(rng) % 256) - 128;
            }
            for (unsigned b = 0; b < ACCEL_MAX_BLOCKS; ++b) {
                dx[b] = finite_scale(rng); dy[b] = finite_scale(rng);
            }
            check_case((random_word(rng) % 129) * ACCEL_BLOCK_SIZE);
        }
        x.fill(1); y.fill(1); dx.fill(0x3c00); dy.fill(0x3c00);
        dx[1] = 0xbc00; dx[2] = 1;
        check_case(64); check_case(96); check_case(96);
        for (int n : {-32, -1, 1, 31, 33, 4095, 4097, 4128}) check_case(n);

        protocol_checks();
        completed = true;
        std::printf("%s: %u numerical transactions, protocol/timing/IRQ checks; %u failures\n",
                    failures ? "FAIL" : "PASS", cases, failures);
        suite_finished.notify(SC_ZERO_TIME);
    }
    void protocol_checks() {
        unsigned char data[8] = {};
        expect(access(tlm::TLM_READ_COMMAND, ACCEL_SCRATCH_END, data, 4) ==
               tlm::TLM_ADDRESS_ERROR_RESPONSE, "unmapped aperture rejected");
        expect(access(tlm::TLM_WRITE_COMMAND, ACCEL_SCRATCH_END - 1, data, 2) ==
               tlm::TLM_ADDRESS_ERROR_RESPONSE, "scratchpad overflow rejected");
        expect(access(tlm::TLM_READ_COMMAND, ACCEL_N, data, 1) ==
               tlm::TLM_BURST_ERROR_RESPONSE, "register width checked");
        expect(access(tlm::TLM_WRITE_COMMAND, ACCEL_X, data, 4, SC_ZERO_TIME, true) ==
               tlm::TLM_BYTE_ENABLE_ERROR_RESPONSE, "byte enables rejected");
        expect(access(tlm::TLM_READ_COMMAND, ACCEL_X, data, 4, SC_ZERO_TIME, false, 2) ==
               tlm::TLM_BURST_ERROR_RESPONSE, "stream wrapping rejected");
        expect(access(tlm::TLM_IGNORE_COMMAND, ACCEL_N, data, 4) ==
               tlm::TLM_COMMAND_ERROR_RESPONSE, "unsupported commands rejected");
        expect(write(ACCEL_RESULT, 1) == tlm::TLM_GENERIC_ERROR_RESPONSE, "result is read-only");
        const auto before = sc_time_stamp();
        expect(access(tlm::TLM_READ_COMMAND, ACCEL_N, data, 4) ==
               tlm::TLM_OK_RESPONSE, "unannotated register read accepted");
        upload();
        expect(sc_time_stamp() == before, "register and scratchpad access add no local delay");
        expect(access(tlm::TLM_READ_COMMAND, ACCEL_N, data, 4, sc_time(23, SC_NS)) ==
               tlm::TLM_OK_RESPONSE, "annotated request accepted");
        expect(sc_time_stamp() - before == sc_time(23, SC_NS), "incoming delay consumed exactly once, without MMIO estimate");
        write(ACCEL_N, 32);
        write(ACCEL_CTRL, ACCEL_START);
        const auto started = sc_time_stamp();
        expect(write(ACCEL_N, 64) == tlm::TLM_GENERIC_ERROR_RESPONSE, "n locked while BUSY");
        expect(write(ACCEL_X, 0) == tlm::TLM_GENERIC_ERROR_RESPONSE, "SRAM locked while BUSY");
        expect(write(ACCEL_CTRL, ACCEL_START) == tlm::TLM_GENERIC_ERROR_RESPONSE, "no overlapping starts");
        expect(read(ACCEL_N) == 32, "rejected writes preserve current transaction");
        expect(!irq.read(), "IRQ waits for the compute process to run");
        wait(irq.posedge_event());
        expect(sc_time_stamp() - started == sc_time(dp_accel_compute_cycles(32) * ACCEL_V3_CLOCK_NS, SC_NS), "IRQ follows measured computation");
        expect(read(ACCEL_STATUS) == ACCEL_DONE, "original request completed");
        write(ACCEL_IRQ_ENABLE, 0);
        wait(SC_ZERO_TIME); wait(SC_ZERO_TIME);
        expect(!irq.read() && read(ACCEL_STATUS) == ACCEL_DONE, "IRQ mask preserves DONE");
        write(ACCEL_IRQ_ENABLE, 1);
        wait(SC_ZERO_TIME); wait(SC_ZERO_TIME);
        expect(irq.read(), "enabling a pending interrupt raises IRQ");
        write(ACCEL_CTRL, ACCEL_ACK);
    }
    void watchdog() {
        wait(20, SC_SEC);
        expect(false, "testbench deadlocked");
        sc_stop();
    }
};

} // namespace pio_suite
namespace dma_suite {
struct Memory : sc_module {
    tlm_utils::simple_target_socket<Memory> socket;
    std::unordered_map<uint64_t, unsigned char> bytes;
    struct Access { uint64_t address; unsigned length; bool write; sc_time time; };
    std::vector<Access> accesses;
    unsigned fail_at = 0;
    bool annotate_only = false;
    bool protocol_ok = true;
    sc_time latency = sc_time(137, SC_NS);
    SC_CTOR(Memory) : socket("socket") {
        socket.register_b_transport(this, &Memory::transport);
    }
    void transport(tlm::tlm_generic_payload &t, sc_time &delay) {
        auto a = t.get_address();
        auto len = t.get_data_length();
        accesses.push_back({a, len, t.is_write(), sc_time_stamp()});
        protocol_ok &= len && len <= ACCEL_DMA_BURST &&
            (a & 4095) + len <= 4096 && t.get_streaming_width() == len &&
            !t.get_byte_enable_ptr() && !t.is_dmi_allowed();
        protocol_ok &= ((a < ACCEL_DDR_END && a + len <= ACCEL_DDR_END) ||
                       (a >= ACCEL_OCM_BASE && a + len <= ACCEL_OCM_END));
        // Alternate blocking and annotated service delays.
        if (!annotate_only && accesses.size() % 2) wait(latency);
        else delay += latency;
        if (fail_at && accesses.size() == fail_at) {
            t.set_response_status(tlm::TLM_GENERIC_ERROR_RESPONSE);
            return;
        }
        for (unsigned i = 0; i < len; ++i) {
            if (t.is_read()) t.get_data_ptr()[i] = bytes[a + i];
            else bytes[a + i] = t.get_data_ptr()[i];
        }
        t.set_response_status(tlm::TLM_OK_RESPONSE);
    }
};

struct Test : sc_module {
    tlm_utils::simple_initiator_socket<Test> control;
    tlm_utils::simple_initiator_socket<Test> unbound_control;
    sc_in<bool> irq;
    Memory &memory;
    int failures = 0, jobs = 0;
    bool completed = false;
    SC_HAS_PROCESS(Test);
    Test(sc_module_name name, Memory &m) : sc_module(name), control("control"),
        unbound_control("unbound_control"), irq("irq"), memory(m) { SC_THREAD(run); SC_THREAD(watchdog); }
    void expect(bool b, const char *message) {
        if (!b) { ++failures; std::fprintf(stderr, "DMA FAIL: %s at %s\n", message,
                                         sc_time_stamp().to_string().c_str()); }
    }
    uint32_t access(unsigned reg, bool write, uint32_t value = 0,
                    bool accepted = true, bool unbound = false) {
        unsigned char data[4];
        for (unsigned i = 0; i < 4; ++i) data[i] = value >> (8 * i);
        tlm::tlm_generic_payload t;
        t.set_command(write ? tlm::TLM_WRITE_COMMAND : tlm::TLM_READ_COMMAND);
        t.set_address(reg); t.set_data_ptr(data); t.set_data_length(4);
        t.set_streaming_width(4);
        sc_time delay = SC_ZERO_TIME;
        if (unbound) unbound_control->b_transport(t, delay);
        else control->b_transport(t, delay);
        expect(t.is_response_ok() == accepted, "control response");
        return uint32_t(data[0]) | (uint32_t(data[1]) << 8) |
               (uint32_t(data[2]) << 16) | (uint32_t(data[3]) << 24);
    }
    void write(unsigned r, uint32_t v, bool accepted = true) { access(r, true, v, accepted); }
    uint32_t read(unsigned r) { return access(r, false); }
    void configure(unsigned n, const uint32_t *a) {
        write(ACCEL_MODE, ACCEL_MODE_DMA); write(ACCEL_N, n);
        expect(read(ACCEL_CYCLES) == dp_accel_compute_cycles(n), "DMA CYCLES reports measured per-row timing");
        for (unsigned i = 0; i < 5; ++i) write(ACCEL_X_ADDR + 4 * i, a[i]);
    }
    void wait_done() {
        for (unsigned i = 0; i < 5000; ++i) {
            if (read(ACCEL_STATUS) & ACCEL_DONE) return;
            wait(200, SC_NS);
        }
        expect(false, "completion timeout");
        sc_stop();
    }
    void job(unsigned n, const uint32_t *a, std::mt19937 &random) {
        std::vector<int8_t> x(n), y(n);
        std::vector<uint16_t> dx(n / 32), dy(n / 32);
        for (unsigned i = 0; i < n; ++i) {
            x[i] = int(random() % 256) - 128; y[i] = int(random() % 256) - 128;
            memory.bytes[uint64_t(a[0]) + i] = static_cast<unsigned char>(x[i]);
            memory.bytes[uint64_t(a[1]) + i] = static_cast<unsigned char>(y[i]);
        }
        for (unsigned i = 0; i < n / 32; ++i) {
            dx[i] = random() % 0x7c00; dy[i] = random() % 0x7c00;
            for (unsigned j = 0; j < 2; ++j) {
                memory.bytes[uint64_t(a[2]) + 2 * i + j] = dx[i] >> (8 * j);
                memory.bytes[uint64_t(a[3]) + 2 * i + j] = dy[i] >> (8 * j);
            }
        }
        const float result = accel_reference(n, x.data(), y.data(), dx.data(), dy.data());
        uint32_t expected; std::memcpy(&expected, &result, 4);
        memory.accesses.clear(); memory.fail_at = 0;
        configure(n, a); write(ACCEL_IRQ_ENABLE, 1); write(ACCEL_CTRL, ACCEL_START);
        const sc_time start = sc_time_stamp();
        expect(read(ACCEL_STATUS) == ACCEL_BUSY, "BUSY after START");
        if (n) { // Exercise ownership before the LSU gets a chance to run.
            write(ACCEL_N, n, false); write(ACCEL_MODE, 0, false);
            write(ACCEL_X_ADDR, 0, false); write(ACCEL_X, 0, false);
            write(ACCEL_CTRL, ACCEL_START, false);
        }
        wait_done(); wait(SC_ZERO_TIME);
        expect(read(ACCEL_ERROR_CODE) == 0, "successful DMA error code");
        expect(read(ACCEL_RESULT) == expected, "bit-exact reference result");
        uint32_t stored = 0;
        for (unsigned i = 0; i < 4; ++i) stored |= uint32_t(memory.bytes[uint64_t(a[4]) + i]) << (8 * i);
        expect(stored == expected, "external memory result");
        expect(irq.read(), "IRQ after external store");
        unsigned read_bytes = 0, writes = 0;
        for (auto &t : memory.accesses) {
            if (t.write) {
                ++writes; expect(t.address == a[4] && t.length == 4, "one result store");
                expect(t.time - start == memory.latency * double(memory.accesses.size() - 1) +
                       sc_time(dp_accel_compute_cycles(n) * ACCEL_V3_CLOCK_NS, SC_NS),
                       "scalar store follows memory target delays and measured computation");
            } else { expect(writes == 0, "loads precede result store"); read_bytes += t.length; }
        }
        expect(read_bytes == 2 * n + n / 8 && writes == 1, "exact transfer sizes");
        unsigned expected_packets = 1; // The result is one four-byte write.
        for (unsigned i = 0; i < 4; ++i) {
            // Each input is at most one page long, hence touches at most two pages.
            const unsigned bytes = i < 2 ? n : n / 16;
            const unsigned first_page = std::min(bytes, 4096u - (a[i] & 4095));
            expected_packets += (first_page + ACCEL_DMA_BURST - 1) / ACCEL_DMA_BURST +
                (bytes - first_page + ACCEL_DMA_BURST - 1) / ACCEL_DMA_BURST;
        }
        expect(memory.accesses.size() == expected_packets,
               "coalesced reads use full payloads except tails and 4 KiB splits");
        expect(memory.protocol_ok, "bounded bursts and valid physical addresses");
        expect(sc_time_stamp() - start >= memory.latency * double(memory.accesses.size()),
               "target DMA latency is still consumed");
        write(ACCEL_CTRL, ACCEL_ACK);
        wait(SC_ZERO_TIME); wait(SC_ZERO_TIME); // IRQ signal updates do not consume physical time.
        const auto status = read(ACCEL_STATUS);
        expect(status == 0 && !irq.read(), "ACK clears completion");
        ++jobs;
    }
    void batch_job(unsigned n, unsigned rows, std::mt19937 &random,
                   unsigned x_stride = ACCEL_BATCH_X_STRIDE,
                   unsigned dx_stride = ACCEL_BATCH_DX_STRIDE) {
        const uint32_t a[] = {0x100000, 0x200000, 0x300000, 0x400000, 0x500000};
        std::vector<int8_t> x(n), y(n);
        std::vector<uint16_t> dx(n / 32), dy(n / 32);
        uint32_t expected[ACCEL_MAX_ROWS];
        for (unsigned i = 0; i < n; ++i) {
            y[i] = int(random() % 256) - 128;
            memory.bytes[uint64_t(a[1]) + i] = static_cast<unsigned char>(y[i]);
        }
        for (unsigned i = 0; i < n / 32; ++i) {
            dy[i] = 0x3800;
            for (unsigned j = 0; j < 2; ++j) memory.bytes[uint64_t(a[3]) + 2*i+j] = dy[i] >> (8*j);
        }
        for (unsigned r = 0; r < rows; ++r) {
            for (unsigned i = 0; i < n; ++i) {
                x[i] = int(random() % 256) - 128;
                memory.bytes[uint64_t(a[0]) + r * x_stride + i] = static_cast<unsigned char>(x[i]);
            }
            for (unsigned i = 0; i < n / 32; ++i) {
                dx[i] = 0x3400 + (r % 3) * 0x400;
                for (unsigned j = 0; j < 2; ++j)
                    memory.bytes[uint64_t(a[2]) + r * dx_stride + 2*i+j] = dx[i] >> (8*j);
            }
            float value = accel_reference(n, x.data(), y.data(), dx.data(), dy.data());
            std::memcpy(expected + r, &value, 4);
        }
        configure(n, a);
        write(ACCEL_MODE, ACCEL_MODE_BATCH);
        write(ACCEL_ROWS, rows);
        write(ACCEL_X_STRIDE, x_stride);
        write(ACCEL_DX_STRIDE, dx_stride);
        write(ACCEL_IRQ_ENABLE, 1);
        memory.accesses.clear(); memory.fail_at = 0;
        auto started = sc_time_stamp();
        write(ACCEL_CTRL, ACCEL_START);
        write(ACCEL_ROWS, 1, false);
        write(ACCEL_X_STRIDE, 0, false);
        write(ACCEL_DX_STRIDE, 0, false);
        const sc_time compute = sc_time(dp_accel_compute_cycles(n) * ACCEL_V3_CLOCK_NS, SC_NS);
        const auto packets = [](uint64_t address, unsigned bytes) {
            const unsigned first = std::min(bytes, unsigned(4096 - (address & 4095)));
            return (first + ACCEL_DMA_BURST - 1) / ACCEL_DMA_BURST +
                   (bytes - first + ACCEL_DMA_BURST - 1) / ACCEL_DMA_BURST;
        };
        const sc_time activation_load = memory.latency * double(packets(a[1], n) + packets(a[3], n / 16));
        sc_time load_end = activation_load;
        sc_time compute_end[ACCEL_MAX_ROWS];
        sc_time row_load_start[ACCEL_MAX_ROWS];
        sc_time sequential = activation_load + compute * double(rows);
        unsigned expected_packets = 1 + packets(a[1], n) + packets(a[3], n / 16);
        for (unsigned r = 0; r < rows; ++r) {
            const unsigned count = packets(uint64_t(a[0]) + r * x_stride, n) +
                                   packets(uint64_t(a[2]) + r * dx_stride, n / 16);
            const sc_time load = memory.latency * double(count);
            row_load_start[r] = r < 2 ? load_end : std::max(load_end, compute_end[r - 2]);
            load_end = row_load_start[r] + load;
            compute_end[r] = (r ? std::max(load_end, compute_end[r - 1]) : load_end) + compute;
            sequential += load;
            expected_packets += count;
        }
        const sc_time pipelined = compute_end[rows - 1];
        while (!(read(ACCEL_STATUS) & ACCEL_DONE)) wait(1, SC_US);
        wait(SC_ZERO_TIME);
        expect(read(ACCEL_ERROR_CODE) == 0 && irq.read(), "batch completion and IRQ");
        unsigned reads = 0, y_reads = 0, writes = 0;
        for (auto &t : memory.accesses) {
            if (t.write) {
                ++writes;
                expect(t.address == a[4] && t.length == 4 * rows, "one batch result array store");
                expect(t.time - started == pipelined,
                       "batch store follows overlapped loads/computation and pipeline drain");
                if (rows > 1 && n && memory.latency != SC_ZERO_TIME)
                    expect(t.time - started < sequential, "double buffering beats serialized stage timing");
            } else {
                expect(!writes, "all batch loads before store");
                reads += t.length;
                if (n && rows > 1 && t.address == uint64_t(a[0]) + x_stride)
                    expect(t.time - started == row_load_start[1],
                           "row 1 starts loading while row 0 computes");
                if (n && rows > 2 && t.address == uint64_t(a[0]) + 2 * x_stride)
                    expect(t.time - started >= compute_end[0],
                           "row 2 waits for compute to release the first bank");
                if ((t.address >= a[1] && t.address < uint64_t(a[1]) + n) ||
                    (t.address >= a[3] && t.address < uint64_t(a[3]) + n / 16)) y_reads += t.length;
            }
        }
        expect(reads == (rows + 1) * (n + n / 16), "batch reuses activation bytes");
        expect(y_reads == n + n / 16 && writes == 1, "activation fetched once and one output store");
        expect(memory.accesses.size() == expected_packets,
               "batch respects coalescing, tails and per-row page boundaries");
        for (unsigned r = 0; r < rows; ++r) {
            uint32_t bits = 0;
            for (unsigned j = 0; j < 4; ++j) bits |= uint32_t(memory.bytes[uint64_t(a[4]) + 4*r+j]) << (8*j);
            expect(bits == expected[r], "batch row matches reference");
        }
        expect(read(ACCEL_RESULT) == expected[0], "RESULT exposes first batch row");
        expect(memory.protocol_ok, "batch AXI burst bounds");
        write(ACCEL_CTRL, ACCEL_ACK);
        wait(SC_ZERO_TIME); wait(SC_ZERO_TIME);
        expect(read(ACCEL_STATUS) == 0 && !irq.read(), "batch ACK clears completion");
        ++jobs;
    }
    void batch_errors(const uint32_t *a) {
        configure(32, a); write(ACCEL_MODE, ACCEL_MODE_BATCH);
        for (unsigned rows : {0u, 9u}) {
            write(ACCEL_ROWS, rows); memory.accesses.clear(); write(ACCEL_CTRL, ACCEL_START);
            expect(read(ACCEL_ERROR_CODE) == ACCEL_BAD_ROWS && memory.accesses.empty(), "invalid batch rows before DMA");
        }
        write(ACCEL_ROWS, 8); write(ACCEL_X_STRIDE, 4096); write(ACCEL_DX_STRIDE, 256);
        for (unsigned reg : {ACCEL_X_ADDR, ACCEL_DX_ADDR, ACCEL_DST_ADDR}) {
            write(reg, 0x7ffffffcu); memory.accesses.clear(); write(ACCEL_CTRL, ACCEL_START);
            expect(read(ACCEL_ERROR_CODE) == ACCEL_BAD_ADDRESS && memory.accesses.empty(), "batch span/stride checked before DMA");
            write(reg, a[(reg - ACCEL_X_ADDR) / 4]);
        }
        write(ACCEL_X_ADDR, 0x7ffff000u); memory.accesses.clear(); write(ACCEL_CTRL, ACCEL_START);
        expect(read(ACCEL_ERROR_CODE) == ACCEL_BAD_ADDRESS && memory.accesses.empty(), "later batch row cannot cross DDR end");
        write(ACCEL_X_ADDR, a[0]);
        write(ACCEL_DX_STRIDE, 1); memory.accesses.clear(); write(ACCEL_CTRL, ACCEL_START);
        expect(read(ACCEL_ERROR_CODE) == ACCEL_BAD_ADDRESS && memory.accesses.empty(), "batch scale stride alignment");
        write(ACCEL_DX_STRIDE, 256);
        memory.accesses.clear(); memory.fail_at = 5; write(ACCEL_CTRL, ACCEL_START);
        while (!(read(ACCEL_STATUS) & ACCEL_DONE)) wait(1, SC_US);
        expect(read(ACCEL_ERROR_CODE) == ACCEL_READ_ERROR, "mid-batch read error");
        for (auto &t : memory.accesses) expect(!t.write, "failed batch publishes no results");
        write(ACCEL_N, 0);
        memory.accesses.clear(); memory.fail_at = 1; write(ACCEL_CTRL, ACCEL_START);
        while (!(read(ACCEL_STATUS) & ACCEL_DONE)) wait(1, SC_US);
        expect(read(ACCEL_ERROR_CODE) == ACCEL_WRITE_ERROR, "batch result write error");
        memory.fail_at = 0; write(ACCEL_CTRL, ACCEL_ACK);
    }
    void activation_reuse() {
        for (unsigned n : {32u, 4096u}) {
            const uint32_t a[] = {0x100000, 0x200000, 0x300000, 0x400000, 0x500000};
            configure(n, a); write(ACCEL_MODE, ACCEL_MODE_BATCH);
            write(ACCEL_ROWS, 8); write(ACCEL_X_STRIDE, 4096); write(ACCEL_DX_STRIDE, 256);
            write(ACCEL_IRQ_ENABLE, 1);
            expect(read(ACCEL_MODE) & ACCEL_MODE_CAP_REUSE_Y, "activation reuse capability");
            write(ACCEL_REUSE_Y, 2, false);
            for (unsigned i = 0; i < n; ++i) memory.bytes[a[1] + i] = 2;
            for (unsigned b = 0; b < n / 32; ++b) {
                memory.bytes[a[3] + 2*b] = 0; memory.bytes[a[3] + 2*b + 1] = 0x3c;
            }
            for (unsigned r = 0; r < 8; ++r) {
                for (unsigned i = 0; i < n; ++i) memory.bytes[a[0] + r * 4096 + i] = r + 1;
                for (unsigned b = 0; b < n / 32; ++b) {
                    memory.bytes[a[2] + r * 256 + 2*b] = 0;
                    memory.bytes[a[2] + r * 256 + 2*b + 1] = 0x3c;
                }
            }
            const auto stale = [&]() {
                memory.accesses.clear(); write(ACCEL_REUSE_Y, 1); write(ACCEL_CTRL, ACCEL_START);
                expect(read(ACCEL_ERROR_CODE) == ACCEL_BAD_ACTIVATION && memory.accesses.empty(),
                       "invalid resident activation rejected before DMA");
                write(ACCEL_CTRL, ACCEL_ACK);
            };
            const auto run_batch = [&](bool reuse, unsigned y) {
                memory.accesses.clear(); memory.fail_at = 0;
                write(ACCEL_REUSE_Y, reuse); write(ACCEL_CTRL, ACCEL_START);
                write(ACCEL_REUSE_Y, !reuse, false);
                wait_done(); wait(SC_ZERO_TIME);
                expect(read(ACCEL_ERROR_CODE) == 0 && irq.read(), "resident batch completes with IRQ");
                unsigned bytes = 0, activation_bytes = 0;
                for (auto &t : memory.accesses) if (!t.write) {
                    bytes += t.length;
                    if (t.address == a[1] || t.address == a[3]) activation_bytes += t.length;
                }
                expect(bytes == (reuse ? 8u : 9u) * (n + n / 16) && activation_bytes == (reuse ? 0u : n + n / 16),
                       "reuse skips exactly the activation reads");
                expect(memory.accesses.size() == (reuse ? 17u : 19u),
                       "aligned batch uses full-vector payloads and skips two activation requests on reuse");
                for (unsigned r = 0; r < 8; ++r) {
                    float expected = float(n * (r + 1) * y); uint32_t bits;
                    std::memcpy(&bits, &expected, 4);
                    uint32_t actual = 0;
                    for (unsigned j = 0; j < 4; ++j) actual |= uint32_t(memory.bytes[a[4] + r * 4 + j]) << (8 * j);
                    expect(actual == bits, "resident activation preserves every row result");
                }
                write(ACCEL_CTRL, ACCEL_ACK); ++jobs;
            };
            stale(); run_batch(false, 2);
            // Poison DRAM while explicitly requesting the retained SRAM value.
            for (unsigned i = 0; i < n; ++i) memory.bytes[a[1] + i] = 3;
            run_batch(true, 2); run_batch(false, 3);
            write(ACCEL_N, n == 32 ? 64 : 32); stale(); write(ACCEL_N, n); stale();
            run_batch(false, 3);
            write(ACCEL_DY_ADDR, a[3] + 2); stale(); write(ACCEL_DY_ADDR, a[3]);
            run_batch(false, 3);
            write(ACCEL_MODE, ACCEL_MODE_PIO); write(ACCEL_MODE, ACCEL_MODE_BATCH); stale();
            run_batch(false, 3);
            write(ACCEL_Y, 0); stale(); run_batch(false, 3);
            for (unsigned failure : {1u, 17u}) { // Reused batch: 16 input reads, then result store.
                memory.accesses.clear(); memory.fail_at = failure;
                write(ACCEL_REUSE_Y, 1); write(ACCEL_CTRL, ACCEL_START); wait_done();
                expect(read(ACCEL_ERROR_CODE) == (failure == 1 ? ACCEL_READ_ERROR : ACCEL_WRITE_ERROR),
                       "transfer error invalidates resident activation");
                stale(); run_batch(false, 3);
            }
            write(ACCEL_REUSE_Y, 1); write(ACCEL_MODE, ACCEL_MODE_BATCH);
            expect(read(ACCEL_REUSE_Y) == 0, "legacy MODE programming clears reuse request");
        }
    }
    void stream_job(unsigned n, unsigned rows, unsigned offset, std::mt19937 &random,
                    unsigned failure = 0, bool ocm = false) {
        const unsigned row_bytes = n + n / 16;
        const uint32_t base = ocm ? 0xfffc0000u : 0x100000u;
        const uint32_t a[] = {base + offset, ocm ? 0xfffd0000u : 0x200000u, base + offset + n,
                              ocm ? 0xfffe0000u : 0x400000u, ocm ? 0xfffec000u : 0x500000u};
        std::vector<int8_t> x(n), y(n);
        std::vector<uint16_t> dx(n / 32), dy(n / 32, 0x3800);
        uint32_t expected[ACCEL_MAX_ROWS];
        for (unsigned i = 0; i < n; ++i) {
            y[i] = int(random() % 256) - 128;
            memory.bytes[uint64_t(a[1]) + i] = static_cast<unsigned char>(y[i]);
        }
        for (unsigned i = 0; i < n / 32; ++i) {
            memory.bytes[uint64_t(a[3]) + i*2] = 0;
            memory.bytes[uint64_t(a[3]) + i*2+1] = 0x38;
        }
        for (unsigned r = 0; r < rows; ++r) {
            for (unsigned i = 0; i < n; ++i) {
                x[i] = int(random() % 256) - 128;
                memory.bytes[uint64_t(a[0]) + r*row_bytes+i] = static_cast<unsigned char>(x[i]);
            }
            for (unsigned i = 0; i < n / 32; ++i) {
                dx[i] = 0x3000 + (random() % 0x1000);
                for (unsigned j = 0; j < 2; ++j)
                    memory.bytes[uint64_t(a[2]) + r*row_bytes+i*2+j] = dx[i] >> (8*j);
            }
            float value = accel_reference(n, x.data(), y.data(), dx.data(), dy.data());
            std::memcpy(expected+r, &value, 4);
        }
        configure(n, a); write(ACCEL_MODE, ACCEL_MODE_BATCH);
        write(ACCEL_ROWS, rows); write(ACCEL_X_STRIDE, row_bytes); write(ACCEL_DX_STRIDE, row_bytes);
        const unsigned stream_packets = row_bytes ? (offset + rows*row_bytes + 4095)/4096 : 0;
        for (unsigned repeat = 0; repeat < (failure ? 1u : 2u); ++repeat) {
            memory.accesses.clear(); memory.fail_at = failure;
            write(ACCEL_REUSE_Y, repeat);
            write(ACCEL_CTRL, ACCEL_START);
            write(ACCEL_X_STRIDE, 0, false); // Descriptors remain immutable while BUSY.
            wait_done(); wait(SC_ZERO_TIME);
            if (failure) {
                const bool store_error = failure == stream_packets + (n ? 2 : 0) + 1;
                expect(read(ACCEL_ERROR_CODE) == (store_error ? ACCEL_WRITE_ERROR : ACCEL_READ_ERROR),
                       "stream error propagates after banks drain");
                expect(memory.accesses.size() == failure, "stream fault stops additional DMA");
                for (auto &t : memory.accesses) if (!store_error)
                    expect(!t.write, "failed stream publishes no partial results");
                write(ACCEL_REUSE_Y, 1); memory.accesses.clear();
                write(ACCEL_CTRL, ACCEL_START);
                expect(read(ACCEL_ERROR_CODE) == ACCEL_BAD_ACTIVATION && memory.accesses.empty(),
                       "stream fault invalidates resident activation before next START");
                write(ACCEL_CTRL, ACCEL_ACK);
                continue;
            }
            expect(read(ACCEL_ERROR_CODE) == 0 && irq.read(), "stream completion after result store");
            unsigned read_bytes = 0, weight_bytes = 0, stores = 0;
            for (auto &t : memory.accesses) {
                if (t.write) {
                    ++stores;
                    expect(t.address == a[4] && t.length == rows*4, "one stream output array");
                } else {
                    read_bytes += t.length;
                    const uint64_t end = t.address + t.length;
                    if (t.address >= a[0] && t.address < uint64_t(a[0]) + rows*row_bytes) {
                        weight_bytes += t.length;
                        expect(end <= uint64_t(a[0]) + rows*row_bytes, "stream never reads beyond batch tail");
                    }
                }
            }
            expect(read_bytes == (rows + (repeat ? 0 : 1))*row_bytes && weight_bytes == rows*row_bytes,
                   "stream reads exact input bytes, including activation reuse");
            expect(stores == 1 && memory.accesses.size() == stream_packets + (n && !repeat ? 2 : 0) + 1,
                   "stream coalesces rows into page-bounded payloads");
            expect(memory.protocol_ok, "stream respects DDR/OCM spans and 4 KiB boundaries");
            for (unsigned r = 0; r < rows; ++r) {
                uint32_t result = 0;
                for (unsigned j = 0; j < 4; ++j) result |= uint32_t(memory.bytes[uint64_t(a[4])+r*4+j]) << (8*j);
                expect(result == expected[r], "stream row equals scalar golden reference");
            }
            write(ACCEL_CTRL, ACCEL_ACK);
            wait(SC_ZERO_TIME); wait(SC_ZERO_TIME);
            ++jobs;
        }
        memory.fail_at = 0;
    }
    void watchdog() {
        wait(20, SC_SEC);
        expect(false, "DMA FIFO pipeline deadlocked");
        sc_stop();
    }
    void run() {
        std::mt19937 random(382);
        uint32_t ddr[] = {0x00100fffu, 0x00200ff1u, 0x00300ffeu, 0x00400ffeu, 0x00500000u};
        uint32_t ocm[] = {0xfffc0000u, 0xfffc1000u, 0xfffc2000u, 0xfffc2100u, 0xfffffffcu};
        uint32_t edge[] = {0x7ffff000u, 0x7fffe000u, 0x7fffdf00u, 0x7fffde00u, 0x7ffffffcu};
        for (unsigned n = 0; n <= 4096; n += 32) job(n, ddr, random);
        job(4096, ocm, random); job(4096, edge, random);
        for (unsigned i = 0; i < 256; ++i) job((random() % 129) * 32, ddr, random);

        expect(read(ACCEL_MODE) & ACCEL_MODE_CAP_BATCH8, "batch capability available");
        for (unsigned n : {0u, 32u, 64u, 96u, 4096u})
            for (unsigned rows = 1; rows <= 8; ++rows) batch_job(n, rows, random);
        // Zero-delay memory still respects FIFO ownership and measured computation.
        const auto saved_latency = memory.latency;
        memory.latency = SC_ZERO_TIME; memory.annotate_only = true;
        job(0, ddr, random); job(4096, ddr, random);
        batch_job(32, 8, random);
        // Memory-bound pipeline: exercise backpressure with much slower target service.
        memory.latency = sc_time(2, SC_US);
        batch_job(32, 8, random);
        // Balanced load/compute stages: one row loads in exactly its compute time.
        memory.latency = sc_time(195, SC_NS);
        batch_job(32, 8, random);
        memory.latency = saved_latency; memory.annotate_only = false;
        batch_job(4096, 8, random, ACCEL_BATCH_X_STRIDE + 512, 512);
        batch_errors(ddr);
        activation_reuse();
        expect(read(ACCEL_MODE) & ACCEL_MODE_CAP_WEIGHT_STREAM, "weight-stream capability");
        for (unsigned n = 0; n <= ACCEL_MAX_ELEMENTS; n += ACCEL_BLOCK_SIZE)
            for (unsigned rows = 1; rows <= ACCEL_MAX_ROWS; ++rows)
                stream_job(n, rows, 0, random);
        for (bool annotated : {false, true}) {
            memory.annotate_only = annotated;
            for (unsigned n : {32u, 96u, 1024u, 4096u})
                for (unsigned offset : {2u, 4080u, 4094u}) stream_job(n, 8, offset, random);
        }
        stream_job(32, 8, 0, random, 0, true);
        stream_job(4096, 8, 4094, random, 0, true);
        memory.latency = SC_ZERO_TIME;
        stream_job(32, 8, 0, random); stream_job(4096, 8, 4094, random);
        memory.latency = saved_latency; memory.annotate_only = false;
        for (unsigned failure = 1; failure <= 12; ++failure) {
            stream_job(4096, 8, 0, random, failure);
            stream_job(4096, 8, 0, random); // Immediate recovery must not retain stale FIFO tokens.
        }

        // Fail every possible read in an eight-row N=32 batch, then immediately
        // start a fresh batch. Queued/in-flight banks must drain without stale tokens.
        const uint32_t pipeline_addresses[] = {0x100000u, 0x200000u, 0x300000u, 0x400000u, 0x500000u};
        for (unsigned fail = 1; fail <= 18; ++fail) {
            configure(32, pipeline_addresses); write(ACCEL_MODE, ACCEL_MODE_BATCH);
            write(ACCEL_ROWS, 8); write(ACCEL_X_STRIDE, ACCEL_BATCH_X_STRIDE);
            write(ACCEL_DX_STRIDE, ACCEL_BATCH_DX_STRIDE);
            memory.accesses.clear(); memory.fail_at = fail;
            write(ACCEL_CTRL, ACCEL_START); wait_done();
            expect(read(ACCEL_ERROR_CODE) == ACCEL_READ_ERROR, "pipeline read error drains before completion");
            expect(memory.accesses.size() == fail, "read failure stops additional DMA");
            for (auto &t : memory.accesses) expect(!t.write, "failed pipeline stores no partial results");
            batch_job(32, 8, random);
        }

        for (unsigned index = 0; index < 5; ++index) {
            for (uint32_t bad : {0x80000000u, 0xfffbffffu, 0xffffffffu}) {
                uint32_t a[5]; std::copy(ddr, ddr + 5, a); a[index] = bad;
                configure(4096, a); memory.accesses.clear(); write(ACCEL_CTRL, ACCEL_START);
                expect(read(ACCEL_ERROR_CODE) == ACCEL_BAD_ADDRESS, "invalid span rejected");
                expect(memory.accesses.empty(), "invalid descriptor issues no DMA");
            }
        }
        for (unsigned index : {2u, 3u, 4u}) {
            uint32_t a[5]; std::copy(ddr, ddr + 5, a); ++a[index];
            configure(32, a); write(ACCEL_CTRL, ACCEL_START);
            expect(read(ACCEL_ERROR_CODE) == ACCEL_BAD_ADDRESS, "scale/result alignment");
        }
        configure(33, ddr); write(ACCEL_CTRL, ACCEL_START);
        expect(read(ACCEL_ERROR_CODE) == ACCEL_BAD_LENGTH, "DMA invalid length");

        // Read failure halts loading; write failure must not report success.
        configure(32, ddr); memory.accesses.clear(); memory.fail_at = 2;
        write(ACCEL_CTRL, ACCEL_START); wait_done();
        expect(read(ACCEL_ERROR_CODE) == ACCEL_READ_ERROR, "read error propagated");
        expect(memory.accesses.size() == 2, "no compute/store after load failure");
        configure(0, ddr); memory.accesses.clear(); memory.fail_at = 1;
        write(ACCEL_CTRL, ACCEL_START); wait_done();
        expect(read(ACCEL_ERROR_CODE) == ACCEL_WRITE_ERROR, "write error propagated");

        access(ACCEL_MODE, true, ACCEL_MODE_DMA, true, true);
        access(ACCEL_CTRL, true, ACCEL_START, true, true);
        expect(access(ACCEL_ERROR_CODE, false, 0, true, true) == ACCEL_NO_MASTER,
               "unbound DMA socket completes with error");
        // Observe BUSY/DONE/IRQ throughout a deliberately slow result write.
        memory.latency = sc_time(10, SC_US); memory.fail_at = 0;
        memory.annotate_only = true;
        memory.accesses.clear(); configure(0, ddr); write(ACCEL_CTRL, ACCEL_START);
        wait(memory.latency * 0.5);
        expect(read(ACCEL_PHASE) == ACCEL_STORE, "STORE phase observable");
        expect(read(ACCEL_STATUS) == ACCEL_BUSY && !irq.read(), "no DONE before store acknowledgment");
        wait_done();
        std::printf("DMA tests: %d numerical jobs, %d failures\n", jobs, failures);
        completed = true;
        suite_finished.notify(SC_ZERO_TIME);
    }
};

} // namespace dma_suite

struct PioSetup {
    std::unique_ptr<DpAccel> pio_accel;
    std::unique_ptr<DpAccelDma> dma_accel;
    iconnect<1,1> bus;
    pio_suite::Testbench test;
    sc_signal<bool> irq;
    PioSetup(const char *name, bool dma_model)
        : bus(sc_gen_unique_name("pio_bus")), test(name), irq(sc_gen_unique_name("pio_irq")) {
        test.irq(irq);
        test.socket.bind(*bus.t_sk[0]);
        if (dma_model) {
            dma_accel.reset(new DpAccelDma("dma_pio_accelerator"));
            dma_accel->irq(irq);
            bus.memmap(ACCEL_BASE, ACCEL_MAP_SIZE-1, ADDRMODE_RELATIVE, -1, dma_accel->socket);
        } else {
            pio_accel.reset(new DpAccel("pio_accelerator"));
            pio_accel->irq(irq);
            bus.memmap(ACCEL_BASE, ACCEL_MAP_SIZE-1, ADDRMODE_RELATIVE, -1, pio_accel->socket);
        }
    }
};
struct DmaSetup {
    DpAccelDma accel, unbound;
    dma_suite::Memory memory;
    dma_suite::Test test;
    sc_signal<bool> irq, unused_irq;
    DmaSetup() : accel("dma_accelerator"), unbound("unbound"), memory("memory"),
        test("dma_test",memory), irq("dma_irq"), unused_irq("unused_irq") {
        test.control.bind(accel.socket); test.unbound_control.bind(unbound.socket);
        accel.master_socket.bind(memory.socket);
        accel.irq(irq); test.irq(irq); unbound.irq(unused_irq);
    }
};
struct Completion : sc_module {
    PioSetup *pio, *dma_pio;
    DmaSetup *dma;
    SC_HAS_PROCESS(Completion);
    Completion(sc_module_name name, PioSetup *p, PioSetup *dp, DmaSetup *d)
        : sc_module(name), pio(p), dma_pio(dp), dma(d) { SC_THREAD(monitor); }
    bool done() const {
        return (!pio || pio->test.completed) && (!dma_pio || dma_pio->test.completed) &&
               (!dma || dma->test.completed);
    }
    void monitor() {
        while (!done()) wait(suite_finished);
        sc_stop();
    }
};
int sc_main(int argc, char **argv) {
    const char *selection = "all";
    if (argc == 2 && !std::strcmp(argv[1],"--help")) {
        std::printf("Usage: %s [--test pio|dma-pio|dma|all]\n",argv[0]);
        return 0;
    }
    if (argc == 3 && !std::strcmp(argv[1],"--test")) selection = argv[2];
    else if (argc != 1) { std::fprintf(stderr,"Use --test pio|dma-pio|dma|all\n"); return 2; }
    bool all = !std::strcmp(selection,"all");
    bool run_pio = all || !std::strcmp(selection,"pio");
    bool run_dma_pio = all || !std::strcmp(selection,"dma-pio");
    bool run_dma = all || !std::strcmp(selection,"dma");
    if (!run_pio && !run_dma_pio && !run_dma) {
        std::fprintf(stderr,"Unknown test: %s\n",selection); return 2;
    }
    std::unique_ptr<PioSetup> pio, dma_pio;
    std::unique_ptr<DmaSetup> dma;
    if (run_pio) pio.reset(new PioSetup("pio_test",false));
    if (run_dma_pio) dma_pio.reset(new PioSetup("dma_pio_test",true));
    if (run_dma) dma.reset(new DmaSetup());
    Completion completion("completion",pio.get(),dma_pio.get(),dma.get());
    sc_start(sc_time(20,SC_SEC));
    unsigned failures = (pio ? pio->test.failures : 0) +
        (dma_pio ? dma_pio->test.failures : 0) + (dma ? dma->test.failures : 0);
    bool passed = completion.done() && sc_end_of_simulation_invoked() && failures == 0;
    std::printf("%s selected test suites: %s; %u failures\n", passed ? "PASS" : "FAIL",selection,failures);
    return passed ? 0 : 1;
}
