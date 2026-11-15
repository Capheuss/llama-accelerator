#ifndef LAB3_DP_ACCEL_H
#define LAB3_DP_ACCEL_H

#include "../timing/dp_accel_timing.h"

// Shared C/kernel ABI. The SystemC model below is available only to C++.
/* Shared little-endian MMIO ABI for SystemC and ARM software. */
#define ACCEL_BASE          0xa1000000u
#define ACCEL_MAP_SIZE      0x4000u
#define ACCEL_CTRL          0x00u
#define ACCEL_STATUS        0x04u
#define ACCEL_N             0x08u
#define ACCEL_RESULT        0x0cu
#define ACCEL_IRQ_ENABLE    0x10u
#define ACCEL_ERROR_CODE    0x14u
#define ACCEL_CYCLES        0x18u
#define ACCEL_CLOCK_NS      0x1cu

#define ACCEL_START         1u
#define ACCEL_ACK           2u
#define ACCEL_BUSY          1u
#define ACCEL_DONE          2u
#define ACCEL_ERROR         4u
#define ACCEL_BAD_LENGTH    1u

#define ACCEL_BLOCK_SIZE    32u
#define ACCEL_MAX_BLOCKS    128u
#define ACCEL_MAX_ELEMENTS  (ACCEL_BLOCK_SIZE * ACCEL_MAX_BLOCKS)
#define ACCEL_X             0x1000u
#define ACCEL_Y             0x2000u
#define ACCEL_DX            0x3000u
#define ACCEL_DY            0x3100u
#define ACCEL_SCRATCH_END   0x3200u
#define ACCEL_SCRATCH_BYTES (ACCEL_SCRATCH_END - ACCEL_X)

/* Retained maximum-length constant; execution uses dp_accel_compute_cycles(n). */
#define ACCEL_V3_CYCLES     DP_ACCEL_TIMING_MAX_CYCLES
#define ACCEL_V3_CLOCK_NS   DP_ACCEL_TIMING_CLOCK_NS
#define ACCEL_PL_IRQ        5u

#ifdef __cplusplus
#include <array>
#include <cstdint>
#include <systemc>
#include <tlm>
#include <tlm_utils/simple_target_socket.h>

class DpAccel : public sc_core::sc_module {
public:
    tlm_utils::simple_target_socket<DpAccel> socket;
    sc_core::sc_out<bool> irq;

    SC_HAS_PROCESS(DpAccel);
    explicit DpAccel(sc_core::sc_module_name name);

private:
    // One input bank; writes are rejected while the worker owns it.
    std::array<std::uint8_t, ACCEL_SCRATCH_BYTES> scratch_{};
    std::uint32_t n_ = 0;
    std::uint32_t result_ = 0;
    std::uint32_t error_ = 0;
    bool busy_ = false;
    bool done_ = false;
    bool irq_enabled_ = false;
    sc_core::sc_event start_event_, irq_event_;

    void b_transport(tlm::tlm_generic_payload &trans, sc_core::sc_time &delay);
    void run();
    void update_irq();
    std::uint32_t read_register(std::uint64_t address) const;
    bool write_register(std::uint64_t address, std::uint32_t value);
    float scale_at(unsigned offset, unsigned block) const;
};
#endif // __cplusplus

#endif // LAB3_DP_ACCEL_H
