#ifndef LAB3_DP_ACCEL_DMA_H
#define LAB3_DP_ACCEL_DMA_H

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
#define ACCEL_MODE          0x20u
#define ACCEL_X_ADDR        0x24u
#define ACCEL_Y_ADDR        0x28u
#define ACCEL_DX_ADDR       0x2cu
#define ACCEL_DY_ADDR       0x30u
#define ACCEL_DST_ADDR      0x34u
#define ACCEL_PHASE         0x38u
#define ACCEL_ROWS          0x3cu
#define ACCEL_X_STRIDE      0x40u
#define ACCEL_DX_STRIDE     0x44u
#define ACCEL_REUSE_Y       0x48u /* 1 requests the resident Y/DY for this job. */

#define ACCEL_MODE_PIO      0u
#define ACCEL_MODE_DMA      1u
#define ACCEL_MODE_BATCH    2u
#define ACCEL_MODE_CAP_BATCH8 0x10000u /* Read-only capability in MODE. */
#define ACCEL_MODE_CAP_REUSE_Y 0x20000u
#define ACCEL_MODE_CAP_WEIGHT_STREAM 0x40000u
#define ACCEL_MAX_ROWS      8u
#define ACCEL_IDLE          0u
#define ACCEL_LOAD          1u
#define ACCEL_COMPUTE       2u
#define ACCEL_STORE         3u
#define ACCEL_DDR_END       0x80000000ULL /* exclusive */
#define ACCEL_OCM_BASE      0xfffc0000ULL
#define ACCEL_OCM_END       0x100000000ULL /* exclusive */
#define ACCEL_DMA_BURST     4096u /* Coalesced TLM payload; still split at 4 KiB. */

#define ACCEL_START         1u
#define ACCEL_ACK           2u
#define ACCEL_BUSY          1u
#define ACCEL_DONE          2u
#define ACCEL_ERROR         4u
#define ACCEL_BAD_LENGTH    1u
#define ACCEL_BAD_ADDRESS   2u
#define ACCEL_READ_ERROR    3u
#define ACCEL_WRITE_ERROR   4u
#define ACCEL_NO_MASTER     5u
#define ACCEL_BAD_ROWS      6u
#define ACCEL_BAD_ACTIVATION 7u

#define ACCEL_BLOCK_SIZE    32u
#define ACCEL_MAX_BLOCKS    128u
#define ACCEL_MAX_ELEMENTS  (ACCEL_BLOCK_SIZE * ACCEL_MAX_BLOCKS)
#define ACCEL_X             0x1000u
#define ACCEL_Y             0x2000u
#define ACCEL_DX            0x3000u
#define ACCEL_DY            0x3100u
#define ACCEL_SCRATCH_END   0x3200u
#define ACCEL_SCRATCH_BYTES (ACCEL_SCRATCH_END - ACCEL_X)
/* Internal storage only; MMIO and existing ARM buffer offsets are unchanged. */
#define ACCEL_WEIGHT_BANK_BYTES (ACCEL_MAX_ELEMENTS + ACCEL_MAX_BLOCKS * 2u)
#define ACCEL_LOCAL_INPUT_BYTES (ACCEL_SCRATCH_BYTES + ACCEL_WEIGHT_BANK_BYTES + ACCEL_DMA_BURST)

/* Retained maximum-length constant; execution uses dp_accel_compute_cycles(n). */
#define ACCEL_V3_CYCLES     DP_ACCEL_TIMING_MAX_CYCLES
#define ACCEL_V3_CLOCK_NS   DP_ACCEL_TIMING_CLOCK_NS
#define ACCEL_PL_IRQ        5u
/* ZynqMP PL-to-PS bank 0 starts at GIC SPI 89 (hardware interrupt ID 121). */
#define ACCEL_GIC_SPI       (89u + ACCEL_PL_IRQ)

#include <linux/types.h>
#include <linux/ioctl.h>

/* Offsets inside one Linux-owned coherent DMA allocation, not MMIO offsets. */
#define ACCEL_LEGACY_BUFFER_BYTES 0x4000u
#define ACCEL_BUFFER_BYTES 0x10000u
#define ACCEL_BUFFER_X     0x0000u
#define ACCEL_BUFFER_Y     0x1000u
#define ACCEL_BUFFER_DX    0x2000u
#define ACCEL_BUFFER_DY    0x2100u
#define ACCEL_BUFFER_OUT   0x2200u
/* Batch weights live after the legacy scalar region; Y/DY are shared. */
#define ACCEL_BATCH_X      0x4000u
#define ACCEL_BATCH_DX     0xc000u
#define ACCEL_BATCH_OUT    0xc800u
#define ACCEL_BATCH_X_STRIDE ACCEL_MAX_ELEMENTS
#define ACCEL_BATCH_DX_STRIDE (ACCEL_MAX_BLOCKS * 2u)
#define ACCEL_DMA_FEAT_BATCH8 1u
#define ACCEL_DMA_FEAT_REUSE_Y 2u
#define ACCEL_DMA_FEAT_WEIGHT_STREAM 4u
#define ACCEL_DMA_BATCH_REUSE_Y 1u /* Optional bits in accel_dma_batch.reserved. */
#define ACCEL_DMA_BATCH_WEIGHT_STREAM 2u
/* Compact stream at ACCEL_BATCH_X: [N value bytes][N/16 scale bytes] per row. */
struct accel_dma_info { __u64 dma_address; __u32 bytes; __u32 features; };
struct accel_dma_job { __u32 n; __u32 error; __u32 result_bits; __u32 reserved; };
struct accel_dma_batch {
    __u32 n, rows, error, reserved; /* reserved contains optional ACCEL_DMA_BATCH_* bits. */
    __u32 result_bits[ACCEL_MAX_ROWS];
};
#define ACCEL_DMA_INFO _IOR('Q', 0, struct accel_dma_info)
#define ACCEL_DMA_RUN  _IOWR('Q', 1, struct accel_dma_job)
#define ACCEL_DMA_BATCH _IOWR('Q', 2, struct accel_dma_batch)

#ifdef __cplusplus
#include <array>
#include <cstdint>
#include <systemc>
#include <tlm>
#include <tlm_utils/simple_target_socket.h>
#include <tlm_utils/simple_initiator_socket.h>

class DpAccelDma : public sc_core::sc_module {
public:
    tlm_utils::simple_target_socket<DpAccelDma> socket;
    tlm_utils::simple_initiator_socket_optional<DpAccelDma> master_socket;
    sc_core::sc_out<bool> irq;

    SC_HAS_PROCESS(DpAccelDma);
    explicit DpAccelDma(sc_core::sc_module_name name);

private:
    // MMIO-visible bank A and shared activation; bank B is private to DMA.
    // All MMIO writes to input SRAM remain rejected while BUSY.
    std::array<std::uint8_t, ACCEL_SCRATCH_BYTES> scratch_{};
    std::array<std::uint8_t, ACCEL_WEIGHT_BANK_BYTES> weight_bank_b_{};
    std::array<std::uint8_t, ACCEL_DMA_BURST> weight_stream_{};
    sc_core::sc_fifo<unsigned> free_banks_, ready_banks_;
    std::array<unsigned, 2> bank_rows_{};
    std::array<std::uint32_t, ACCEL_MAX_ROWS> row_results_{};
    bool load_failed_ = false, computing_ = false;
    bool reuse_y_ = false, activation_valid_ = false;
    std::uint32_t activation_n_ = 0;
    static constexpr unsigned end_batch_ = 2;
    std::uint32_t n_ = 0;
    std::uint32_t result_ = 0;
    std::uint32_t error_ = 0;
    std::uint32_t mode_ = ACCEL_MODE_PIO, phase_ = ACCEL_IDLE;
    std::array<std::uint32_t, 5> addresses_{};
    std::uint32_t pending_result_ = 0;
    std::uint32_t rows_ = 1, x_stride_ = 0, dx_stride_ = 0;
    bool busy_ = false;
    bool done_ = false;
    bool irq_enabled_ = false;
    sc_core::sc_event start_event_, irq_event_;
    sc_core::sc_event load_event_, compute_done_event_;
    void b_transport(tlm::tlm_generic_payload &trans, sc_core::sc_time &delay);
    void run();
    void load_store();
    std::uint8_t *weight_values(unsigned bank);
    std::uint8_t *weight_scales(unsigned bank);
    std::uint32_t compute_row(unsigned bank);
    bool valid_addresses() const;
    bool transfer(tlm::tlm_command command, std::uint64_t address,
                  unsigned char *data, unsigned length);
    void finish(std::uint32_t error, std::uint32_t result = 0);
    void update_irq();
    std::uint32_t read_register(std::uint64_t address) const;
    bool write_register(std::uint64_t address, std::uint32_t value);
    static float scale_at(const std::uint8_t *scales, unsigned block);
};
#endif // __cplusplus

#endif // LAB3_DP_ACCEL_DMA_H
