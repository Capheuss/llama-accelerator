/* DDR reader test IP (#16): reads address ranges through two AXI masters and returns a checksum
 * and a cycle count per job. Measures what the PL can read from DDR, and proves the HP port setup
 * and the buffers' bus addresses, apart from any accelerator logic.
 *
 * One job: port 0 reads beats0 beats of 16 bytes from byte address addr0 (m_axi gmem0, on
 * S_AXI_HP0_FPD), and at the same time port 1 reads beats1 beats from addr1 (gmem1, on
 * S_AXI_HP1_FPD with build.tcl's SOC_HP1=1). Either count may be 0, which leaves that port idle, so
 * one bitstream measures one port and two. Addresses must be 16-byte aligned; any beat count works,
 * whatever the burst length (the m_axi adapter splits bursts at 4 KB boundaries itself).
 *
 * Results, valid once AP_CTRL shows done:
 *   sum0, xor0   64-bit wrapping sum and XOR of every 64-bit word port 0 read; sum1, xor1 for port 1
 *   cycles       PL clock cycles from the start of the job until both ports have their last beat
 *   id           DDR_READER_ID, to check that this bitstream is loaded
 *   cfg          the build's burst length in beats (bits 15:0) and outstanding reads (31:16)
 */
#ifndef DDR_READER_H
#define DDR_READER_H

#include <stdint.h>

#include <ap_int.h>

#ifndef DDR_BURST
#define DDR_BURST 256 /* max_read_burst_length, beats (AXI4 allows up to 256) */
#endif
#ifndef DDR_OUTSTANDING
#define DDR_OUTSTANDING 16 /* num_read_outstanding */
#endif
#ifndef DDR_COSIM_BEATS
#define DDR_COSIM_BEATS 65536 /* m_axi depth for co-simulation: the testbench's 1 MiB memory */
#endif

#define DDR_READER_ID  0xDD160001u
#define DDR_READER_CFG ((uint32_t) DDR_BURST | ((uint32_t) DDR_OUTSTANDING << 16))
#define DDR_BEAT_BYTES 16

typedef ap_uint<128> ddr_beat_t;

void ddr_reader(const ddr_beat_t * p0, const ddr_beat_t * p1, uint32_t addr0, uint32_t beats0, uint32_t addr1,
                uint32_t beats1, uint64_t * sum0, uint64_t * xor0, uint64_t * sum1, uint64_t * xor1,
                uint64_t * cycles, uint32_t * id, uint32_t * cfg);

#endif /* DDR_READER_H */
