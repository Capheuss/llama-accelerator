/* DDR reader test IP (#16); the interface is in ddr_reader.h.
 *
 * A dataflow region of three processes that start together: one reader per port, and a counter
 * that adds one per clock cycle until both readers have sent their result. The counter is the
 * cycle count: a pipelined loop at II = 1 runs one iteration per cycle, and its non-blocking reads
 * never stall it. In C simulation the processes run one after another, so the count is only
 * meaningful in co-simulation and on the board.
 */
#include "ddr_reader.h"

#include <hls_stream.h>

struct port_result {
    uint64_t sum;
    uint64_t x;
};

static void read_port(const ddr_beat_t * p, uint32_t addr, uint32_t beats, hls::stream<port_result> & done) {
    const uint32_t base = addr / DDR_BEAT_BYTES;
    uint64_t       sum  = 0;
    uint64_t       x    = 0;
read_loop:
    for (uint32_t i = 0; i < beats; i++) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = 1 max = 65536 avg = 4096
        const ddr_beat_t b  = p[base + i];
        const uint64_t   lo = b.range(63, 0);
        const uint64_t   hi = b.range(127, 64);
        sum += lo + hi;
        x ^= lo ^ hi;
    }
    port_result r;
    r.sum = sum;
    r.x   = x;
    done.write(r);
}

static void count(hls::stream<port_result> & done0, hls::stream<port_result> & done1, uint64_t * sum0,
                  uint64_t * xor0, uint64_t * sum1, uint64_t * xor1, uint64_t * cycles) {
    port_result r0  = { 0, 0 };
    port_result r1  = { 0, 0 };
    bool        got0 = false;
    bool        got1 = false;
    uint64_t    n    = 0;
count_loop:
    while (!(got0 && got1)) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = 1 max = 65536 avg = 4096
        port_result t;
        if (!got0 && done0.read_nb(t)) {
            r0   = t;
            got0 = true;
        }
        if (!got1 && done1.read_nb(t)) {
            r1   = t;
            got1 = true;
        }
        n++;
    }
    *sum0   = r0.sum;
    *xor0   = r0.x;
    *sum1   = r1.sum;
    *xor1   = r1.x;
    *cycles = n;
}

static void run(const ddr_beat_t * p0, const ddr_beat_t * p1, uint32_t addr0, uint32_t beats0, uint32_t addr1,
                uint32_t beats1, uint64_t * sum0, uint64_t * xor0, uint64_t * sum1, uint64_t * xor1,
                uint64_t * cycles) {
#pragma HLS DATAFLOW
    hls::stream<port_result> done0("done0");
    hls::stream<port_result> done1("done1");
#pragma HLS STREAM variable = done0 depth = 2
#pragma HLS STREAM variable = done1 depth = 2
    read_port(p0, addr0, beats0, done0);
    read_port(p1, addr1, beats1, done1);
    count(done0, done1, sum0, xor0, sum1, xor1, cycles);
}

void ddr_reader(const ddr_beat_t * p0, const ddr_beat_t * p1, uint32_t addr0, uint32_t beats0, uint32_t addr1,
                uint32_t beats1, uint64_t * sum0, uint64_t * xor0, uint64_t * sum1, uint64_t * xor1,
                uint64_t * cycles, uint32_t * id, uint32_t * cfg) {
#pragma HLS INTERFACE mode = m_axi port = p0 offset = off bundle = gmem0 depth = DDR_COSIM_BEATS max_read_burst_length = DDR_BURST num_read_outstanding = DDR_OUTSTANDING max_write_burst_length = 2 num_write_outstanding = 1
#pragma HLS INTERFACE mode = m_axi port = p1 offset = off bundle = gmem1 depth = DDR_COSIM_BEATS max_read_burst_length = DDR_BURST num_read_outstanding = DDR_OUTSTANDING max_write_burst_length = 2 num_write_outstanding = 1
#pragma HLS INTERFACE mode = s_axilite port = addr0
#pragma HLS INTERFACE mode = s_axilite port = beats0
#pragma HLS INTERFACE mode = s_axilite port = addr1
#pragma HLS INTERFACE mode = s_axilite port = beats1
#pragma HLS INTERFACE mode = s_axilite port = sum0
#pragma HLS INTERFACE mode = s_axilite port = xor0
#pragma HLS INTERFACE mode = s_axilite port = sum1
#pragma HLS INTERFACE mode = s_axilite port = xor1
#pragma HLS INTERFACE mode = s_axilite port = cycles
#pragma HLS INTERFACE mode = s_axilite port = id
#pragma HLS INTERFACE mode = s_axilite port = cfg
#pragma HLS INTERFACE mode = s_axilite port = return
    *id  = DDR_READER_ID;
    *cfg = DDR_READER_CFG;
    run(p0, p1, addr0, beats0, addr1, beats1, sum0, xor0, sum1, xor1, cycles);
}
