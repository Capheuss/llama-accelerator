/* Testbench of the DDR reader (#16). Both ports see one 1 MiB memory filled with a pattern unique to
 * each 64-bit word, and every job's checksums are compared with a software sum of the same range.
 *
 * The cycle count is checked when it comes from the RTL (co-simulation): at least one cycle per beat
 * of the longer port. In C simulation the counter runs after the readers and always counts 1, a count
 * the RTL never gives (its fixed cost alone is about 11 cycles), so a count of 1 means C simulation.
 */
#include <cstdio>

#include "ddr_reader.h"

static const uint32_t MEM_BEATS = DDR_COSIM_BEATS;
static ddr_beat_t     mem[MEM_BEATS];

/* The word at byte address a: a bijection of a, so a read from the wrong address gives a different word. */
static uint64_t word_at(uint64_t a) {
    return (a ^ 0x5A5A5A5A00000000ull) * 0x9E3779B97F4A7C15ull;
}

static void expect(uint32_t addr, uint32_t beats, uint64_t * sum, uint64_t * x) {
    *sum = 0;
    *x   = 0;
    for (uint64_t a = addr; a < (uint64_t) addr + (uint64_t) beats * DDR_BEAT_BYTES; a += 8) {
        *sum += word_at(a);
        *x ^= word_at(a);
    }
}

static int g_jobs, g_fail;

static int g_rtl_jobs;

static void job(uint32_t addr0, uint32_t beats0, uint32_t addr1, uint32_t beats1) {
    uint64_t s0 = 1, x0 = 1, s1 = 1, x1 = 1, cyc = 0;
    uint32_t id = 0, cfg = 0;
    ddr_reader(mem, mem, addr0, beats0, addr1, beats1, &s0, &x0, &s1, &x1, &cyc, &id, &cfg);
    uint64_t es0, ex0, es1, ex1;
    expect(addr0, beats0, &es0, &ex0);
    expect(addr1, beats1, &es1, &ex1);
    const uint32_t most = beats0 > beats1 ? beats0 : beats1;
    bool           ok   = s0 == es0 && x0 == ex0 && s1 == es1 && x1 == ex1 && id == DDR_READER_ID &&
                cfg == DDR_READER_CFG && cyc >= 1;
    const bool rtl = cyc > 1;
    g_rtl_jobs += rtl;
    if (rtl && cyc < most) {
        ok = false; /* a port cannot deliver more than one beat per cycle */
    }
    g_jobs++;
    if (!ok) {
        g_fail++;
    }
    printf("%s port0 0x%06x+%-6u port1 0x%06x+%-6u cycles %-7llu", ok ? "PASS" : "FAIL", addr0, beats0, addr1, beats1,
           (unsigned long long) cyc);
    if (rtl && most) {
        printf(" %.3f per beat", (double) cyc / most);
    }
    printf("\n");
}

int main() {
    for (uint32_t i = 0; i < MEM_BEATS; i++) {
        const uint64_t a = (uint64_t) i * DDR_BEAT_BYTES;
        mem[i].range(63, 0)   = word_at(a);
        mem[i].range(127, 64) = word_at(a + 8);
    }
    const uint32_t B = DDR_BURST, END = MEM_BEATS * DDR_BEAT_BYTES;
    printf("ddr_reader testbench: burst %u beats, %u outstanding\n", B, DDR_OUTSTANDING);
    job(0, 0, 0, 0);                                 /* both ports idle */
    job(0, 1, 0, 0);                                 /* one beat */
    job(0, 0, 16, 1);                                /* port 1 alone */
    job(0, B, 0, 0);                                 /* one full burst */
    job(16, B + 1, 0, 0);                            /* not a multiple of the burst */
    job(4096 - 48, 7, 0, 0);                         /* across a 4 KB boundary */
    job(4096 - 16, 3 * B - 5, 0, 0);                 /* several boundaries, odd length */
    job(END - 4096, 256, 0, 0);                      /* the end of memory */
    job(0, MEM_BEATS / 2, END / 2, MEM_BEATS / 2);   /* both ports, halves */
    job(END / 2, 4093, 0, 4099);                     /* both ports, unequal lengths */
    job(0, MEM_BEATS, 0, MEM_BEATS);                 /* both ports, the whole memory */
    printf("%d jobs, %d failed; cycle count checked on %d (RTL counts)\nRESULT: %s\n", g_jobs, g_fail, g_rtl_jobs,
           g_fail ? "FAIL" : "PASS");
    return g_fail ? 1 : 0;
}
