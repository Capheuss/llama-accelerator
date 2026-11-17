/* Host backend of ddr_test (#16): the ddr_reader kernel in C simulation over an emulated DDR, behind
 * the same device layer as the board (../accel/accel_dev.h). Buffers are placed in a 2 GiB-window
 * address space from 0x40000000 with a gap between them, as CMA would.
 *
 * DDR_STUB_SKEW=<bytes> makes the emulated port read that many bytes past the address it was
 * given, as a wrong bus address would: every checksum must then fail (make check runs it). */
#include <cstdlib>
#include <cstring>

#include "accel_dev.h"
#include "ddr_reader.h"
#include "ddr_reader_regs.h"

static const uint32_t BUS_BASE  = 0x40000000u;
static const size_t   ARENA     = 160u << 20;
static const size_t   GAP       = 1u << 20;
static ddr_beat_t *   arena;
static size_t         used;
static uint32_t       regs[0x100 / 4];
static uint32_t       skew;

extern "C" int accel_dev_open(char * err, size_t errlen) {
    arena = static_cast<ddr_beat_t *>(calloc((ARENA + GAP) / sizeof(ddr_beat_t), sizeof(ddr_beat_t)));
    if (!arena) {
        strncpy(err, "no memory for the emulated DDR", errlen);
        return -1;
    }
    const char * s = getenv("DDR_STUB_SKEW");
    skew           = s ? static_cast<uint32_t>(strtoul(s, nullptr, 0)) : 0;
    regs[DDR_AP_CTRL / 4] = DDR_AP_IDLE;
    return 0;
}

extern "C" int accel_dev_alloc(size_t size, accel_buf * b) {
    size = (size + 4095) & ~static_cast<size_t>(4095);
    if (used + size > ARENA) {
        return -1;
    }
    b->cpu  = reinterpret_cast<uint8_t *>(arena) + used;
    b->bus  = BUS_BASE + static_cast<uint32_t>(used);
    b->size = size;
    used += size + GAP;
    return 0;
}

extern "C" uint32_t accel_rd(uint32_t off) {
    return regs[off / 4];
}

static void put64(uint32_t off, uint64_t v) {
    regs[off / 4]     = static_cast<uint32_t>(v);
    regs[off / 4 + 1] = static_cast<uint32_t>(v >> 32);
}

extern "C" void accel_wr(uint32_t off, uint32_t v) {
    if (off != DDR_AP_CTRL || !(v & DDR_AP_START)) {
        regs[off / 4] = v;
        return;
    }
    /* Both emulated ports see the arena at BUS_BASE. The arena has a GAP of zeros after the last buffer, so a skewed read stays inside it. */
    uint64_t s0, x0, s1, x1, cyc;
    uint32_t id, cfg;
    const uint32_t a0 = regs[DDR_ADDR0 / 4] - BUS_BASE + skew, a1 = regs[DDR_ADDR1 / 4] - BUS_BASE + skew;
    ddr_reader(arena, arena, regs[DDR_BEATS0 / 4] ? a0 : 0, regs[DDR_BEATS0 / 4], regs[DDR_BEATS1 / 4] ? a1 : 0,
               regs[DDR_BEATS1 / 4], &s0, &x0, &s1, &x1, &cyc, &id, &cfg);
    put64(DDR_SUM0, s0);
    put64(DDR_XOR0, x0);
    put64(DDR_SUM1, s1);
    put64(DDR_XOR1, x1);
    put64(DDR_CYCLES, cyc);
    regs[DDR_ID / 4]      = id;
    regs[DDR_CFG / 4]     = cfg;
    regs[DDR_AP_CTRL / 4] = DDR_AP_IDLE | 0x2u;
}

extern "C" void accel_mb(void) {}

extern "C" const char * accel_dev_name(void) {
    return "host stub (ddr_reader in C simulation)";
}
