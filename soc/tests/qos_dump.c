/* #119: read-only dump of the Zynq UltraScale+ registers that set the PL masters' DDR priority, to see what the
 * engine's port (S_AXI_HP1_FPD) gets before changing anything. Reads each register once, 32 bits, through /dev/mem;
 * writes nothing. Offsets from UG1085 / the ZynqMP register reference: check them there before acting on a value.
 *   AFIFM (the HP/HPC ports' AXI FIFO interfaces): RDCTRL 0x00, RDISSUE 0x04, RDQOS 0x08, WRCTRL 0x14, WRISSUE 0x18,
 *   WRQOS 0x1C
 *   DDRC (0xFD070000): SCHED 0x250, PERFHPR1 0x25C, PERFLPR1 0x264, PERFWR1 0x26C, PCCFG 0x400, and per port n
 *   (0x0B0 apart from 0x404): PCFGR, PCFGW, PCTRL, PCFGQOS0, PCFGQOS1, PCFGWQOS0, PCFGWQOS1
 * Only documented registers: an unimplemented address in some ZynqMP register blocks raises an external abort, so
 * DDR_QOS_CTRL (0xFD090000) is left out until its map is checked.
 * Build: $XILINX_GNU/bin/aarch64-linux-gnu-gcc --sysroot=$XILINX_GNU/aarch64-xilinx-linux -std=c11 -O2 qos_dump.c -o qos_dump
 * (XILINX_GNU as in soc/tests/accel/Makefile); run as root on an idle board: sudo ./qos_dump */
#include <fcntl.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <sys/mman.h>
#include <unistd.h>

static int g_fd = -1;

static uint32_t rd(uint64_t addr) {
    const uint64_t page = addr & ~(uint64_t) 0xFFF;
    void *         p    = mmap(NULL, 0x1000, PROT_READ, MAP_SHARED, g_fd, (off_t) page);
    if (p == MAP_FAILED) {
        return 0xDEADDEADu;
    }
    const uint32_t v = *(volatile const uint32_t *) ((volatile const uint8_t *) p + (addr - page));
    munmap(p, 0x1000);
    return v;
}

static void show(const char * block, const char * reg, uint64_t base, uint32_t off) {
    printf("%-14s %-12s 0x%08" PRIx64 " = 0x%08x\n", block, reg, base + off, rd(base + off));
}

int main(void) {
    g_fd = open("/dev/mem", O_RDONLY | O_SYNC);
    if (g_fd < 0) {
        perror("open /dev/mem (run as root)");
        return 1;
    }
    static const struct { const char * name; uint64_t base; } afifm[] = {
        { "AFIFM0 HPC0", 0xFD360000u }, { "AFIFM1 HPC1", 0xFD370000u }, { "AFIFM2 HP0", 0xFD380000u },
        { "AFIFM3 HP1", 0xFD390000u },  { "AFIFM4 HP2", 0xFD3A0000u },  { "AFIFM5 HP3", 0xFD3B0000u },
    };
    static const struct { const char * name; uint32_t off; } afi_regs[] = {
        { "RDCTRL", 0x00 }, { "RDISSUE", 0x04 }, { "RDQOS", 0x08 }, { "WRCTRL", 0x14 }, { "WRISSUE", 0x18 }, { "WRQOS", 0x1C },
    };
    for (size_t i = 0; i < sizeof(afifm) / sizeof(afifm[0]); i++) {
        for (size_t r = 0; r < sizeof(afi_regs) / sizeof(afi_regs[0]); r++) {
            show(afifm[i].name, afi_regs[r].name, afifm[i].base, afi_regs[r].off);
        }
    }
    const uint64_t ddrc = 0xFD070000u;
    show("DDRC", "SCHED", ddrc, 0x250);
    show("DDRC", "PERFHPR1", ddrc, 0x25C);
    show("DDRC", "PERFLPR1", ddrc, 0x264);
    show("DDRC", "PERFWR1", ddrc, 0x26C);
    show("DDRC", "PCCFG", ddrc, 0x400);
    static const struct { const char * name; uint32_t off; } port_regs[] = {
        { "PCFGR", 0x404 },     { "PCFGW", 0x408 },     { "PCTRL", 0x490 },     { "PCFGQOS0", 0x494 },
        { "PCFGQOS1", 0x498 },  { "PCFGWQOS0", 0x49C }, { "PCFGWQOS1", 0x4A0 },
    };
    for (uint32_t n = 0; n < 6; n++) {
        char block[16];
        snprintf(block, sizeof(block), "DDRC port %u", n);
        for (size_t r = 0; r < sizeof(port_regs) / sizeof(port_regs[0]); r++) {
            show(block, port_regs[r].name, ddrc, port_regs[r].off + 0xB0u * n);
        }
    }
    close(g_fd);
    return 0;
}
