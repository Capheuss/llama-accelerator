/* Register map of the DDR reader test IP (#16), for software. run_hls.tcl checks it against the map
 * Vitis HLS generates (check_regs.c). 64-bit results are two words, low first; read them once
 * AP_CTRL shows done. */
#ifndef DDR_READER_REGS_H
#define DDR_READER_REGS_H

#define DDR_AP_CTRL    0x00 /* bit 0 AP_START, 1 AP_DONE, 2 AP_IDLE */
#define DDR_ADDR0      0x10
#define DDR_BEATS0     0x18
#define DDR_ADDR1      0x20
#define DDR_BEATS1     0x28
#define DDR_SUM0       0x30
#define DDR_XOR0       0x48
#define DDR_SUM1       0x60
#define DDR_XOR1       0x78
#define DDR_CYCLES     0x90
#define DDR_ID         0xA8
#define DDR_CFG        0xB8

#define DDR_AP_START 0x1u
#define DDR_AP_IDLE  0x4u

#endif /* DDR_READER_REGS_H */
