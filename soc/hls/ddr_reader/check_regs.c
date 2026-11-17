/* Compile-time check: the register map Vitis HLS generated (xddr_reader_hw.h) equals ddr_reader_regs.h.
 * run_hls.tcl compiles this after synthesis, with the generated driver directory on the include path. */
#include "ddr_reader_regs.h"
#include "xddr_reader_hw.h"

_Static_assert(XDDR_READER_CONTROL_ADDR_ADDR0_DATA == DDR_ADDR0, "ADDR0");
_Static_assert(XDDR_READER_CONTROL_ADDR_BEATS0_DATA == DDR_BEATS0, "BEATS0");
_Static_assert(XDDR_READER_CONTROL_ADDR_ADDR1_DATA == DDR_ADDR1, "ADDR1");
_Static_assert(XDDR_READER_CONTROL_ADDR_BEATS1_DATA == DDR_BEATS1, "BEATS1");
_Static_assert(XDDR_READER_CONTROL_ADDR_SUM0_DATA == DDR_SUM0, "SUM0");
_Static_assert(XDDR_READER_CONTROL_ADDR_XOR0_DATA == DDR_XOR0, "XOR0");
_Static_assert(XDDR_READER_CONTROL_ADDR_SUM1_DATA == DDR_SUM1, "SUM1");
_Static_assert(XDDR_READER_CONTROL_ADDR_XOR1_DATA == DDR_XOR1, "XOR1");
_Static_assert(XDDR_READER_CONTROL_ADDR_CYCLES_DATA == DDR_CYCLES, "CYCLES");
_Static_assert(XDDR_READER_CONTROL_ADDR_ID_DATA == DDR_ID, "ID");
_Static_assert(XDDR_READER_CONTROL_ADDR_CFG_DATA == DDR_CFG, "CFG");
_Static_assert(XDDR_READER_CONTROL_BITS_SUM0_DATA == 64 && XDDR_READER_CONTROL_BITS_CYCLES_DATA == 64, "64-bit results");
