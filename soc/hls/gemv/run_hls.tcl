# GEMV accelerator v1 (issue #12): C simulation, synthesis, co-simulation, IP export.
#
#   vitis_hls -f soc/hls/gemv/run_hls.tcl
#
# Environment (all optional):
#   HLS_PART      FPGA part                      (default xczu3eg-sbva484-1-e, Ultra96)
#   HLS_CLOCK_NS  clock period, ns               (default 10)
#   HLS_OUT       project directory              (default /misc/scratch/$USER/soc-design/hls-gemv)
#   HLS_STEPS     any of csim csynth cosim export (default all four)
#   HLS_VECTORS   directory of test-vector files for C simulation (soc/golden/dump_vectors.py)
#   HLS_DEFS      #75 experiment switches for kernel and testbench, e.g. "-DSOC_GEMV_RES_MODE=1" (soc_gemv.h)
#
# Co-simulation runs five times: the quick set (all checks, scaled-down rows), and one 64-row job each
# at 64, 896 and 4,864 columns with one vector and at 896 columns with 8 vectors, for cycles per row.
# Each report is copied next to the project.
unset -nocomplain ::env(DEBUG)
proc env_or {name default} {
    if {[info exists ::env($name)] && $::env($name) ne ""} { return $::env($name) }
    return $default
}
set part     [env_or HLS_PART xczu3eg-sbva484-1-e]
set clock_ns [env_or HLS_CLOCK_NS 10]
# USER may be unset (env -i, some batch launchers): only look it up when HLS_OUT is not given.
if {[info exists ::env(HLS_OUT)] && $::env(HLS_OUT) ne ""} {
    set out $::env(HLS_OUT)
} else {
    set out /misc/scratch/[env_or USER [exec id -un]]/soc-design/hls-gemv
}
set steps    [env_or HLS_STEPS "csim csynth cosim export"]
set vectors  [env_or HLS_VECTORS ""]
set defs     [env_or HLS_DEFS ""]
puts "run_hls: clock $clock_ns ns, defines '$defs'"

set src    [file dirname [file normalize [info script]]]
set golden [file normalize [file join $src ../../golden]]
file mkdir $out
cd $out

open_project -reset soc_gemv
set_top soc_gemv
# -ffp-contract=off on the kernel too: C simulation must not fuse (part + d16) * s into old + t,
# and this flow then builds the same thing as the Makefile.
add_files [file join $src soc_gemv.cpp] -cflags "-ffp-contract=off -I$src -I$golden $defs"
add_files -tb [file join $src tb_soc_gemv.cpp] -cflags "-ffp-contract=off -I$src -I$golden $defs"
# The golden model is built with gcc and linked in: its CPU-order variants call fmaf, which the
# Vitis HLS clang cannot compile. The HLS order (soc_gemv_hw) needs no FMA either way.
set golden_obj [file join $out gemv_q8_0.o]
exec gcc -std=c11 -O2 -fPIC -ffp-contract=off -I$golden -c [file join $golden gemv_q8_0.c] -o $golden_obj
open_solution -reset solution1 -flow_target vivado
set_part $part
create_clock -period $clock_ns -name default
# Keep the FP operation order exactly as written: no reassociation, no fused multiply-add.
config_compile -unsafe_math_optimizations=false -pipeline_loops 0
config_export -format ip_catalog -rtl verilog -vendor ece382m -library soc -version 1.0 -display_name "soc_gemv (GEMV Q8_0 v1)"

if {[lsearch $steps csim] >= 0} {
    set argv {}
    if {$vectors ne ""} { set argv [lsort [glob -nocomplain [file join $vectors *.bin]]] }
    csim_design -ldflags $golden_obj -argv [join $argv " "]
}
if {[lsearch $steps csynth] >= 0 || [lsearch $steps cosim] >= 0 || [lsearch $steps export] >= 0} {
    csynth_design
    file copy -force [file join $out soc_gemv solution1 syn report soc_gemv_csynth.rpt] [file join $out csynth.rpt]
    # The generated register map must equal soc_accel_regs.h (INTERFACE.md section 2).
    set drv [file join $out soc_gemv solution1 impl misc drivers soc_gemv_v1_0 src]
    if {![file exists [file join $drv xsoc_gemv_hw.h]]} {
        set drv [file join $out soc_gemv solution1 .autopilot db driver src]
    }
    exec gcc -std=c11 -fsyntax-only -Wall -Werror -I$golden -I$drv [file join $src check_regs.c]
    file copy -force [file join $drv xsoc_gemv_hw.h] [file join $out xsoc_gemv_hw.h]
    puts "register map: xsoc_gemv_hw.h matches soc_accel_regs.h"
}
if {[lsearch $steps cosim] >= 0} {
    foreach mode {quick perf64 perf896 perf4864 perf896v8} {
        cosim_design -rtl verilog -ldflags $golden_obj -argv $mode
        file copy -force [file join $out soc_gemv solution1 sim report soc_gemv_cosim.rpt] [file join $out cosim_$mode.rpt]
    }
}
if {[lsearch $steps export] >= 0} {
    export_design
}
exit
