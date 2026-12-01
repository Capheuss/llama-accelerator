# GEMV accelerator v4, A16Q4 design (#125; v3, #81, with the v4 engine): C simulation, synthesis, co-simulation, IP export.
#
#   vitis_hls -f soc/hls/gemv_v4/A16Q4/run_hls.tcl
#
# Environment (all optional):
#   HLS_PART      FPGA part                      (default xczu3eg-sbva484-1-e, Ultra96)
#   HLS_CLOCK_NS  clock period, ns               (default 4: 250 MHz, as v2)
#   HLS_OUT       project directory              (default soc/work/hls-gemv-v4-A16Q4)
#   HLS_STEPS     any of csim csynth cosim export (default all four)
#   HLS_CFLAGS    extra compiler flags for the design and testbench, e.g. -DSOC_GEMV_RD_OUTSTANDING=4 (soc_gemv.h)
#   HLS_EXPORT_FLOW  syn or impl: export also runs Vivado out-of-context synthesis (or implementation) on
#                 the IP, for real LUT, DSP and timing numbers (report in the project's impl/ directory)
#   HLS_VECTORS   directory searched for Q4_0 x A16 vector files for C simulation (soc/golden/vectors-a16/)
#
# Co-simulation runs five times: the quick set (all checks), the debug set (subnormal and smallest-normal
# weight scales, which an NVEC = 1 build once got wrong only in RTL), the rounding sweep (every leading-bit
# position, ties, zero and NaN rows between ordinary ones), and one 64-row job each at 288 and 768
# columns, for cycles per row.
# Each report is copied next to the project.
unset -nocomplain ::env(DEBUG)
proc env_or {name default} {
    if {[info exists ::env($name)] && $::env($name) ne ""} { return $::env($name) }
    return $default
}
set part     [env_or HLS_PART xczu3eg-sbva484-1-e]
set clock_ns [env_or HLS_CLOCK_NS 4]
# USER may be unset (env -i, some batch launchers): only look it up when HLS_OUT is not given.
if {[info exists ::env(HLS_OUT)] && $::env(HLS_OUT) ne ""} {
    set out $::env(HLS_OUT)
} else {
    set out [file normalize [file join [file dirname [info script]] ../../.. work hls-gemv-v4-A16Q4]]
}
set steps    [env_or HLS_STEPS "csim csynth cosim export"]
set vectors  [env_or HLS_VECTORS ""]
set flow     [env_or HLS_EXPORT_FLOW ""]

set src    [file dirname [file normalize [info script]]]
set golden [file normalize [file join $src ../../../golden]]
set engine [file normalize [file join $src ../engine]]
file mkdir $out
cd $out

open_project -reset soc_gemv
set_top soc_gemv
# The golden model is built with gcc and linked in (its __int128 and fmaf are not for the HLS clang).
set golden_objs {}
foreach g {gemv_q8_0 gemv_exact engine} {
    set o [file join $out $g.o]
    exec gcc -std=c11 -O2 -fPIC -ffp-contract=off -I$golden -c [file join $golden $g.c] -o $o
    lappend golden_objs $o
}
set golden_obj [join $golden_objs " "]
# The engine's ROM tables, from the golden model (engine/gen_tables.c), into the project directory.
exec gcc -std=c11 -O2 -ffp-contract=off -I$golden [file join $engine gen_tables.c] {*}$golden_objs -lm -o [file join $out gen_tables]
exec [file join $out gen_tables] [file join $out engine_tables.h]
set inc "-ffp-contract=off -I$src -I$engine -I$out -I$golden [env_or HLS_CFLAGS {}]"
add_files [file join $src soc_gemv.cpp] -cflags $inc
add_files [file join $engine engine.cpp] -cflags $inc
add_files -tb [file join $src tb_soc_gemv.cpp] -cflags $inc
open_solution -reset solution1 -flow_target vivado
set_part $part
create_clock -period $clock_ns -name default
config_compile -pipeline_loops 0
config_export -format ip_catalog -rtl verilog -vendor ece382m -library soc -version 4.0 -display_name "soc_gemv (GEMV v4 A16Q4)"

if {[lsearch $steps csim] >= 0} {
    set argv {}
    if {$vectors ne ""} { set argv [lsort [split [exec find $vectors -name *.bin] "\n"]] }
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
    foreach mode {quick debug sweep perf288 perf768} {
        cosim_design -rtl verilog -ldflags $golden_obj -argv $mode
        file copy -force [file join $out soc_gemv solution1 sim report soc_gemv_cosim.rpt] [file join $out cosim_$mode.rpt]
    }
}
if {[lsearch $steps export] >= 0} {
    if {$flow ne ""} {
        export_design -flow $flow
    } else {
        export_design
    }
}
exit
