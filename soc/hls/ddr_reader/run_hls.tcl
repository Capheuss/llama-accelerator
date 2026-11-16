# DDR reader test IP (#16): C simulation, synthesis, co-simulation, IP export.
#
#   vitis_hls -f soc/hls/ddr_reader/run_hls.tcl
#
# Environment (all optional):
#   HLS_PART         FPGA part                        (default xczu3eg-sbva484-1-e, Ultra96)
#   HLS_CLOCK_NS     clock period, ns                 (default 10; 6.667 for 150 MHz, 5.333 for 187.5 MHz)
#   DDR_BURST        max_read_burst_length, beats     (default 256)
#   DDR_OUTSTANDING  num_read_outstanding             (default 16)
#   HLS_OUT          project directory                (default /misc/scratch/$USER/soc-design/hls-ddr-reader)
#   HLS_STEPS        any of csim csynth cosim export  (default all four)
#
# After synthesis the generated register map is checked against ddr_reader_regs.h, the header the
# board test uses (check_regs.c).
unset -nocomplain ::env(DEBUG)
proc env_or {name default} {
    if {[info exists ::env($name)] && $::env($name) ne ""} { return $::env($name) }
    return $default
}
set part        [env_or HLS_PART xczu3eg-sbva484-1-e]
set clock_ns    [env_or HLS_CLOCK_NS 10]
set burst       [env_or DDR_BURST 256]
set outstanding [env_or DDR_OUTSTANDING 16]
if {[info exists ::env(HLS_OUT)] && $::env(HLS_OUT) ne ""} {
    set out $::env(HLS_OUT)
} else {
    set out /misc/scratch/[env_or USER [exec id -un]]/soc-design/hls-ddr-reader
}
set steps [env_or HLS_STEPS "csim csynth cosim export"]

set src [file dirname [file normalize [info script]]]
file mkdir $out
cd $out
set defs "-DDDR_BURST=$burst -DDDR_OUTSTANDING=$outstanding"

open_project -reset ddr_reader
set_top ddr_reader
add_files [file join $src ddr_reader.cpp] -cflags "-I$src $defs"
add_files -tb [file join $src tb_ddr_reader.cpp] -cflags "-I$src $defs"
open_solution -reset solution1 -flow_target vivado
set_part $part
create_clock -period $clock_ns -name default
config_export -format ip_catalog -rtl verilog -vendor ece382m -library soc -version 1.0 \
    -display_name "ddr_reader (DDR read bandwidth test, burst $burst)"
puts "ddr_reader: clock $clock_ns ns, burst $burst beats, $outstanding outstanding reads"

if {[lsearch $steps csim] >= 0} {
    csim_design
}
if {[lsearch $steps csynth] >= 0 || [lsearch $steps cosim] >= 0 || [lsearch $steps export] >= 0} {
    csynth_design
    file copy -force [file join $out ddr_reader solution1 syn report ddr_reader_csynth.rpt] [file join $out csynth.rpt]
    set drv [file join $out ddr_reader solution1 impl misc drivers ddr_reader_v1_0 src]
    if {![file exists [file join $drv xddr_reader_hw.h]]} {
        set drv [file join $out ddr_reader solution1 .autopilot db driver src]
    }
    exec gcc -std=c11 -fsyntax-only -Wall -Werror -I$src -I$drv [file join $src check_regs.c]
    file copy -force [file join $drv xddr_reader_hw.h] [file join $out xddr_reader_hw.h]
    puts "register map: xddr_reader_hw.h matches ddr_reader_regs.h"
}
if {[lsearch $steps cosim] >= 0} {
    cosim_design -rtl verilog
    file copy -force [file join $out ddr_reader solution1 sim report ddr_reader_cosim.rpt] [file join $out cosim.rpt]
}
if {[lsearch $steps export] >= 0} {
    export_design
}
exit
