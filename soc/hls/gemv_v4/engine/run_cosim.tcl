# Co-simulation of the whole-model engine (#81 Part B): whole tokens through the RTL of a design's top
# level (soc_gemv with FLAGS = SOC_V3_FLAG_TOKEN), against soc_eng_forward, bit exact (tb_engine.cpp).
#
#   vitis_hls -f soc/hls/gemv_v4/engine/run_cosim.tcl
#
# Environment: ENG_DESIGN (default A16Q4), ENG_MODEL (the GGUF), ENG_RUN (one of #104's <model>/<prompt>
# directories), ENG_N (tokens, default 2), HLS_OUT (default soc/work/cosim-engine-v4), HLS_CFLAGS (e.g. -DSOC_GEMV_KV8=1),
# HLS_CLOCK_NS (4). The m_axi depth is raised to cover the model image, the KV cache and the logits.
proc env_or {name default} {
    if {[info exists ::env($name)] && $::env($name) ne ""} { return $::env($name) }
    return $default
}
set design [env_or ENG_DESIGN A16Q4]
set model  [env_or ENG_MODEL ""]
set run    [env_or ENG_RUN ""]
set n      [env_or ENG_N 2]
set out    [env_or HLS_OUT [file normalize [file join [file dirname [info script]] ../../.. work cosim-engine-v4]]]
set clock  [env_or HLS_CLOCK_NS 4]
if {$model eq "" || $run eq ""} { puts "set ENG_MODEL and ENG_RUN"; exit 2 }
set engine [file dirname [file normalize [info script]]]
set core   [file normalize [file join $engine .. $design]]
set golden [file normalize [file join $engine ../../../golden]]
file mkdir $out
cd $out
set objs {}
foreach g {gemv_q8_0 gemv_exact engine model_gguf} {
    set o [file join $out $g.o]
    exec gcc -std=c11 -O2 -fPIC -ffp-contract=off -I$golden -c [file join $golden $g.c] -o $o
    lappend objs $o
}
exec gcc -std=c11 -O2 -ffp-contract=off -I$golden [file join $engine gen_tables.c] {*}[lrange $objs 0 2] -lm -o [file join $out gen_tables]
exec [file join $out gen_tables] [file join $out engine_tables.h]
# 1 M beats (16 MB): the testbench's memory holds the image, the KV cache and the logits (about 7 MB with
# A16Q4, 9.5 MB with A16Q8: 512 K beats once cut the Q8 logits off, so every logit read wrong)
set inc "-ffp-contract=off -DSOC_GEMV_COSIM_BEATS=1048576 -I$core -I$engine -I$out -I$golden [env_or HLS_CFLAGS {}]"
open_project -reset engine_cosim
set_top soc_gemv
add_files [file join $core soc_gemv.cpp] -cflags $inc
add_files [file join $engine engine.cpp] -cflags $inc
add_files -tb [file join $engine tb_engine.cpp] -cflags $inc
open_solution -reset solution1 -flow_target vivado
set_part xczu3eg-sbva484-1-e
create_clock -period $clock -name default
config_compile -pipeline_loops 0
csynth_design
cosim_design -rtl verilog -ldflags [join $objs " "] -argv "$model $run $n"
exit
