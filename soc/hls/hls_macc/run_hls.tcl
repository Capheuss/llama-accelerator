# Vitis HLS flow for the course tutorial hls_macc (Ultra96_tutorial.pdf section 3(a) steps 2-3):
# C simulation, synthesis, co-simulation and IP export, with the tutorial's settings.
#
#   vitis_hls -f soc/hls/hls_macc/run_hls.tcl
#
# The project goes in $SOC_BUILD (default /misc/scratch/$USER/soc-design/build), never in the
# repository. The exported IP is $SOC_BUILD/hls_macc/solution1/impl/ip.

set here [file dirname [file normalize [info script]]]
if {[info exists ::env(SOC_BUILD)]} {
    set build $::env(SOC_BUILD)
} else {
    set build /misc/scratch/$::env(USER)/soc-design/build
}
file mkdir $build
cd $build

open_project -reset hls_macc
set_top hls_macc
add_files $here/hls_macc.c
add_files -tb $here/hls_macc_test.c
open_solution -reset solution1 -flow_target vivado
set_part xczu3eg-sbva484-1-e
create_clock -period 4 -name default

csim_design
csynth_design
cosim_design
export_design -format ip_catalog
exit
