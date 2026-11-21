# xsim batch script (#33): the switching activity of every signal of the design under test, as a SAIF file, while
# the HLS co-simulation's test bench runs its transactions (engine/run_cosim.tcl: whole tokens). Run in the
# co-simulation's sim/verilog directory, on its elaborated snapshot:
#   xsim --noieeewarnings soc_gemv -tclbatch soc/asic/saif.tcl        (writes power.saif there)
open_saif power.saif
log_saif [get_objects -r /apatb_soc_gemv_top/AESL_inst_soc_gemv/*]
run all
close_saif
quit
