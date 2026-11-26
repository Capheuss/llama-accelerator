# One ROM (rom2case.py's Verilog) synthesized alone as logic, at G_CLOCK_NS, with G_LIB in G_LIBDIR.
#   G_ROM=<rom .v> G_TOP=<module> G_OUT=<dir> G_LIBDIR=<dir> G_LIB=<.lib> G_CLOCK_NS=4 genus -no_gui -batch -files rom.tcl
set out $::env(G_OUT)
file mkdir $out
set_db init_lib_search_path $::env(G_LIBDIR)
set_db library $::env(G_LIB)
read_hdl -sv $::env(G_ROM)
elaborate $::env(G_TOP)
create_clock -name clk -period $::env(G_CLOCK_NS) [get_ports clk]
set_input_delay  0 -clock clk [remove_from_collection [all_inputs] [get_ports clk]]
set_output_delay 0 -clock clk [all_outputs]
syn_generic
syn_map
syn_opt
report_area                > $out/area.rpt
report_timing -max_paths 1 > $out/timing.rpt
report_power               > $out/power.rpt
puts "asic: done"
exit
