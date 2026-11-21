# Genus: one v3 design's HLS Verilog, logic only, at G_CLOCK_NS, with the standard-cell library G_LIB in
# G_LIBDIR (run_asic.sh passes NanGate45). The memory modules (G_MEMS) are left out, so Genus keeps them as
# black boxes; their area and power come from mem_cacti.py (and the ROMs also from rom.tcl).
#   G_VERILOG=<impl/verilog> G_MEMS=<file> G_OUT=<dir> G_LIBDIR=<dir> G_LIB=<.lib> G_CLOCK_NS=4 genus -no_gui -batch -files syn.tcl
set vdir $::env(G_VERILOG)
set out  $::env(G_OUT)
set clk  [expr {[info exists ::env(G_CLOCK_NS)] ? $::env(G_CLOCK_NS) : 4.0}]
file mkdir $out
set_db init_lib_search_path $::env(G_LIBDIR)
set_db library $::env(G_LIB)
set_db information_level 2

# The memory modules are exactly those in the HLS memory tables (G_MEMS: a file of their names, from
# mem_cacti.py --modules), the same ones mem_cacti.py models, so each memory is counted once. File names do
# not tell: HLS shortens long names with a hash suffix (soc_engine_job_..._unsignedcud.v), hiding _RAM_, and
# the FIFOs and the AXI adapter hold small ram_style buffers but are logic.
set fh [open $::env(G_MEMS)]; set memlist [split [string trim [read $fh]] "\n"]; close $fh
set files {}
set mems {}
foreach f [lsort [glob -directory $vdir *.v]] {
    if {[lsearch -exact $memlist [file rootname [file tail $f]]] >= 0} { lappend mems [file rootname [file tail $f]] } else { lappend files $f }
}
puts "asic: [llength $files] logic files, [llength $mems] memory modules left as black boxes"
read_hdl -sv $files
elaborate soc_gemv
check_design -unresolved > $out/check_unresolved.rpt

create_clock -name clk -period $clk [get_ports ap_clk]
set_input_delay  0 -clock clk [remove_from_collection [all_inputs] [get_ports ap_clk]]
set_output_delay 0 -clock clk [all_outputs]

syn_generic
syn_map
syn_opt

report_area                 > $out/area.rpt
report_area -depth 20       > $out/area_hier.rpt
report_gates                > $out/gates.rpt
report_timing -max_paths 5  > $out/timing.rpt
report_power                > $out/power.rpt
report_power -depth 3       > $out/power_hier.rpt
report_qor                  > $out/qor.rpt
write_hdl                   > $out/netlist.v
write_db -to_file $out/soc_gemv.db
puts "asic: done"
exit
