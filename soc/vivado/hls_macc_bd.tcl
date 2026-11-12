# Vivado flow for the course tutorial hls_macc system (Ultra96_tutorial.pdf section 3(a) step 7),
# scripted from the GUI steps: Ultra96-V2 board preset, Zynq UltraScale+ PS, the HLS IP on
# M_AXI_HPM0_FPD and M_AXI_HPM1_FPD through one interconnect, its interrupt on pl_ps_irq0,
# then bitstream and hardware export.
#
#   vivado -mode batch -source soc/vivado/hls_macc_bd.tcl
#
# Needs the HLS IP from soc/hls/hls_macc/run_hls.tcl and the Avnet Ultra96-V2 board files, which
# are not installed with Vivado 2022.2 here. Get them once with:
#   git clone --depth 1 --branch 2022.2 --filter=blob:none --sparse \
#       https://github.com/Xilinx/XilinxBoardStore.git /misc/scratch/$USER/soc-design/XilinxBoardStore
#   git -C /misc/scratch/$USER/soc-design/XilinxBoardStore sparse-checkout set boards/Avnet/ultra96v2
#
# Outputs in $SOC_BUILD/out: hls_macc.bit and hls_macc.hwh (same basename, as PYNQ and
# submission.json need), hls_macc.xsa, and timing and utilization reports.

proc env_or {name default} {
    if {[info exists ::env($name)]} { return $::env($name) }
    return $default
}
set scratch /misc/scratch/$::env(USER)/soc-design
set build [env_or SOC_BUILD $scratch/build]
set boards [env_or SOC_BOARD_REPO $scratch/XilinxBoardStore/boards]
set ip_repo $build/hls_macc/solution1/impl/ip
set jobs [env_or SOC_JOBS 8]
set out $build/out
set name hls_macc

if {![file isdirectory $ip_repo]} { error "no HLS IP at $ip_repo; run soc/hls/hls_macc/run_hls.tcl first" }
if {![file isdirectory $boards/Avnet/ultra96v2]} { error "no Ultra96-V2 board files under $boards; see the header of this script" }
file mkdir $out

set_param board.repoPaths [list $boards]
create_project -force hls_macc_project $build/hls_macc_project -part xczu3eg-sbva484-1-e
set_property board_part avnet.com:ultra96v2:part0:1.2 [current_project]
set_property ip_repo_paths [list $ip_repo] [current_project]
update_ip_catalog

create_bd_design Ultra96_Design

create_bd_cell -type ip -vlnv xilinx.com:ip:zynq_ultra_ps_e zynq_ultra_ps_e_0
apply_bd_automation -rule xilinx.com:bd_rule:zynq_ultra_ps_e -config {apply_board_preset "1"} [get_bd_cells zynq_ultra_ps_e_0]
# The tutorial relies on the preset for these; set them so the design does not depend on it.
set_property -dict [list CONFIG.PSU__USE__M_AXI_GP0 {1} CONFIG.PSU__USE__M_AXI_GP1 {1} CONFIG.PSU__USE__IRQ0 {1}] [get_bd_cells zynq_ultra_ps_e_0]

create_bd_cell -type ip -vlnv xilinx.com:hls:hls_macc:1.0 hls_macc_0

apply_bd_automation -rule xilinx.com:bd_rule:axi4 -config { \
    Clk_master {Auto} Clk_slave {Auto} Clk_xbar {Auto} \
    Master {/zynq_ultra_ps_e_0/M_AXI_HPM0_FPD} Slave {/hls_macc_0/s_axi_HLS_MACC_PERIPH_BUS} \
    ddr_seg {Auto} intc_ip {New AXI Interconnect} master_apm {0}} \
    [get_bd_intf_pins hls_macc_0/s_axi_HLS_MACC_PERIPH_BUS]
apply_bd_automation -rule xilinx.com:bd_rule:axi4 -config { \
    Clk_master {Auto} Clk_slave {/zynq_ultra_ps_e_0/pl_clk0 (100 MHz)} Clk_xbar {/zynq_ultra_ps_e_0/pl_clk0 (100 MHz)} \
    Master {/zynq_ultra_ps_e_0/M_AXI_HPM1_FPD} Slave {/hls_macc_0/s_axi_HLS_MACC_PERIPH_BUS} \
    ddr_seg {Auto} intc_ip {/ps8_0_axi_periph} master_apm {0}} \
    [get_bd_intf_pins zynq_ultra_ps_e_0/M_AXI_HPM1_FPD]

connect_bd_net [get_bd_pins hls_macc_0/interrupt] [get_bd_pins zynq_ultra_ps_e_0/pl_ps_irq0]

validate_bd_design
save_bd_design
puts "address map:"
foreach seg [get_bd_addr_segs -of_objects [get_bd_addr_spaces -of_objects [get_bd_cells zynq_ultra_ps_e_0]]] {
    puts "  $seg offset=[get_property OFFSET $seg] range=[get_property RANGE $seg]"
}

set bd [get_files Ultra96_Design.bd]
generate_target all $bd
add_files -norecurse [make_wrapper -files $bd -top]
set_property top Ultra96_Design_wrapper [current_fileset]

launch_runs impl_1 -to_step write_bitstream -jobs $jobs
wait_on_run impl_1
if {[get_property PROGRESS [get_runs impl_1]] ne "100%"} { error "implementation failed: [get_property STATUS [get_runs impl_1]]" }

open_run impl_1
report_timing_summary -file $out/${name}_timing.rpt
report_utilization -file $out/${name}_utilization.rpt
set wns [get_property STATS.WNS [get_runs impl_1]]
puts "impl_1 WNS = $wns ns"

set bit [glob $build/hls_macc_project/hls_macc_project.runs/impl_1/*.bit]
set hwh [glob $build/hls_macc_project/hls_macc_project.gen/sources_1/bd/Ultra96_Design/hw_handoff/*.hwh]
file copy -force $bit $out/$name.bit
file copy -force $hwh $out/$name.hwh
write_hw_platform -fixed -include_bit -force -file $out/$name.xsa
puts "outputs in $out: $name.bit $name.hwh $name.xsa"
