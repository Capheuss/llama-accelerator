# Scripted Vivado flow (#7): block design, synthesis, implementation, bitstream, hwh and xsa export,
# timing and utilization reports. One HLS IP, wired by the interfaces it has:
#   s_axilite slave -> M_AXI_HPM0_FPD, at SOC_REG_BASE (fixed, not left to automation)
#   m_axi masters   -> S_AXI_HP0_FPD (128 bit), and S_AXI_HP1_FPD for a second master if SOC_HP1=1;
#                      each sees DDR low at 0x0, 2 GB
#   interrupt       -> pl_ps_irq0
# PL clock 0 from the PS feeds the IP and the interconnects.
#
#   soc/vivado/build.sh                       (background run with a log; see that file)
#   vivado -mode batch -source soc/vivado/build.tcl
#
# Parameters, from the environment:
#   SOC_IP_REPO     HLS IP directory (.../solution1/impl/ip). Swapping the IP means changing this.
#   SOC_NAME        output basename (default llama_accel)
#   SOC_BUILD       work directory (default /misc/scratch/$USER/soc-design/build). Must be under
#                   /misc/scratch/$USER: tool projects never go in the repository or shared scratch.
#   SOC_OVERLAY     where .bit and .hwh are copied (default soc/overlay/ in this repository)
#   SOC_LOGS        where reports go (default logs/ in this repository)
#   SOC_REG_BASE    register window base (default 0xA0000000), SOC_REG_RANGE (default 64K)
#   SOC_PL_MHZ      PL clock 0 in MHz (default 100)
#   SOC_HP1         1 to also enable S_AXI_HP1_FPD (default 0)
#   SOC_JOBS        parallel jobs (default 8)
#   SOC_BOARD_REPO  Ultra96-V2 board files (default /misc/scratch/$USER/soc-design/XilinxBoardStore/boards)
# The board files are not installed with Vivado 2022.2 here. Get them once with:
#   git clone --depth 1 --branch 2022.2 --filter=blob:none --sparse \
#       https://github.com/Xilinx/XilinxBoardStore.git /misc/scratch/$USER/soc-design/XilinxBoardStore
#   git -C /misc/scratch/$USER/soc-design/XilinxBoardStore sparse-checkout set boards/Avnet/ultra96v2
#
# Fails (non-zero exit) on any implementation error or if setup or hold timing is not met.

proc env_or {name default} {
    if {[info exists ::env($name)] && $::env($name) ne ""} { return $::env($name) }
    return $default
}
proc under {dir root} {
    set d [file normalize $dir]
    set r [file normalize $root]
    return [expr {$d eq $r || [string first "$r/" "$d/"] == 0}]
}

set repo     [file normalize [file join [file dirname [info script]] ../..]]
if {![info exists ::env(USER)] || $::env(USER) eq ""} { set ::env(USER) [exec id -un] }
set scratch  /misc/scratch/$::env(USER)
set name     [env_or SOC_NAME llama_accel]
set build    [file normalize [env_or SOC_BUILD $scratch/soc-design/build]]
set overlay  [file normalize [env_or SOC_OVERLAY $repo/soc/overlay]]
set logs     [file normalize [env_or SOC_LOGS $repo/logs]]
set ip_repo  [env_or SOC_IP_REPO ""]
set reg_base [env_or SOC_REG_BASE 0xA0000000]
set reg_rng  [env_or SOC_REG_RANGE 64K]
set pl_mhz   [env_or SOC_PL_MHZ 100]
set hp1      [env_or SOC_HP1 0]
set jobs     [env_or SOC_JOBS 8]
set boards   [env_or SOC_BOARD_REPO $scratch/soc-design/XilinxBoardStore/boards]
set proj     $build/vivado_$name

if {![under $build $scratch]} {
    error "SOC_BUILD=$build is not under $scratch; tool projects go in your own scratch directory"
}
if {[under $build $repo]} { error "SOC_BUILD=$build is inside the repository" }
if {$ip_repo eq "" || ![file isfile $ip_repo/component.xml]} {
    error "SOC_IP_REPO must point at an exported HLS IP directory (with component.xml), got '$ip_repo'"
}
if {![file isdirectory $boards/Avnet/ultra96v2]} {
    error "no Ultra96-V2 board files under $boards; see the header of this script"
}
set ip_repo [file normalize $ip_repo]
file mkdir $build $overlay $logs

# The IP's VLNV from its component.xml.
set fh [open $ip_repo/component.xml]
set xml [read $fh]
close $fh
foreach f {vendor library name version} {
    if {![regexp "<spirit:$f>(\[^<\]+)</spirit:$f>" $xml -> v($f)]} { error "no spirit:$f in $ip_repo/component.xml" }
}
set vlnv "$v(vendor):$v(library):$v(name):$v(version)"
puts "build.tcl: IP $vlnv from $ip_repo, output $name, PL clock $pl_mhz MHz, HP1 $hp1"

# --- project and block design ---------------------------------------------------------------
set_param board.repoPaths [list $boards]
create_project -force vivado_$name $proj -part xczu3eg-sbva484-1-e
set_property board_part avnet.com:ultra96v2:part0:1.2 [current_project]
set_property ip_repo_paths [list $ip_repo] [current_project]
update_ip_catalog
create_bd_design soc_bd

set ps [create_bd_cell -type ip -vlnv xilinx.com:ip:zynq_ultra_ps_e zynq_ultra_ps_e_0]
apply_bd_automation -rule xilinx.com:bd_rule:zynq_ultra_ps_e -config {apply_board_preset "1"} $ps
# Everything the design relies on is set here, not left to the board preset.
set_property -dict [list \
    CONFIG.PSU__USE__M_AXI_GP0 {1} CONFIG.PSU__USE__M_AXI_GP1 {0} CONFIG.PSU__USE__M_AXI_GP2 {0} \
    CONFIG.PSU__USE__S_AXI_GP2 {0} CONFIG.PSU__USE__S_AXI_GP3 {0} \
    CONFIG.PSU__USE__IRQ0 {1} \
    CONFIG.PSU__CRL_APB__PL0_REF_CTRL__FREQMHZ $pl_mhz \
] $ps

set ip [create_bd_cell -type ip -vlnv $vlnv ${v(name)}_0]
set slaves  [get_bd_intf_pins -of_objects $ip -filter {MODE == Slave && VLNV =~ "*:aximm_rtl:*"}]
set masters [get_bd_intf_pins -of_objects $ip -filter {MODE == Master && VLNV =~ "*:aximm_rtl:*"}]
if {[llength $slaves] != 1} { error "expected one s_axilite interface on $vlnv, found [llength $slaves]: $slaves" }
if {[llength $masters] > 1 + $hp1} {
    error "$vlnv has [llength $masters] m_axi interfaces; set SOC_HP1=1 for a second one (at most two)"
}

# Enable the HP ports the masters need, at 128 bits, before automation connects them.
set hp_ports {}
for {set i 0} {$i < [llength $masters]} {incr i} {
    set gp [expr {$i == 0 ? 2 : 3}]
    set_property -dict [list CONFIG.PSU__USE__S_AXI_GP$gp {1} CONFIG.PSU__SAXIGP${gp}__DATA_WIDTH {128}] $ps
    lappend hp_ports [expr {$i == 0 ? "S_AXI_HP0_FPD" : "S_AXI_HP1_FPD"}]
}
if {$hp1 && [llength $masters] < 2} {
    set_property -dict [list CONFIG.PSU__USE__S_AXI_GP3 {1} CONFIG.PSU__SAXIGP3__DATA_WIDTH {128}] $ps
    puts "build.tcl: SOC_HP1=1 but the IP has [llength $masters] master(s); S_AXI_HP1_FPD enabled, unconnected"
}

set clk "/zynq_ultra_ps_e_0/pl_clk0 ($pl_mhz MHz)"
apply_bd_automation -rule xilinx.com:bd_rule:axi4 -config [list \
    Clk_master Auto Clk_slave $clk Clk_xbar $clk \
    Master /zynq_ultra_ps_e_0/M_AXI_HPM0_FPD Slave [get_property PATH $slaves] \
    ddr_seg Auto intc_ip {New AXI Interconnect} master_apm 0] $slaves
foreach m $masters port $hp_ports {
    apply_bd_automation -rule xilinx.com:bd_rule:axi4 -config [list \
        Clk_master $clk Clk_slave $clk Clk_xbar $clk \
        Master [get_property PATH $m] Slave /zynq_ultra_ps_e_0/$port \
        ddr_seg Auto intc_ip {New AXI SmartConnect} master_apm 0] [get_bd_intf_pins zynq_ultra_ps_e_0/$port]
}

set irq [get_bd_pins -of_objects $ip -filter {TYPE == intr}]
if {[llength $irq] == 1} {
    connect_bd_net $irq [get_bd_pins zynq_ultra_ps_e_0/pl_ps_irq0]
} elseif {[llength $irq] > 1} {
    error "$vlnv has [llength $irq] interrupt pins; expected at most one"
} else {
    puts "build.tcl: $vlnv has no interrupt pin; pl_ps_irq0 left unconnected"
}

# --- fixed address map ------------------------------------------------------------------------
# Drop whatever automation assigned and assign every segment explicitly. In 2022.2 there is no
# unassign_bd_address; the assignments are the SEG_* objects in the masters' address spaces.
set auto [get_bd_addr_segs -quiet -of_objects [get_bd_addr_spaces -quiet -of_objects [get_bd_cells]]]
if {[llength $auto]} { delete_bd_objs $auto }
set reg_seg [get_bd_addr_segs -of_objects $slaves]
assign_bd_address -target_address_space [get_bd_addr_spaces zynq_ultra_ps_e_0/Data] \
    -offset $reg_base -range $reg_rng $reg_seg
foreach m $masters port $hp_ports {
    set ddr [get_bd_addr_segs -of_objects [get_bd_intf_pins zynq_ultra_ps_e_0/$port] -filter {NAME =~ "*DDR_LOW"}]
    if {[llength $ddr] != 1} { error "no single DDR_LOW segment behind $port: $ddr" }
    assign_bd_address -target_address_space [get_bd_addr_spaces -of_objects $m] \
        -offset 0x00000000 -range 2G $ddr
}
validate_bd_design
save_bd_design

set amap $logs/${name}_address_map.txt
set fh [open $amap w]
foreach space [get_bd_addr_spaces -of_objects [get_bd_cells]] {
    foreach seg [get_bd_addr_segs -of_objects $space] {
        puts $fh [format "%-40s %-50s offset %s range %s" $space [get_property NAME $seg] \
                  [get_property OFFSET $seg] [get_property RANGE $seg]]
    }
}
close $fh
puts "build.tcl: address map written to $amap"
puts [exec cat $amap]

# --- implementation ---------------------------------------------------------------------------
set bd [get_files soc_bd.bd]
generate_target all $bd
add_files -norecurse [make_wrapper -files $bd -top]
set_property top soc_bd_wrapper [current_fileset]

launch_runs impl_1 -to_step write_bitstream -jobs $jobs
wait_on_run impl_1
if {[get_property PROGRESS [get_runs impl_1]] ne "100%" || [string match "*ERROR*" [get_property STATUS [get_runs impl_1]]]} {
    error "implementation failed: [get_property STATUS [get_runs impl_1]]"
}

open_run impl_1
report_timing_summary -file $logs/${name}_timing.rpt
report_utilization -file $logs/${name}_utilization.rpt
set wns [get_property STATS.WNS [get_runs impl_1]]
set whs [get_property STATS.WHS [get_runs impl_1]]
puts "build.tcl: WNS $wns ns, WHS $whs ns"

set bit [glob $proj/vivado_$name.runs/impl_1/*.bit]
set hwh [glob $proj/vivado_$name.gen/sources_1/bd/soc_bd/hw_handoff/*.hwh]
file copy -force $bit $build/$name.bit
file copy -force $hwh $build/$name.hwh
write_hw_platform -fixed -include_bit -force -file $build/$name.xsa

if {$wns < 0 || $whs < 0} {
    error "timing not met (WNS $wns ns, WHS $whs ns); bitstream left in $build, not copied to $overlay"
}
file copy -force $build/$name.bit $overlay/$name.bit
file copy -force $build/$name.hwh $overlay/$name.hwh
puts "build.tcl: $overlay/$name.bit and $name.hwh written; xsa $build/$name.xsa; reports in $logs"
