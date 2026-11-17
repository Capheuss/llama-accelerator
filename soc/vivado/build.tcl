# Scripted Vivado flow (#7): block design, synthesis, implementation, bitstream, hwh and xsa export,
# timing and utilization reports. One HLS IP, wired by the interfaces it has:
#   s_axilite slave -> M_AXI_HPM0_FPD, at SOC_REG_BASE (fixed, not left to automation)
#   m_axi masters   -> S_AXI_HP0_FPD (128 bit), and S_AXI_HP1_FPD for a second master if SOC_HP1=1,
#                      or the HP ports SOC_MASTER_PORTS names; each sees DDR low at 0x0, 2 GB
#   interrupt       -> pl_ps_irq0, if the IP has one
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
#   SOC_OVERLAY     where .bit, .hwh and .build.txt are copied (default soc/overlay/ in this
#                   repository, which replaces the committed files of the same name)
#   SOC_LOGS        where reports go (default logs/ in this repository)
#   SOC_REG_BASE    register window base (default 0xA0000000), SOC_REG_RANGE (default 64K)
#   SOC_PL_MHZ      PL clock 0 in MHz (default 100)
#   SOC_HP1         1 to also enable S_AXI_HP1_FPD (default 0)
#   SOC_MASTER_PORTS  the HP port of each m_axi master, in order, e.g. "1" for one master on HP1
#                   (#16: HP1 reaches the DDR ceiling alone, HP0 does not) or "1 0". Default "0", or
#                   "0 1" with SOC_HP1=1. Overrides SOC_HP1's wiring; ports listed but without a
#                   master are enabled and left unconnected.
#   SOC_DIRECT_HP   1 to wire each m_axi master straight to its HP port, with no SmartConnect (#75):
#                   same clock, 128 bits on both sides. Default 0 (automation inserts a SmartConnect).
#   SOC_JOBS        parallel jobs (default 8)
#   SOC_BOARD_REPO  Ultra96-V2 board files (default /misc/scratch/$USER/soc-design/XilinxBoardStore/boards)
# The board files are not installed with Vivado 2022.2 here. Get them once with:
#   git clone --depth 1 --branch 2022.2 --filter=blob:none --sparse \
#       https://github.com/Xilinx/XilinxBoardStore.git /misc/scratch/$USER/soc-design/XilinxBoardStore
#   git -C /misc/scratch/$USER/soc-design/XilinxBoardStore sparse-checkout set boards/Avnet/ultra96v2
#
# Writes $SOC_BUILD/<name>.build.txt: source commit (and whether the tree was dirty), IP, the HLS
# clock the IP was synthesised for, PL clock, timing and the sha256 of the .bit and .hwh. It goes
# into SOC_OVERLAY with them.
#
# Fails (non-zero exit) on any implementation error, or if setup, hold or pulse-width timing is not
# met. Then nothing is copied to SOC_OVERLAY; the bitstream and build.txt stay in SOC_BUILD.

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
set direct   [env_or SOC_DIRECT_HP 0]
set mports   [env_or SOC_MASTER_PORTS [expr {$hp1 ? "0 1" : "0"}]]
foreach n $mports {
    if {$n ni {0 1 2 3}} { error "SOC_MASTER_PORTS: '$n' is not an HP port (0 to 3)" }
}
if {[llength [lsort -unique $mports]] != [llength $mports]} { error "SOC_MASTER_PORTS lists a port twice: $mports" }
set jobs     [env_or SOC_JOBS 8]
set boards   [env_or SOC_BOARD_REPO $scratch/soc-design/XilinxBoardStore/boards]
set proj     $build/vivado_$name
# The source state the build starts from, for the build record (read now, not at the end).
if {[catch {exec git -C $repo rev-parse HEAD} commit]} { set commit "unknown (not a git checkout)" }
if {[catch {exec git -C $repo status --porcelain --untracked-files=no} changes]} { set changes "?" }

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
# The clock period HLS synthesised the IP for, which Vitis HLS writes into component.xml as clk_period.
if {![regexp {<spirit:name>clk_period</spirit:name>\s*<spirit:value[^>]*>([^<]+)</spirit:value>} $xml -> hls_ns]} {
    set hls_ns unknown
}
puts "build.tcl: IP $vlnv from $ip_repo (HLS clock $hls_ns ns), output $name, PL clock $pl_mhz MHz, HP1 $hp1"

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
] $ps

# PL clock 0. The Ultra96-V2 preset sets PSU__OVERRIDE__BASIC_CLOCK 1, which freezes every clock
# divisor: FREQMHZ is then stored but ignored, and pl_clk0 stays at 100 MHz whatever is asked.
# Clearing the override is no fix: it recomputes the other PS clocks too (DDR moves from 266.67 to
# 262.5 MHz). So keep the override and set PL0's two divisors from its source PLL, then check the
# PL clock is what was asked and that no other PS clock moved.
proc ps_clocks {ps} {
    set r {}
    foreach p [lsearch -all -inline [list_property $ps] *ACT_FREQMHZ] {
        if {$p ne "CONFIG.PSU__CRL_APB__PL0_REF_CTRL__ACT_FREQMHZ"} { dict set r $p [get_property $p $ps] }
    }
    return $r
}
set k   CONFIG.PSU__CRL_APB__PL0_REF_CTRL
set src [expr {[get_property ${k}__ACT_FREQMHZ $ps] * [get_property ${k}__DIVISOR0 $ps] * [get_property ${k}__DIVISOR1 $ps]}]
set best {}
for {set d1 1} {$d1 <= 63} {incr d1} {
    for {set d0 1} {$d0 <= 63} {incr d0} {
        set err [expr {abs($src / ($d0 * $d1) - $pl_mhz)}]
        if {$best eq {} || $err < [lindex $best 0] - 1e-9} { set best [list $err $d0 $d1] }
    }
}
lassign $best -> d0 d1
set before [ps_clocks $ps]
set_property -dict [list ${k}__DIVISOR0 $d0 ${k}__DIVISOR1 $d1 ${k}__FREQMHZ $pl_mhz] $ps
dict for {p f} [ps_clocks $ps] {
    if {abs($f - [dict get $before $p]) > 0.001} { error "setting PL clock 0 moved $p from [dict get $before $p] to $f MHz" }
}
set pl_act [get_property CONFIG.PSU__CRL_APB__PL0_REF_CTRL__ACT_FREQMHZ $ps]
set pl_pin [expr {[get_property CONFIG.FREQ_HZ [get_bd_pins zynq_ultra_ps_e_0/pl_clk0]] / 1.0e6}]
puts "build.tcl: PL clock 0 requested $pl_mhz MHz, actual $pl_act MHz ($src MHz / $d0 / $d1), pl_clk0 pin $pl_pin MHz"
if {abs($pl_act - $pl_mhz) > 0.005 * $pl_mhz || abs($pl_pin - $pl_act) > 0.01} {
    error "PL clock 0 is $pl_act MHz (pin $pl_pin MHz), not the requested $pl_mhz MHz; pick a value $src MHz divides into, such as 100, 125, 150, 187.5, 214.3 or 250"
}

set ip [create_bd_cell -type ip -vlnv $vlnv ${v(name)}_0]
set slaves  [get_bd_intf_pins -of_objects $ip -filter {MODE == Slave && VLNV =~ "*:aximm_rtl:*"}]
set masters [get_bd_intf_pins -of_objects $ip -filter {MODE == Master && VLNV =~ "*:aximm_rtl:*"}]
if {[llength $slaves] != 1} { error "expected one s_axilite interface on $vlnv, found [llength $slaves]: $slaves" }
if {[llength $masters] > [llength $mports]} {
    error "$vlnv has [llength $masters] m_axi interfaces but SOC_MASTER_PORTS names [llength $mports] HP port(s): $mports (SOC_HP1=1 adds HP1)"
}

puts "build.tcl: master ports HP[join $mports { HP}][expr {$direct ? {, direct (no SmartConnect)} : {}}]"
# Enable the HP ports, at 128 bits, before automation connects them: HPn is S_AXI_GP(n + 2).
# Master i goes to the i-th listed port; a listed port without a master stays unconnected.
set hp_ports {}
foreach n $mports {
    set gp [expr {$n + 2}]
    set_property -dict [list CONFIG.PSU__USE__S_AXI_GP$gp {1} CONFIG.PSU__SAXIGP${gp}__DATA_WIDTH {128}] $ps
    if {[llength $hp_ports] < [llength $masters]} {
        lappend hp_ports S_AXI_HP${n}_FPD
    } else {
        puts "build.tcl: S_AXI_HP${n}_FPD enabled, unconnected (the IP has [llength $masters] master(s))"
    }
}

# pl_clk0 is the only clock in the design, so Auto picks it. Naming it would mean matching the
# label Vivado shows ("pl_clk0 (<N> MHz)"), which differs from SOC_PL_MHZ when the PLL rounds.
# The check after automation makes sure every clock input really is on pl_clk0.
set clk Auto
apply_bd_automation -rule xilinx.com:bd_rule:axi4 -config [list \
    Clk_master $clk Clk_slave $clk Clk_xbar $clk \
    Master /zynq_ultra_ps_e_0/M_AXI_HPM0_FPD Slave [get_property PATH $slaves] \
    ddr_seg Auto intc_ip {New AXI Interconnect} master_apm 0] $slaves
foreach m $masters port $hp_ports {
    if {$direct} {
        # No interconnect: the master's 128-bit AXI4 goes straight into the HP slave, and the HP port's
        # clock comes from pl_clk0 like everything else (the check below makes sure).
        connect_bd_intf_net $m [get_bd_intf_pins zynq_ultra_ps_e_0/$port]
        regexp {S_AXI_HP([0-3])_FPD} $port -> n
        connect_bd_net [get_bd_pins zynq_ultra_ps_e_0/pl_clk0] [get_bd_pins zynq_ultra_ps_e_0/saxihp${n}_fpd_aclk]
        puts "build.tcl: [get_property NAME $m] -> $port direct, no SmartConnect"
    } else {
        apply_bd_automation -rule xilinx.com:bd_rule:axi4 -config [list \
            Clk_master $clk Clk_slave $clk Clk_xbar $clk \
            Master [get_property PATH $m] Slave /zynq_ultra_ps_e_0/$port \
            ddr_seg Auto intc_ip {New AXI SmartConnect} master_apm 0] [get_bd_intf_pins zynq_ultra_ps_e_0/$port]
    }
}

set irq [get_bd_pins -of_objects $ip -filter {TYPE == intr}]
if {[llength $irq] == 1} {
    connect_bd_net $irq [get_bd_pins zynq_ultra_ps_e_0/pl_ps_irq0]
} elseif {[llength $irq] > 1} {
    error "$vlnv has [llength $irq] interrupt pins; expected at most one"
} else {
    puts "build.tcl: $vlnv has no interrupt pin; pl_ps_irq0 left unconnected"
}

set pl_clk_net [get_bd_nets -of_objects [get_bd_pins zynq_ultra_ps_e_0/pl_clk0]]
foreach p [get_bd_pins -of_objects [get_bd_cells] -filter {TYPE == clk && DIR == I}] {
    if {[get_bd_nets -quiet -of_objects $p] ne $pl_clk_net} { error "clock input $p is not on pl_clk0" }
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
set wns  [get_property STATS.WNS [get_runs impl_1]]
set whs  [get_property STATS.WHS [get_runs impl_1]]
set tpws [get_property STATS.TPWS [get_runs impl_1]]
set met  [expr {$wns >= 0 && $whs >= 0 && $tpws >= 0}]
puts "build.tcl: WNS $wns ns, WHS $whs ns, TPWS $tpws ns"

set bit [glob $proj/vivado_$name.runs/impl_1/*.bit]
set hwh [glob $proj/vivado_$name.gen/sources_1/bd/soc_bd/hw_handoff/*.hwh]
file copy -force $bit $build/$name.bit
file copy -force $hwh $build/$name.hwh
write_hw_platform -fixed -include_bit -force -file $build/$name.xsa

# Build record: what built this bitstream, for a PR that commits it (soc/overlay/README.md).
proc sha256 {f} { return [lindex [exec sha256sum $f] 0] }
set record $build/$name.build.txt
set fh [open $record w]
puts $fh "name:        $name"
puts $fh "built:       [clock format [clock seconds] -gmt 1 -format {%Y-%m-%dT%H:%M:%SZ}] on [info hostname], Vivado [version -short]"
puts $fh "commit:      $commit[expr {$changes eq {} ? {} : { (tree had uncommitted changes)}}]"
puts $fh "ip:          $vlnv"
puts $fh "ip_repo:     $ip_repo"
puts $fh "hls_clock:   $hls_ns ns (clk_period in the IP's component.xml)"
puts $fh "pl_clk0:     requested $pl_mhz MHz, actual $pl_act MHz"
puts $fh "register:    $reg_base, $reg_rng; HP1 $hp1"
set wiring {}
foreach m $masters p $hp_ports { lappend wiring "[get_property NAME $m] -> $p" }
puts $fh "masters:     [join $wiring {, }][expr {$direct ? { (direct, no SmartConnect)} : {}}]"
puts $fh "timing:      WNS $wns ns, WHS $whs ns, TPWS $tpws ns: [expr {$met ? {met} : {NOT MET}}]"
puts $fh "bit sha256:  [sha256 $build/$name.bit]"
puts $fh "hwh sha256:  [sha256 $build/$name.hwh]"
close $fh
puts [exec cat $record]

if {!$met} {
    error "timing not met (WNS $wns ns, WHS $whs ns, TPWS $tpws ns); bitstream and $name.build.txt left in $build, nothing copied to $overlay"
}
foreach ext {bit hwh build.txt} { file copy -force $build/$name.$ext $overlay/$name.$ext }
puts "build.tcl: $overlay/$name.{bit,hwh,build.txt} written; xsa $build/$name.xsa; reports in $logs"
