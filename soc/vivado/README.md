# soc/vivado/

`build.tcl` builds the hardware from a clean clone in batch mode (#7): block design, synthesis,
implementation, bitstream, `.hwh` and `.xsa` export, and timing, utilization and address-map
reports in `logs/`. It fails if setup, hold or pulse-width timing is not met (WNS, WHS or TPWS
below 0), and then copies nothing to `SOC_OVERLAY`. Run it through the wrapper, which starts Vivado
in the background with a log:

```sh
SOC_IP_REPO=<hls project>/solution1/impl/ip soc/vivado/build.sh       # background; prints the log path
tail -f logs/vivado-llama_accel-<time>.log
SOC_IP_REPO=... soc/vivado/build.sh --fg                               # wait, return Vivado's status
```

The design is one HLS IP, wired by the interfaces it has:

| IP interface | Connected to | Address |
| --- | --- | --- |
| `s_axilite` slave | `M_AXI_HPM0_FPD` through an AXI interconnect | `SOC_REG_BASE`, default `0xA0000000`, 64 KiB |
| first `m_axi` master | `S_AXI_HP0_FPD`, 128 bit, through a SmartConnect | DDR low, `0x0`, 2 GB |
| second `m_axi` master (`SOC_HP1=1`) | `S_AXI_HP1_FPD`, 128 bit | DDR low, `0x0`, 2 GB |

Which HP port each master uses is `SOC_MASTER_PORTS`, in master order (default `0`, or `0 1` with
`SOC_HP1=1`): `SOC_MASTER_PORTS=1` puts a single master on HP1, which reaches the DDR ceiling alone
at 250 MHz while HP0 does not (#16, #75). By default automation puts a SmartConnect between each
master and its HP port; `SOC_DIRECT_HP=1` wires the master straight to the port instead, on the same
clock and at 128 bits on both sides (#75's 250 MHz GEMV). `build.txt` records each master's port and
whether it is direct.
| `interrupt`, if the IP has one | `pl_ps_irq0` (GIC SPI 89) | |

On the graded path nothing services the interrupt, although a driver could. Since 2026-11-13 the
grader loads a kernel module and a device tree overlay with the bitstream (`submission.json`'s
`kernel` block), and ours, `soc_accel.ko` (#64), only allocates the weight buffers and maps the
registers. `llama-server` polls for completion instead (PLAN.md section 5.4), for three reasons:
an interrupt would add a system call and interrupt latency to every job, the CPU has nothing else
to do while a job runs, and PYNQ's generic-UIO `fabric` node already holds the PL interrupt (Linux
IRQ 53), so a second `request_irq` on it would fail. The line is wired only for bring-up tests such
as the tutorial driver; an IP without one builds the same way.

PL clock 0 (`SOC_PL_MHZ`, default 100) clocks the IP and the interconnects. The grader loads the
`.hwh` with the `.bit` and sets the PL clocks from it (another team's run came up at 187.5 MHz),
so `SOC_PL_MHZ` is a real tuning parameter, limited by timing closure.

PL clock 0 is the 1500 MHz IOPLL divided by two integers, so ask for a value that divides it:
100, 125, 136.4, 150, 166.7, 187.5, 214.3, 250 or 300. Anything else fails the build. Above
333.3 MHz Vivado also warns that `M_AXI_HPM0_FPD` is out of range. The Ultra96-V2 board preset locks every PS clock divisor (`PSU__OVERRIDE__BASIC_CLOCK`), so setting the
frequency the usual way (`PL0_REF_CTRL__FREQMHZ`) is ignored and leaves 100 MHz; until #7's review
every build here was 100 MHz whatever was asked. Clearing the lock is no fix either, because it
also moves the DDR clock from 266.67 to 262.5 MHz. So `build.tcl` sets PL0's two divisors directly,
then fails if PL clock 0 is not the requested value or any other PS clock moved. The requested and
actual clock are in the log and in `<name>.build.txt`.

The address map is
assigned in the script, not left to automation. Swapping the IP means changing `SOC_IP_REPO`;
the IP's name and interfaces come from its `component.xml`. Output files are named `SOC_NAME`
(default `llama_accel`). The header of `build.tcl` lists every parameter, and how to fetch the
Ultra96-V2 board files, which Vivado 2022.2 here does not have.

The Vivado project goes in `SOC_BUILD`, default `/misc/scratch/$USER/soc-design/build`. Both
scripts refuse a directory outside `/misc/scratch/$USER/` or inside the repository, and Vivado runs
from there, so its `.Xil/`, journal and pid files never land in the repository or shared scratch.

Every build writes `<name>.build.txt` next to the bitstream: the source commit and whether the
tree had uncommitted changes, the IP's VLNV, the clock period HLS synthesised it for (`clk_period`
in its `component.xml`), the requested and actual PL clock, WNS, WHS and TPWS,
and the sha256 of the `.bit` and `.hwh`. It is copied to `SOC_OVERLAY` with them. Commit it with
any bitstream you commit; it is the evidence `../overlay/README.md` asks for.

`SOC_OVERLAY` defaults to `soc/overlay/` in the checkout, which replaces the committed files of the
same name. For a test build, point it at scratch (`SOC_OVERLAY=/misc/scratch/$USER/soc-design/build/out`).

With `SOC_HLS_TCL`, `build.sh` deletes the previous `component.xml` before running HLS, so a run
that does not export the IP fails instead of building the old one.
