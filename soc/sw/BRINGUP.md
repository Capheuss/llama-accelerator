# Board bring-up notes

Findings from running things on the team Ultra96. Each number says whether it was measured [M]
(with the date and log) or estimated [E].

<!-- Section 1 (pinned memory, #11) comes from PR #48. -->

## 2. Course tutorial bring-up (issue #6)

The tutorial's multiply-accumulate example (`Ultra96_tutorial.pdf` section 3, `gerstl/Board_demo`
`acec4a5`), run end to end on our board image: PYNQ 3.0.1, kernel `5.15.19-xilinx-v2022.1`. It
proves the tool flow, run-time bitstream loading, the PL interrupt and a kernel driver before our
own IP exists. The same bitstream is the one in `submission.json` for the CPU-only submission (#5).

### 2.1 Build on LRC

```sh
source /usr/local/packages/Xilinx_2022.2/Vitis_HLS/2022.2/settings64.sh
vitis_hls -f soc/hls/hls_macc/run_hls.tcl -l logs/hls_macc_hls.log
source /usr/local/packages/Xilinx_2022.2/Vivado/2022.2/settings64.sh
SOC_IP_REPO=/misc/scratch/$USER/soc-design/build/hls_macc/solution1/impl/ip SOC_NAME=hls_macc \
    SOC_OVERLAY=/misc/scratch/$USER/soc-design/build/out soc/vivado/build.sh --fg
```

- The tutorial's GUI steps are scripted: HLS in `run_hls.tcl`, Vivado in the general
  `soc/vivado/build.tcl` (#7). The committed bitstream was built by the earlier, tutorial-specific
  `hls_macc_bd.tcl` (commit `9cd447d4f`, now retired). Vivado 2022.2 here has no Ultra96-V2 board
  files; the header of `build.tcl` says how to fetch them into scratch.
- [M 2026-11-11]:
  - HLS: C sim 32/32, co-sim PASS, 2.683 ns estimated against the 4 ns target.
  - Vivado: 0 critical warnings, WNS +6.256 ns at the 100 MHz `pl_clk0`, 2,657 LUTs, 3 DSPs.
    The IP is at `0xA0000000` (64 KiB) with its interrupt on `pl_ps_irq0`.
- [M 2026-11-13, script-built, #7]: `build.sh` from a clean clone at `82c416185`, with the commands
  above:
  - 0 critical warnings, WNS +6.401 ns, WHS +0.020 ns, 1,186 LUTs, 1,254 registers, 3 DSPs.
    Fewer LUTs than the committed build because it has no `M_AXI_HPM1_FPD`.
  - `.bit` sha256 `918cbec4...eb37`.
  - The same board tests passed with it (2.2 and 2.5, log
    `~/crodolph/script-test/board_app/hls_macc_driver_test.log` on the board, 00:36 UTC): load in
    2.49 s, MAC test PASS, `./example 6 7` = 42 and `./example 3 4` = 12, 2 interrupts.
  - The committed `soc/overlay/hls_macc.bit` is still the earlier build. Both behave the same, so
    it was not replaced.

### 2.2 Load the bitstream at run time

PYNQ's `Overlay` works, as root, with the `.bit` and the `.hwh` of the same basename side by side.
No reboot, no device tree change, no copy to `/boot` (our `/boot` has no `system.bit` or
`system.dtb`, so the tutorial's PetaLinux step 3(b) does not apply).

```sh
# on the board, in a directory holding hls_macc.bit, hls_macc.hwh and soc/sw/hls_macc_load_test.sh
sudo ./hls_macc_load_test.sh
```

- Under `sudo`, PYNQ needs the login environment: `/etc/profile.d/xrt_setup.sh`
  (`XILINX_XRT=/usr`), `boardname.sh` and `pynq_venv.sh`. Without `xrt_setup.sh` it fails with
  `RuntimeError: No Devices Found`. The script sources all three.
- [M 2026-11-12]:
  - Loaded in 1.55 to 2.19 s.
  - `/sys/class/fpga_manager/fpga0/state` goes from `unknown` to `operating`.
  - PL clock 0 is 99.999 MHz before and after. Other PS settings were not compared.
  - Five MACs through the registers are correct.
- There is no unload. The next `Overlay` load or a reboot replaces the design. Leaving `hls_macc`
  loaded is harmless while nothing else uses the PL.

### 2.3 Build the driver

The module cannot be built on the board as it stands. Its `/lib/modules/<release>/build` is an
unprepared header tree (`asm/types.h` not found; no `fixdep` or `modpost`), and preparing it means
running `make modules_prepare` as root in a system directory. The course's
`/home/projects/gerstl/ece382m/plnx_kernel` is release `5.15.36-xilinx-v2022.2`, so modules built
against it are refused on our `5.15.19-xilinx-v2022.1` kernel.

`soc/sw/build_fpga_drv.sh` does it on LRC instead. It copies the board's header tree to scratch
once (94 MB), prepares it with the Xilinx 2022.2 cross-compiler, and builds `fpga_drv.ko` with the
tutorial's `-fno-stack-protector`. The result's vermagic,
`5.15.19-xilinx-v2022.1 SMP mod_unload aarch64`, matches the board's own modules. `example` is
plain user code: build it on the board with `gcc -O2 -Wall example.c -o example`.

### 2.4 Device tree instead of NO_DTS

PYNQ's device tree already has a node for the PL, exactly what the tutorial's PetaLinux step would
add:

| | |
| --- | --- |
| Node | `a0000000.fabric`, compatible `generic-uio`, bound to `uio_pdrv_genirq` as `/dev/uio4` |
| `reg` | `0xA0000000`, size `0x10000` |
| `interrupts` | SPI `0x59` (89), level. GIC hwirq 121, **Linux IRQ 53** |

So `NO_DTS` is not needed. Its hard-coded `INTERRUPT 54` would also be wrong on this image, since
the IRQ is 53, and UIO already holds that IRQ, so the driver's unshared `request_irq` would fail.
Instead, the node is lent to `fpga_drv` for the test, and the driver's normal device-tree probe
gets the address and IRQ from it:

```sh
echo a0000000.fabric > /sys/bus/platform/drivers/uio_pdrv_genirq/unbind
echo fpga > /sys/bus/platform/devices/a0000000.fabric/driver_override
insmod fpga_drv.ko
# ... ./example A B ...
rmmod fpga_drv
echo > /sys/bus/platform/devices/a0000000.fabric/driver_override
echo a0000000.fabric > /sys/bus/platform/drivers/uio_pdrv_genirq/bind
```

`soc/sw/hls_macc_driver_test.sh` does all of this as root:

- It checks every input first: the files, and that `fpga_drv.ko`'s vermagic matches `uname -r`.
  It also checks the node is on UIO and `fpga_drv` is not loaded. Nothing on the board changes
  if one fails.
- It runs `hls_macc_load_test.sh` and goes on only if that exits 0 with `MAC test: PASS` and
  `fpga_manager after: operating`. The driver never touches `0xA0000000` without a configured PL.
- Its exit trap puts the node back on UIO. If it cannot (for example `rmmod` fails because
  something holds `/dev/fpga`), it prints `RESTORE FAILED`, the commands to fix it by hand, and
  exits 3.

Everything goes in one directory on the board. From the repository root on LRC, after
`soc/sw/build_fpga_drv.sh`:

```sh
d=<you>/hls_macc_test                 # your own directory on the board, relative to ~xilinx
b=/misc/scratch/$USER/soc-design/board_app
ssh ultra96 "mkdir -p $d"
scp soc/sw/hls_macc_driver_test.sh soc/sw/hls_macc_load_test.sh \
    soc/overlay/hls_macc.bit soc/overlay/hls_macc.hwh \
    $b/fpga_drv.ko $b/example.c ultra96:$d/
ssh ultra96 "cd $d && gcc -O2 -Wall example.c -o example"
ssh -t ultra96 "sudo ~/$d/hls_macc_driver_test.sh"   # announce first: it loads a bitstream
ssh ultra96 "tail -F ~/$d/hls_macc_driver_test.log"  # to follow along from another terminal
```

To test another bitstream with the same IP (for example one built by `soc/vivado/build.sh`),
copy its `.bit` and `.hwh` over `hls_macc.bit` and `hls_macc.hwh` in that directory.

### 2.5 Result

[M 2026-11-12 20:50 UTC, log `~/crodolph/board_app/driver_test.log` on the board]:
- `fpga_drv.ko` sha256 `6567bad1...46b4`, `example` sha256 `ddd45095...47b2`.
- `fpga a0000000.fabric: fpga_drv: 0xa0000000 size 0x00010000 ... using interrupt 53`, then
  `/dev/fpga` (10, 125).
- `./example 6 7` printed `Interrupt detected` and `C += A*B is 42`.
- `./example 3 4` printed `Interrupt detected` and `C += A*B is 12`.
- Interrupts: `/proc/fpga` 0 -> 2, and Linux IRQ 53 counted 2 more.
- After the test: `fpga_drv` unloaded, the node back on `uio_pdrv_genirq`, `/dev/uio4` named
  `fabric`.

`example` never writes `accum_clr` (offset `0x30`), and the IP keeps its argument registers between
jobs. After the load test, whose last MAC sets it to 1, every `example` run starts from a cleared
accumulator, so the result is `A*B`. If `accum_clr` is 0, it is the running sum.

## 3. Run-time load, PS check and restore (issue #8)

The grader loads our `.bit` with its `.hwh` and runs no setup script (FINAL_PROJECT_CONTEXT.md).
Settings that the boot loader normally applies from the hardware design, such as PL clocks and
AXI port widths, are then only right if the load itself sets them. A wrong HP port width
corrupts data silently.

### 3.1 What a PYNQ load applies from the `.hwh`

Read from the PYNQ 3.0.1 source on the board (`pynq/overlay.py`, `pynq/ps.py`,
`pynq/pl_server/embedded_device.py`); `ps_check.py` measures the result on the board.
`Overlay(bit)` does, in order:

1. Programs the PL through the FPGA manager (`/sys/class/fpga_manager/fpga0`, full bitstream).
2. **AXI port widths**, for every port listed in the `.hwh`, used or not:
   - `S_AXI_GP0-6` (HPC0/1, HP0-3, LPD): `C_SAXIGPn_DATA_WIDTH` into the AFIFM read and write
     control registers (`FABRIC_WIDTH`, bits [1:0], 0 = 128, 1 = 64, 2 = 32), at `0xFD360000`
     to `0xFD3B0000` and `0xFF9B0000`, read control at `+0x00`, write control at `+0x14`.
   - `M_AXI_GP0-2` (HPM0/1 FPD, HPM0 LPD): `C_MAXIGPn_DATA_WIDTH` into the FPD SLCR
     (`0xFD615000`, bits [9:8] and [11:10]) and LPD SLCR (`0xFF419000`, bits [9:8]),
     0 = 32, 1 = 64, 2 = 128.
3. **PL clocks** 0 to 3 (`PL0_REF_CTRL` to `PL3_REF_CTRL`, `0xFF5E00C0` to `0xFF5E00CC`):
   - for a clock the `.hwh` enables, `DIVISOR0` and `DIVISOR1` from the `.hwh`, and the clock is
     turned on;
   - for a clock it does not enable, PYNQ still turns it on, with divisors for about 100 MHz
     from whatever source it has.

What it does **not** apply:

- **The clock source.** `set_pl_clk` assigns `SRC_FIELD`, but the register's field is called
  `SRCSEL`, so the source PLL is never written. The divisors from the `.hwh` are applied to
  whichever PLL the clock already uses. If a design picked another PLL, or the PLL ran at another
  rate, the PL clock would be wrong with no error.
- **The PLLs themselves** (IOPLL, RPLL, DPLL): they stay as the boot loader set them.
- **Anything else in the PS configuration** in the `.hwh`. A load touches nothing but the steps
  above (plus XRT's memory bookkeeping).

For us that is fine as long as PL clock 0 comes from the IOPLL at 1500 MHz, which is how
`soc/vivado/build.tcl` builds it (#7). `ps_check.py` turns each of these assumptions into a check.

### 3.2 The scripts

All run as root on the board, from one directory holding the scripts, the `.bit` and its `.hwh`:

| Script | Does |
| --- | --- |
| `load_overlay.sh <design.bit>` | Loads it with PYNQ's `Overlay`, as the grader does. Prints both hashes, the FPGA manager state and the PL clocks, then runs `ps_check.py` on the `.hwh`. Exit 0 only if the load worked and the PS matches. Writes `load_overlay.log` and `load_overlay_regs.json` into `$LOAD_OVERLAY_OUT` (default: next to the script), owned by the sudo user |
| `ps_check.py <design.hwh>` | Reads the PL clock and AXI width registers from `/dev/mem`, read-only, PS registers only, and compares them with the `.hwh`. For each clock the design enables: clock on, source PLL, divisors, frequency. A source PLL in bypass or reset makes the frequency unknown, which fails, since its programmed multiplier no longer applies. For each port it enables: read and write width. Unused clocks and ports are notes. Exit 1 on any mismatch. `--dump regs.json` saves what it read, even when a read fails part way; `--regs regs.json` checks a saved dump |
| `restore_overlay.sh [design.bit]` | Loads the team's idle design, `hls_macc.bit` by default, and checks it |

There is no unload. The FPGA manager only replaces a full bitstream, and this image has no PYNQ
base overlay for the Ultra96: its only one is `sensors96b`, which drives the mezzanine UARTs.
So "restore" means loading a known idle design. `hls_macc.bit` is the committed tutorial design
that `submission.json` points at: one MAC at `0xA0000000`, PL clock 0 at 100 MHz, every port
128 bit.

`soc/sw/test_ps_check.py` tests `ps_check.py` on LRC with the committed `hls_macc.hwh` and
synthetic register dumps: a matching board, a wrong PL clock, a wrong source PLL, a bypassed or
reset PLL, a clock that is off, HP0 at 64 bit against a 128-bit design and the reverse, a wrong master width, unused ports,
a partial dump after a read error, and bad input. Run it with `python3 soc/sw/test_ps_check.py`.

### 3.3 On the board

Staging, from the repository root on LRC:

```sh
d=<you>/overlay_test                  # your own directory on the board, relative to ~xilinx
ssh ultra96 "mkdir -p $d"
scp soc/sw/load_overlay.sh soc/sw/ps_check.py soc/sw/restore_overlay.sh \
    soc/overlay/hls_macc.bit soc/overlay/hls_macc.hwh ultra96:$d/
ssh -t ultra96 "sudo ~/$d/load_overlay.sh ~/$d/hls_macc.bit"   # announce first: loads a bitstream
ssh -t ultra96 "sudo python3 ~/$d/ps_check.py ~/$d/hls_macc.hwh"
ssh -t ultra96 "sudo ~/$d/restore_overlay.sh"
ssh ultra96 "tail -F ~/$d/load_overlay.log"                     # to follow along
```

A deliberate mismatch without changing the board: check the loaded design against a copy of its
`.hwh` that claims HP0 is used at 64 bit. `ps_check.py` only reads.

```sh
ssh ultra96 "cd $d && sed -e 's/\"PSU__USE__S_AXI_GP2\" VALUE=\"0\"/\"PSU__USE__S_AXI_GP2\" VALUE=\"1\"/' \
    -e 's/\"C_SAXIGP2_DATA_WIDTH\" VALUE=\"128\"/\"C_SAXIGP2_DATA_WIDTH\" VALUE=\"64\"/' hls_macc.hwh > hp0_64.hwh"
ssh -t ultra96 "sudo python3 ~/$d/ps_check.py ~/$d/hp0_64.hwh"   # expect FAIL S_AXI_HP0_FPD, exit 1
```

### 3.4 Result

[M 2026-11-13 06:30 UTC, PYNQ 3.0.1, kernel `5.15.19-xilinx-v2022.1`, scripts from `96a6f5569`; log
`~/crodolph/overlay_test/verify_8.log` on the board]. One driver script ran 11 steps, and every
exit code was the expected one:

| Step | Result |
| --- | --- |
| Rounds 1 and 2: `load_overlay.sh hls_macc.bit`, `ps_check.py hls_macc.hwh`, `restore_overlay.sh` | All PASS, 3 checks each: `pl_clk0` IOPLL / 15 / 1 = 100.000 MHz, `M_AXI_HPM0_FPD` and `M_AXI_HPM1_FPD` 128 bit. Loads took 1.42 to 2.13 s |
| `ps_check.py hp0_64.hwh` (HP0 used at 64 bit in the `.hwh`) | FAIL, exit 1: `S_AXI_HP0_FPD: board read 128 / write 128 bit; .hwh 64 bit` |
| `load_overlay.sh hls_macc_f187.bit` (the 187.5 MHz build from #55's review) | PASS: `pl_clk0` IOPLL / 8 / 1 = 187.500 MHz, as the `.hwh` says |
| `ps_check.py hls_macc.hwh` with the 187.5 MHz design loaded | FAIL, exit 1: `pl_clk0` divisors and frequency differ from the 100 MHz `.hwh` |
| `restore_overlay.sh` | PASS, back to 100 MHz |

[M 2026-11-13 21:09 UTC, scripts from `c6b509fa1` after #59's review] The same 11 steps passed
again, plus the review fixes:
- The log and dump are owned by the sudo user (`xilinx`), not root.
- `load_overlay.log` ends with the `load_overlay: PASS` line.
- A non-root run prints `run with sudo` and exits 2.
- `LOAD_OVERLAY_OUT=out_test` puts both files there.

What the board run adds to section 3.1:

- **The clock in the `.hwh` reaches the hardware.** PYNQ applied the 187.5 MHz design's divisors
  (8, 1), so a clock chosen with `SOC_PL_MHZ` (#7) is what runs.
- **Unused PL clocks are turned on.** PL clocks 1 to 3, which neither design enables, were on at
  100 MHz from the IOPLL after every load, as the code reading predicted.
- **Two ways of printing the same clock.** PYNQ's `Clocks` prints 99.999 MHz where `ps_check.py`
  prints 100.000, because PYNQ assumes a 33.333 MHz reference and the `.hwh` says 33.333333. The
  divisors are identical.
- **Not yet shown on the board:** a source-PLL mismatch, since no design here uses another PLL
  (the host tests cover it), and a design that really uses HP0. The first one is #16's DDR
  reader.

## 4. Kernel driver `soc_accel.ko` and its overlay (issue #64)

The driver that gives `llama-server` the weights' memory and the register window on the graded
path (PLAN.md section 5.4). Sources, build and tests are in `soc/driver/` (its README).

### 4.1 The load sequence, as the grader runs it

The grader loads the bitstream, then `insmod`s the module and applies the overlay, and removes the
module after the run (course staff, 2026-11-13). By hand, as root:

```sh
./load_overlay.sh hls_macc.bit                    # or the accelerator's bitstream
insmod soc_accel.ko                               # no device yet: nothing matches until the overlay
mkdir /sys/kernel/config/device-tree/overlays/soc_accel
cat soc_accel.dtbo > /sys/kernel/config/device-tree/overlays/soc_accel/dtbo   # status: applied
# ... /dev/soc_accel exists; llama-server opens it ...
rmmod soc_accel                                   # refused while the device is open
rmdir /sys/kernel/config/device-tree/overlays/soc_accel
```

The overlay adds `/soc_accel@a0000000` next to PYNQ's `/fabric@A0000000` at the root (both
`#address-cells` and `#size-cells` 2 there). The two share the register window: PYNQ's
`uio_pdrv_genirq` keeps the `fabric` node and its IRQ 53, and our driver requests no interrupt and
does not claim the window exclusively.

### 4.2 Buffers and a running job

If `llama-server` dies mid-job (for example `SIGKILL`), the kernel closes the device while the
accelerator may still read weights and write results (soc/docs/INTERFACE.md section 7). So release
does not free a busy IP's buffers:

- If the process never mapped the register window, it cannot have started a job: its buffers are
  freed at once, and the driver reads no register. Probing and buffer-only use stay safe with no
  bitstream loaded.
- Otherwise release reads `AP_CTRL`. Idle (`(AP_CTRL & (AP_START | AP_IDLE)) == AP_IDLE`): freed at
  once. Busy: kept on a pending list, checked every 10 ms (every 100 ms after the first second),
  and freed when the IP is idle; the kernel logs `IP busy at close` and `IP idle after N ms`.
- `rmmod` (or the overlay's removal) waits up to 2 s for pending buffers. If the IP is still busy
  then, they stay allocated until a reboot, with a warning: a leak is safer than freeing memory the
  IP may write. Only reloading the bitstream resets a stuck IP.
- That `AP_CTRL` read assumes the bitstream that was loaded when the process started is still
  there. On the grader the order guarantees it. **On our shared board, never load a bitstream
  while `/dev/soc_accel` is open** (`fuser /dev/soc_accel` shows who holds it): with another design,
  or none, at that address, the read at close can hang the bus.
- If the kernel cannot allocate the small bookkeeping for pending buffers, release waits for the IP
  in place with the same rule: up to 2 s, then leak rather than free.
- The module parameter `fake_busy_ms` (test only, default 0) makes the IP look busy for that long
  after a close, which `board_test.sh` uses to exercise these paths with `hls_macc`.

### 4.3 Building for another kernel

`soc/driver/build.sh` builds against the board's header tree that `soc/sw/build_fpga_drv.sh`
prepares once in `/misc/scratch/$USER/soc-design/kbuild-<release>`. For another kernel release, run
`build_fpga_drv.sh` with `BOARD` pointing at a board running it, then `KERNEL_RELEASE=<release>
soc/driver/build.sh`. Both boards run `5.15.19-xilinx-v2022.1` today, so the committed module is
the one the grader loads.

### 4.4 Results

**First run, one 700 MB buffer** [M 2026-11-14 02:10 UTC, `830bceb1e`]: everything passed except
the allocation. The CMA region was fragmented after about five hours of uptime: `dma_heap` also
failed at 700 MB, and a page map showed the largest clean stretch was 391 MB, of 929 MB free
(FINAL_PROJECT_CONTEXT.md). The driver was changed to hand out several buffers.

**Several buffers** [M 2026-11-14 02:35 UTC, `0228de02b`, `soc_accel.ko` sha256 `f9b4d56f...`,
`board_test.sh`, on the same fragmented board]: **PASS, 3 cycles.** In every cycle:

- `insmod`, then the overlay; no device before the overlay; the probe logs the window
  `0xa0000000`, 64 KiB.
- **700 MiB placed in 6 buffers** (five of 128 MiB and one of 60 MiB) in 0.14 to 0.49 s, all inside
  the 2 GB PL window. The placements avoid the immovable pages, for example `0x56e00000`, just past
  the cluster near `0x56c00000`.
- **Copying 700 MiB into the uncached buffers from a cached source: 0.58 to 0.60 s, about
  1.2 GB/s.** The one-time weight copy is far inside the grader's 300 s start limit.
- Physical addresses proven: 18 samples of 64 KiB (start, middle, end of every buffer) read back
  through `/dev/mem`.
- Registers through the driver's `mmap`: `AP_CTRL` `0x4` (idle); `0x12345678` written to A and read
  back. PYNQ's `fabric` node stays on `uio_pdrv_genirq` and reads the same value through `/dev/uio4`.
- Refusals: a second open (`EBUSY`), a buffer above 256 MiB (`EINVAL`), `rmmod` while open.
- Removal, module first (cycle 1) and overlay first (cycles 2 and 3): no module, no device and no
  overlay afterwards; the kernel logs `freed 6 buffers, 700 MiB`; `CmaFree` ends at or above its
  value at the start of the cycle.

**With the deferred free** [M 2026-11-14 03:03 UTC, `5d94bb4d3`, `soc_accel.ko` sha256 `58086001...`,
`board_test.sh`]: **PASS, 3 cycles plus the deferred-free cases.** The three cycles behaved as
above (700 MiB in 6 buffers in 0.11 s, copy 1.24 to 1.31 GB/s). Then, with `fake_busy_ms`:

- Registers never mapped: freed at once (`freed 1 buffers, 64 MiB`); the driver read no register.
- Busy at close (300 ms): kept (`IP busy at close: keeping 1 buffers`, `CmaFree` 62 MB lower
  while held), then `IP idle after 312 ms: freed 1 buffers, 64 MiB`.
- `rmmod` with buffers pending (1 s): `rmmod` waited 0.99 s, then freed them (`IP idle after
  1008 ms`).
- Nothing leaked.

**After #68's review** [M 2026-11-14, `soc_accel.ko` sha256 `d22e3502...` (the committed build:
the bookkeeping-failure path now polls then leaks), `board_test.sh` with kernel-log markers
(`d25a25249`), board up about 10 hours]: **PASS, 3 cycles plus the deferred-free cases.** 700 MiB
in 6 buffers in 0.12 to 0.14 s, copy about 1.3 GB/s; with registers never mapped, freed at once;
busy at close, kept, then freed after 304 ms; `rmmod` while pending, waited 1.00 s, then freed;
nothing leaked. The earlier run of this build failed only in the test: it found new kernel
messages by line count, which stops moving once the log buffer is full.

The deferred free costs nothing on a graded run: it only runs when the device is closed (once, at
`llama-server` exit), the HAL waits for idle before exiting, so the check is one register read, and
the driver is not in the per-job path at all.
