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
