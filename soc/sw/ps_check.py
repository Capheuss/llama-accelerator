#!/usr/bin/env python3
"""#8: compare the PS configuration the board has now with what a design's .hwh expects.

    sudo python3 ps_check.py design.hwh                    read the registers from /dev/mem
    sudo python3 ps_check.py design.hwh --dump regs.json   also save what was read
    python3 ps_check.py design.hwh --regs regs.json        check a saved dump instead (no board)

Checks what the design uses:
  - every PL clock the .hwh enables: clock on, source PLL, both divisors, and the frequency they
    give against the .hwh's ACT_FREQMHZ;
  - the data width of every AXI port the .hwh enables: S_AXI_GP0-6 (HPC0/1, HP0-3, LPD) in their
    AFIFM read and write control registers, M_AXI_GP0-2 (HPM0/1 FPD, HPM0 LPD) in the FPD and LPD
    SLCR.
Clocks and ports the design does not use are reported as notes, not failures.

Only reads. /dev/mem is opened read-only and only PS registers are touched (CRL_APB, CRF_APB, the
AFIFM blocks and the SLCRs), never a PL address, so it is safe with or without a bitstream.
Register addresses and fields are the ones PYNQ 3.0.1 programs on a load (pynq/ps.py and
pynq/pl_server/embedded_device.py); soc/sw/BRINGUP.md section 3 has the details.

Exit status: 0 everything matches, 1 a mismatch, 2 a usage or input error.
"""

import argparse
import json
import mmap
import os
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass

CRL_APB = 0xFF5E0000
CRF_APB = 0xFD1A0000

# PL clock control (CRL_APB): SRCSEL [2:0], DIVISOR0 [13:8], DIVISOR1 [21:16], CLKACT [24].
PL_REF_CTRL = [CRL_APB + 0xC0, CRL_APB + 0xC4, CRL_APB + 0xC8, CRL_APB + 0xCC]
# Source PLL by SRCSEL value. PLL control: RESET [0], BYPASS [3], FBDIV [14:8], DIV2 [16],
# PRE_SRC [22:20] (0 = PS_REF_CLK). In bypass or reset the PLL still reads its programmed FBDIV,
# so the frequency computed from it would be wrong; the check reports it as unknown instead.
PLL_CTRL = {0: ("IOPLL", CRL_APB + 0x20), 2: ("RPLL", CRL_APB + 0x30), 3: ("DPLL", CRF_APB + 0x2C)}
SRCSEL = {name: sel for sel, (name, _) in PLL_CTRL.items()}

# PS slave ports: AFIFM RDCTRL (+0x00) and WRCTRL (+0x14), FABRIC_WIDTH [1:0].
AFIFM = {0: 0xFD360000, 1: 0xFD370000, 2: 0xFD380000, 3: 0xFD390000,
         4: 0xFD3A0000, 5: 0xFD3B0000, 6: 0xFF9B0000}
AFIFM_WIDTH = {0: 128, 1: 64, 2: 32}
SAXI_NAME = {0: "S_AXI_HPC0_FPD", 1: "S_AXI_HPC1_FPD", 2: "S_AXI_HP0_FPD", 3: "S_AXI_HP1_FPD",
             4: "S_AXI_HP2_FPD", 5: "S_AXI_HP3_FPD", 6: "S_AXI_LPD"}

# PS master ports: data-width select in the FPD SLCR (GP0, GP1) and the LPD SLCR (GP2).
MAXI = {0: (0xFD615000, 8), 1: (0xFD615000, 10), 2: (0xFF419000, 8)}
MAXI_WIDTH = {0: 32, 1: 64, 2: 128}
MAXI_NAME = {0: "M_AXI_HPM0_FPD", 1: "M_AXI_HPM1_FPD", 2: "M_AXI_HPM0_LPD"}

FREQ_TOLERANCE = 0.005  # relative; the .hwh rounds the 33.333 MHz reference


def out(msg: str, stream=None) -> None:
    """One report line (the repository's flake8 forbids out())."""
    (stream or sys.stdout).write(msg + "\n")


def field(value: int, lo: int, width: int) -> int:
    return (value >> lo) & ((1 << width) - 1)


class Registers:
    """32-bit PS registers, from /dev/mem or from a saved dump ({"0xADDR": "0xVALUE"})."""

    def __init__(self, dump: dict[str, str] | None = None):
        self.dump = None if dump is None else {int(k, 16): int(v, 16) for k, v in dump.items()}
        self.read_log: dict[int, int] = {}
        self.fd = -1
        self.pages: dict[int, mmap.mmap] = {}

    def close(self) -> None:
        for m in self.pages.values():
            m.close()
        self.pages.clear()
        if self.fd >= 0:
            os.close(self.fd)
            self.fd = -1

    def read(self, addr: int) -> int:
        if self.dump is not None:
            if addr not in self.dump:
                raise KeyError(f"register {addr:#010x} not in the dump")
            value = self.dump[addr]
        else:
            if self.fd < 0:
                self.fd = os.open("/dev/mem", os.O_RDONLY | os.O_SYNC)
            page = addr & ~(mmap.PAGESIZE - 1)
            if page not in self.pages:
                self.pages[page] = mmap.mmap(self.fd, mmap.PAGESIZE, mmap.MAP_SHARED, mmap.PROT_READ, offset=page)
            off = addr - page
            value = int.from_bytes(self.pages[page][off:off + 4], "little")
        self.read_log[addr] = value
        return value

    def saved(self) -> dict[str, str]:
        return {f"{a:#010x}": f"{v:#010x}" for a, v in sorted(self.read_log.items())}


def hwh_ps_parameters(path: str) -> dict[str, str]:
    """The PS block's parameters from a .hwh (the zynq_ultra_ps_e module)."""
    root = ET.parse(path).getroot()
    for mod in root.iter("MODULE"):
        if mod.get("MODTYPE") == "zynq_ultra_ps_e":
            return {p.get("NAME", ""): p.get("VALUE", "") for p in mod.iter("PARAMETER")}
    raise ValueError(f"{path}: no zynq_ultra_ps_e module")


@dataclass
class Report:
    failures: int = 0
    checks: int = 0

    def ok(self, msg: str) -> None:
        self.checks += 1
        out(f"ok    {msg}")

    def fail(self, msg: str) -> None:
        self.checks += 1
        self.failures += 1
        out(f"FAIL  {msg}")

    def note(self, msg: str) -> None:
        out(f"note  {msg}")


def check_clocks(p: dict[str, str], regs: Registers, rep: Report) -> None:
    ref = float(p.get("PSU__PSS_REF_CLK__FREQMHZ", "33.333333"))
    for i, addr in enumerate(PL_REF_CTRL):
        k = f"PSU__CRL_APB__PL{i}_REF_CTRL"
        enabled = p.get(f"PSU__FPGA_PL{i}_ENABLE") == "1"
        v = regs.read(addr)
        sel, d0, d1, on = field(v, 0, 3), field(v, 8, 6), field(v, 16, 6), field(v, 24, 1)
        src_name, pll_addr = PLL_CTRL.get(sel, (f"SRCSEL {sel}", None))
        mhz = None
        why = "divisor 0" if not (d0 and d1) else "no source PLL"
        if pll_addr is not None and d0 and d1:
            pll = regs.read(pll_addr)
            if field(pll, 0, 1) or field(pll, 3, 1):
                why = f"{src_name} {'in reset' if field(pll, 0, 1) else 'bypassed'}"
            elif field(pll, 20, 3) != 0:
                why = f"{src_name} not on PS_REF_CLK"
            else:
                mhz = ref * field(pll, 8, 7) / (2 if field(pll, 16, 1) else 1) / (d0 * d1)
        have = f"{src_name} / {d0} / {d1} = {'?' if mhz is None else f'{mhz:.3f}'} MHz, {'on' if on else 'off'}"
        want_src = p.get(f"{k}__SRCSEL", "?")
        want_d = (int(p.get(f"{k}__DIVISOR0", "0")), int(p.get(f"{k}__DIVISOR1", "0")))
        want_mhz = float(p.get(f"{k}__ACT_FREQMHZ", "0"))
        want = f"{want_src} / {want_d[0]} / {want_d[1]} = {want_mhz:.3f} MHz"
        if not enabled:
            rep.note(f"pl_clk{i}: not used by the design; board has {have}")
            continue
        problems = []
        if not on:
            problems.append("clock off")
        if src_name != want_src:
            problems.append("source PLL differs")
        if (d0, d1) != want_d:
            problems.append("divisors differ")
        if mhz is None:
            problems.append(f"frequency unknown ({why})")
        elif abs(mhz - want_mhz) > FREQ_TOLERANCE * want_mhz:
            problems.append("frequency differs")
        msg = f"pl_clk{i}: board {have}; .hwh {want}"
        if problems:
            rep.fail(f"{msg} ({', '.join(problems)})")
        else:
            rep.ok(msg)


def check_widths(p: dict[str, str], regs: Registers, rep: Report) -> None:
    for i, base in AFIFM.items():
        used = p.get(f"PSU__USE__S_AXI_GP{i}") == "1"
        want = p.get(f"C_SAXIGP{i}_DATA_WIDTH")
        rd = AFIFM_WIDTH.get(field(regs.read(base), 0, 2))
        wr = AFIFM_WIDTH.get(field(regs.read(base + 0x14), 0, 2))
        msg = f"{SAXI_NAME[i]}: board read {rd} / write {wr} bit; .hwh {want} bit"
        match = want is not None and str(rd) == want and str(wr) == want
        if not used:
            rep.note(f"{msg}, port not used{'' if match else ' (differs)'}")
        elif match:
            rep.ok(msg)
        else:
            rep.fail(f"{msg} (a wrong HP width corrupts data silently)")
    for i, (addr, lo) in MAXI.items():
        used = p.get(f"PSU__USE__M_AXI_GP{i}") == "1"
        want = p.get(f"C_MAXIGP{i}_DATA_WIDTH")
        have = MAXI_WIDTH.get(field(regs.read(addr), lo, 2))
        msg = f"{MAXI_NAME[i]}: board {have} bit; .hwh {want} bit"
        if not used:
            rep.note(f"{msg}, port not used{'' if str(have) == want else ' (differs)'}")
        elif str(have) == want:
            rep.ok(msg)
        else:
            rep.fail(msg)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("hwh", help="the .hwh of the design that should be loaded")
    ap.add_argument("--regs", help="check this saved register dump instead of /dev/mem")
    ap.add_argument("--dump", help="write the registers that were read to this JSON file")
    args = ap.parse_args(argv)

    regs = None
    rep = Report()
    try:
        params = hwh_ps_parameters(args.hwh)
        dump = None
        if args.regs:
            with open(args.regs) as fh:
                dump = json.load(fh)
        regs = Registers(dump)
        out(f"ps_check: {args.hwh} against {'dump ' + args.regs if args.regs else '/dev/mem'}")
        check_clocks(params, regs, rep)
        check_widths(params, regs, rep)
    except (OSError, ValueError, KeyError, ET.ParseError) as e:
        out(f"ps_check: error: {e}", sys.stderr)
        return 2
    finally:
        # Write the dump even after a read error: the registers read so far are what a failure
        # on the board needs for debugging.
        if regs is not None:
            regs.close()
            if args.dump:
                with open(args.dump, "w") as fh:
                    json.dump(regs.saved(), fh, indent=1)
                    fh.write("\n")
    if rep.failures:
        out(f"ps_check: FAIL, {rep.failures} of {rep.checks} checks")
        return 1
    out(f"ps_check: PASS, {rep.checks} checks")
    return 0


if __name__ == "__main__":
    sys.exit(main())
