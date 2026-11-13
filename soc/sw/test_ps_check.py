#!/usr/bin/env python3
"""Host tests for ps_check.py (#8), with the committed hls_macc.hwh and synthetic register dumps.

    python3 soc/sw/test_ps_check.py
"""

import contextlib
import io
import json
import os
import re
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ps_check  # noqa: E402

HWH = os.path.join(HERE, "..", "overlay", "hls_macc.hwh")


def pl_ref(div0: int, div1: int, src: int = 0, on: bool = True) -> int:
    return (1 << 24 if on else 0) | div1 << 16 | div0 << 8 | src


def board_regs(**over: int) -> dict[int, int]:
    """Registers as PYNQ leaves them after loading hls_macc: PL0 100 MHz, every port 128 bit."""
    regs = {
        ps_check.CRL_APB + 0x20: 45 << 8,               # IOPLL: 33.333 * 45 = 1500 MHz
        ps_check.CRL_APB + 0x30: 45 << 8,               # RPLL
        ps_check.CRF_APB + 0x2C: 64 << 8,               # DPLL
        ps_check.PL_REF_CTRL[0]: pl_ref(15, 1),
        ps_check.PL_REF_CTRL[1]: pl_ref(15, 1),
        ps_check.PL_REF_CTRL[2]: pl_ref(15, 1),
        ps_check.PL_REF_CTRL[3]: pl_ref(15, 1),
        0xFD615000: 2 << 8 | 2 << 10,                   # M_AXI_HPM0/1_FPD 128 bit
        0xFF419000: 0 << 8,                             # M_AXI_HPM0_LPD 32 bit
    }
    for base in ps_check.AFIFM.values():
        regs[base] = 0                                  # 128 bit
        regs[base + 0x14] = 0
    for k, v in over.items():
        regs[int(k[1:], 16)] = v
    return regs


def hwh_variant(tmp: str, **params: str) -> str:
    """A copy of hls_macc.hwh with some PS parameters changed."""
    with open(HWH) as fh:
        text = fh.read()
    for name, value in params.items():
        text, n = re.subn(rf'(NAME="{name}" VALUE=")[^"]*"', rf'\g<1>{value}"', text)
        assert n, name
    path = os.path.join(tmp, "variant.hwh")
    with open(path, "w") as fh:
        fh.write(text)
    return path


class PsCheckTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.mkdtemp()

    def run_check(self, hwh: str, regs: dict[int, int], *extra: str) -> tuple[int, str]:
        dump = os.path.join(self.tmp, "regs.json")
        with open(dump, "w") as fh:
            json.dump({f"{a:#010x}": f"{v:#010x}" for a, v in regs.items()}, fh)
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            rc = ps_check.main([hwh, "--regs", dump, *extra])
        return rc, out.getvalue()

    def test_matching_board_passes(self) -> None:
        rc, out = self.run_check(HWH, board_regs())
        self.assertEqual(rc, 0, out)
        self.assertIn("ok    pl_clk0: board IOPLL / 15 / 1 = 100.000 MHz, on", out)
        self.assertIn("ps_check: PASS", out)

    def test_wrong_pl_clock_fails(self) -> None:
        regs = board_regs(**{f"x{ps_check.PL_REF_CTRL[0]:x}": pl_ref(8, 1)})  # 187.5 MHz
        rc, out = self.run_check(HWH, regs)
        self.assertEqual(rc, 1, out)
        self.assertRegex(out, r"FAIL  pl_clk0: .*187\.500 MHz.*divisors differ, frequency differs")

    def test_design_at_187_against_100_mhz_board_fails(self) -> None:
        hwh = hwh_variant(self.tmp, PSU__CRL_APB__PL0_REF_CTRL__DIVISOR0="8",
                          PSU__CRL_APB__PL0_REF_CTRL__ACT_FREQMHZ="187.500000")
        self.assertEqual(self.run_check(hwh, board_regs())[0], 1)
        regs = board_regs(**{f"x{ps_check.PL_REF_CTRL[0]:x}": pl_ref(8, 1)})
        self.assertEqual(self.run_check(hwh, regs)[0], 0)

    def test_wrong_source_pll_fails(self) -> None:
        regs = board_regs(**{f"x{ps_check.PL_REF_CTRL[0]:x}": pl_ref(15, 1, src=2)})  # RPLL
        rc, out = self.run_check(HWH, regs)
        self.assertEqual(rc, 1, out)
        self.assertIn("source PLL differs", out)

    def test_clock_off_fails(self) -> None:
        regs = board_regs(**{f"x{ps_check.PL_REF_CTRL[0]:x}": pl_ref(15, 1, on=False)})
        rc, out = self.run_check(HWH, regs)
        self.assertEqual(rc, 1, out)
        self.assertIn("clock off", out)

    def test_hp0_width_mismatch_fails(self) -> None:
        """The deliberate mismatch of #8: the design uses HP0 at 128 bit, the board has 64."""
        hwh = hwh_variant(self.tmp, PSU__USE__S_AXI_GP2="1")
        rc, out = self.run_check(hwh, board_regs())
        self.assertEqual(rc, 0, out)
        self.assertIn("ok    S_AXI_HP0_FPD: board read 128 / write 128 bit", out)
        hp0 = ps_check.AFIFM[2]
        rc, out = self.run_check(hwh, board_regs(**{f"x{hp0:x}": 1}))       # read side 64 bit
        self.assertEqual(rc, 1, out)
        self.assertIn("FAIL  S_AXI_HP0_FPD: board read 64 / write 128 bit; .hwh 128 bit", out)
        rc, out = self.run_check(hwh, board_regs(**{f"x{hp0 + 0x14:x}": 2}))  # write side 32 bit
        self.assertEqual(rc, 1, out)

    def test_design_at_64_bit_against_128_bit_board_fails(self) -> None:
        hwh = hwh_variant(self.tmp, PSU__USE__S_AXI_GP2="1", C_SAXIGP2_DATA_WIDTH="64")
        self.assertEqual(self.run_check(hwh, board_regs())[0], 1)
        hp0 = ps_check.AFIFM[2]
        self.assertEqual(self.run_check(hwh, board_regs(**{f"x{hp0:x}": 1, f"x{hp0 + 0x14:x}": 1}))[0], 0)

    def test_unused_port_or_clock_is_a_note(self) -> None:
        regs = board_regs(**{f"x{ps_check.AFIFM[3]:x}": 2,
                             f"x{ps_check.PL_REF_CTRL[1]:x}": pl_ref(3, 1, on=False)})
        rc, out = self.run_check(HWH, regs)
        self.assertEqual(rc, 0, out)
        self.assertIn("note  S_AXI_HP1_FPD: board read 32 / write 128 bit; .hwh 128 bit, port not used (differs)", out)
        self.assertIn("note  pl_clk1: not used by the design", out)

    def test_wrong_master_width_fails(self) -> None:
        rc, out = self.run_check(HWH, board_regs(x0fd615000=1 << 8 | 2 << 10))  # HPM0 FPD 64 bit
        self.assertEqual(rc, 1, out)
        self.assertIn("FAIL  M_AXI_HPM0_FPD: board 64 bit; .hwh 128 bit", out)

    def test_bypassed_or_reset_pll_fails(self) -> None:
        """A PLL in bypass or reset still reads its programmed FBDIV; the check must not trust it."""
        iopll = ps_check.CRL_APB + 0x20
        for bit, word in ((3, "bypassed"), (0, "in reset")):
            rc, out = self.run_check(HWH, board_regs(**{f"x{iopll:x}": 45 << 8 | 1 << bit}))
            self.assertEqual(rc, 1, out)
            self.assertIn(f"frequency unknown (IOPLL {word})", out)

    def test_partial_dump_written_on_error(self) -> None:
        regs = board_regs()
        del regs[ps_check.AFIFM[0]]                        # read after all the clock registers
        saved = os.path.join(self.tmp, "partial.json")
        rc, out = self.run_check(HWH, regs, "--dump", saved)
        self.assertEqual(rc, 2, out)
        with open(saved) as fh:
            partial = json.load(fh)
        self.assertIn(f"{ps_check.PL_REF_CTRL[0]:#010x}", partial)
        self.assertNotIn(f"{ps_check.AFIFM[0]:#010x}", partial)

    def test_missing_register_is_a_usage_error(self) -> None:
        regs = board_regs()
        del regs[ps_check.CRL_APB + 0x20]
        rc, out = self.run_check(HWH, regs)
        self.assertEqual(rc, 2, out)
        self.assertIn("not in the dump", out)

    def test_dump_round_trip(self) -> None:
        saved = os.path.join(self.tmp, "saved.json")
        rc, _ = self.run_check(HWH, board_regs(), "--dump", saved)
        self.assertEqual(rc, 0)
        with open(saved) as fh:
            again = {int(k, 16): int(v, 16) for k, v in json.load(fh).items()}
        self.assertEqual(self.run_check(HWH, again)[0], 0)

    def test_not_a_ps_hwh(self) -> None:
        bad = os.path.join(self.tmp, "bad.hwh")
        with open(bad, "w") as fh:
            fh.write("<EDKSYSTEM><MODULES/></EDKSYSTEM>")
        self.assertEqual(self.run_check(bad, board_regs())[0], 2)


if __name__ == "__main__":
    unittest.main()
