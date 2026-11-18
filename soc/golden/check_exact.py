#!/usr/bin/env python3
"""Check the exact golden model (gemv_exact.c) against arbitrary-precision arithmetic (#104).

Reads the case file written by `test_gemv_exact --cases FILE`: magic SOCEXCT1, then per case
(fmt, cols, result bits) as three little-endian uint32, the weight record and the Q8_0 activation record.
Each case's dot product is recomputed with Python fractions straight from the record bytes (FP16 scales
decoded by struct, Q4_0 nibbles unpacked here), rounded once to binary32 with round to nearest even, and
the bits must equal the C result. Independent of the C code: no shared helper, no float arithmetic.
"""

import struct
import logging
import sys
from fractions import Fraction

log = logging.getLogger("check_exact")

BLOCK = 32
FMT_Q4_0, FMT_Q8_0 = 2, 8


def scale_bytes(cols: int) -> int:
    return -(-(2 * (cols // BLOCK)) // 16) * 16


def fp16(raw: bytes, off: int) -> Fraction:
    """FP16 bits to an exact fraction (finite values only)."""
    h = raw[off] | raw[off + 1] << 8
    sign, exp, man = h >> 15, (h >> 10) & 0x1F, h & 0x3FF
    if exp == 31:
        raise ValueError("Inf/NaN scale in a finite case")
    v = Fraction(man, 1 << 24) if exp == 0 else Fraction(1024 + man, 1 << 10) * Fraction(2) ** (exp - 15)
    return -v if sign else v


def to_f32_bits(x: Fraction) -> int:
    """Round an exact value to binary32, nearest even. Results here are normal and finite."""
    if x == 0:
        return 0
    sign = 1 if x < 0 else 0
    m = abs(x)
    e = m.numerator.bit_length() - m.denominator.bit_length()
    if Fraction(2) ** e > m:
        e -= 1
    # m in [2^e, 2^(e+1)): 24 significant bits -> integer q = m * 2^(23 - e), rounded
    scaled = m * Fraction(2) ** (23 - e)
    q, rem = divmod(scaled.numerator, scaled.denominator)
    twice = 2 * rem
    if twice > scaled.denominator or (twice == scaled.denominator and q & 1):
        q += 1
    if q == 1 << 24:
        q >>= 1
        e += 1
    if not -126 <= e <= 127:
        raise ValueError(f"exponent {e} outside binary32's normal range")
    return sign << 31 | (e + 127) << 23 | (q - (1 << 23))


def exact(fmt: int, cols: int, w: bytes, a: bytes) -> Fraction:
    sb, total = scale_bytes(cols), Fraction(0)
    for b in range(cols // BLOCK):
        av = struct.unpack_from("<32b", a, sb + BLOCK * b)
        if fmt == FMT_Q8_0:
            wv = list(struct.unpack_from("<32b", w, sb + BLOCK * b))
        else:
            qs = w[sb + 16 * b : sb + 16 * (b + 1)]
            wv = [(qs[j] & 0x0F) - 8 for j in range(16)] + [(qs[j] >> 4) - 8 for j in range(16)]
        dot = sum(x * y for x, y in zip(wv, av))
        total += dot * fp16(w, 2 * b) * fp16(a, 2 * b)
    return total


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if len(sys.argv) != 2:
        log.info("usage: check_exact.py CASE_FILE")
        return 2
    data = open(sys.argv[1], "rb").read()
    if data[:8] != b"SOCEXCT1":
        log.error(f"FAIL {sys.argv[1]}: not a case file")
        return 1
    off, n, bad, by_fmt = 8, 0, 0, {FMT_Q8_0: 0, FMT_Q4_0: 0}
    while off < len(data):
        fmt, cols, bits = struct.unpack_from("<3I", data, off)
        off += 12
        wlen = scale_bytes(cols) + (cols if fmt == FMT_Q8_0 else cols // 2)
        alen = scale_bytes(cols) + cols
        w, a = data[off : off + wlen], data[off + wlen : off + wlen + alen]
        off += wlen + alen
        want = to_f32_bits(exact(fmt, cols, w, a))
        n += 1
        by_fmt[fmt] += 1
        if want != bits:
            bad += 1
            if bad <= 10:
                log.error(f"FAIL case {n}: fmt {fmt}, {cols} cols: C gives 0x{bits:08x}, exact rounding gives 0x{want:08x}")
    log.info(f"arbitrary precision: {n} cases (Q8_0 {by_fmt[FMT_Q8_0]}, Q4_0 {by_fmt[FMT_Q4_0]}), {bad} differ")
    log.info(f"RESULT: {'FAIL' if bad or not n else 'PASS'}")
    return 1 if bad or not n else 0


if __name__ == "__main__":
    sys.exit(main())
