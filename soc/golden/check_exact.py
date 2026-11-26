#!/usr/bin/env python3
"""Check the exact golden model (gemv_exact.c) against arbitrary-precision arithmetic (#104).

Reads the case file written by `test_gemv_exact --cases FILE`: magic SOCEXCT1, then per case
(fmt, cols, result bits) as three little-endian uint32, the weight record and the activation record. fmt
holds the weight format in bits 7:0 and the activation format in bits 15:8 (0 Q8_0, 1 A16: int8 block
exponents padded to 16 bytes, then int16 values; element = value x 2^exponent).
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
ACT_Q8_0, ACT_A16 = 0, 1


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


def exp_bytes(cols: int) -> int:
    return -(-(cols // BLOCK) // 16) * 16


def exact(fmt: int, act: int, cols: int, w: bytes, a: bytes) -> Fraction:
    sb, total = scale_bytes(cols), Fraction(0)
    for b in range(cols // BLOCK):
        if act == ACT_A16:
            av = struct.unpack_from("<32h", a, exp_bytes(cols) + 2 * BLOCK * b)
            e = struct.unpack_from("<b", a, b)[0]
            if not -32 <= e <= 8:
                raise ValueError("A16 exponent outside the range in a finite case")
            ascale = Fraction(2) ** e
        else:
            av = struct.unpack_from("<32b", a, sb + BLOCK * b)
            ascale = fp16(a, 2 * b)
        if fmt == FMT_Q8_0:
            wv = list(struct.unpack_from("<32b", w, sb + BLOCK * b))
        else:
            qs = w[sb + 16 * b : sb + 16 * (b + 1)]
            wv = [(qs[j] & 0x0F) - 8 for j in range(16)] + [(qs[j] >> 4) - 8 for j in range(16)]
        dot = sum(x * y for x, y in zip(wv, av))
        total += dot * fp16(w, 2 * b) * ascale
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
    off, n, bad, by_fmt = 8, 0, 0, {}
    while off < len(data):
        word, cols, bits = struct.unpack_from("<3I", data, off)
        fmt, act = word & 0xFF, (word >> 8) & 0xFF
        off += 12
        wlen = scale_bytes(cols) + (cols if fmt == FMT_Q8_0 else cols // 2)
        alen = exp_bytes(cols) + 2 * cols if act == ACT_A16 else scale_bytes(cols) + cols
        w, a = data[off : off + wlen], data[off + wlen : off + wlen + alen]
        off += wlen + alen
        want = to_f32_bits(exact(fmt, act, cols, w, a))
        n += 1
        key = f"{'Q8_0' if fmt == FMT_Q8_0 else 'Q4_0'} x {'A16' if act == ACT_A16 else 'Q8_0'}"
        by_fmt[key] = by_fmt.get(key, 0) + 1
        if want != bits:
            bad += 1
            if bad <= 10:
                log.error(f"FAIL case {n}: {key}, {cols} cols: C gives 0x{bits:08x}, exact rounding gives 0x{want:08x}")
    counts = ", ".join(f"{k} {v}" for k, v in sorted(by_fmt.items()))
    log.info(f"arbitrary precision: {n} cases ({counts}), {bad} differ")
    log.info(f"RESULT: {'FAIL' if bad or not n else 'PASS'}")
    return 1 if bad or not n else 0


if __name__ == "__main__":
    sys.exit(main())
