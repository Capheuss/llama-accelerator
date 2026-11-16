#!/usr/bin/env python3
"""Write GEMV test vectors from real Q8_0 tensors of a GGUF model.

One file per tensor: a soc_gemv_vec_header, sampled weight rows in the accelerator record
layout (soc/docs/INTERFACE.md section 3), and one quantized activation record. Activations
follow the model's own data path for one token: RMS-normed token embedding times the layer's
norm weight, and for FFN-down inputs the real SwiGLU (or GELU) output of that layer.
Pure Python apart from gguf-py, so the lint type check needs no numpy.
"""

from __future__ import annotations

import argparse
import logging
import math
import operator
import random
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "gguf-py"))
from gguf import GGMLQuantizationType, GGUFReader  # noqa: E402

BLOCK = 32
QBYTES = 34
ALIGN = 16
MAX_COLS = 5120
MAGIC = b"SOCGEMV1"
NORM_OF = {
    "attn_q": "attn_norm", "attn_k": "attn_norm", "attn_v": "attn_norm", "attn_qkv": "attn_norm",
    "attn_output": "attn_norm", "ffn_gate": "ffn_norm", "ffn_up": "ffn_norm", "ffn_down": "ffn_norm",
}

log = logging.getLogger("dump_vectors")


def f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]


def scale_bytes(cols: int) -> int:
    return -(-(2 * (cols // BLOCK)) // ALIGN) * ALIGN


def record(row: bytes, cols: int) -> bytes:
    """One ggml Q8_0 row (nb x 34 bytes) -> one record: scales, zero pad, values."""
    nb = cols // BLOCK
    scales = b"".join(row[QBYTES * b : QBYTES * b + 2] for b in range(nb))
    values = b"".join(row[QBYTES * b + 2 : QBYTES * (b + 1)] for b in range(nb))
    return scales.ljust(scale_bytes(cols), b"\0") + values


def dequant(row: bytes, cols: int) -> list[float]:
    out: list[float] = []
    for b in range(cols // BLOCK):
        d = struct.unpack_from("<e", row, QBYTES * b)[0]
        out.extend(d * q for q in struct.unpack_from("<32b", row, QBYTES * b + 2))
    return out


def quantize(x: list[float]) -> bytes:
    """ggml quantize_row_q8_0_ref steps (d = amax/127 in FP32, q = roundf(x/d), d stored as FP16), as a record."""
    blocks = []
    for b in range(len(x) // BLOCK):
        xb = [f32(v) for v in x[BLOCK * b : BLOCK * (b + 1)]]
        d = f32(max(abs(v) for v in xb) / 127.0)
        inv = f32(1.0 / d) if d else 0.0
        q = [int(math.copysign(math.floor(abs(f32(v * inv)) + 0.5), v)) for v in xb]
        blocks.append(struct.pack("<e", d) + struct.pack("<32b", *q))
    return record(b"".join(blocks), len(x))


def rms_norm(x: list[float]) -> list[float]:
    s = 1.0 / math.sqrt(sum(v * v for v in x) / len(x) + 1e-6)
    return [v * s for v in x]


class Model:
    def __init__(self, path: Path) -> None:
        self.tensors = {t.name: t for t in GGUFReader(path).tensors}

    def is_q8_0_2d(self, name: str) -> bool:
        t = self.tensors.get(name)
        return t is not None and t.tensor_type == GGMLQuantizationType.Q8_0 and len(t.shape) == 2

    def shape(self, name: str) -> tuple[int, int]:
        t = self.tensors[name]
        return int(t.shape[1]), int(t.shape[0])  # rows, cols

    def row(self, name: str, r: int) -> bytes:
        cols = self.shape(name)[1]
        n = cols // BLOCK * QBYTES
        return bytes(self.tensors[name].data[r].tobytes()[:n]) if self.tensors[name].data.ndim == 2 else \
            bytes(self.tensors[name].data.tobytes()[r * n : (r + 1) * n])

    def f32_vec(self, name: str) -> list[float] | None:
        t = self.tensors.get(name)
        if t is None or t.tensor_type != GGMLQuantizationType.F32:
            return None
        raw = t.data.tobytes()
        return list(struct.unpack(f"<{len(raw) // 4}f", raw))

    def matvec(self, name: str, x: list[float]) -> list[float] | None:
        if not self.is_q8_0_2d(name):
            return None
        rows, cols = self.shape(name)
        y = [sum(map(operator.mul, dequant(self.row(name, r), cols), x)) for r in range(rows)]
        bias = self.f32_vec(name.replace(".weight", ".bias"))
        return [a + b for a, b in zip(y, bias)] if bias is not None and len(bias) == rows else y


def activation_key(name: str) -> tuple[str, str]:
    """Tensors with the same key share their input: (block, norm) or (block, "ffn_down")."""
    blk = ".".join(name.split(".")[:2]) if name.startswith("blk.") else ""
    kind = name.split(".")[-2] if blk else "output"
    return blk, "ffn_down" if kind == "ffn_down" else NORM_OF.get(kind, "output_norm")


def activation(model: Model, name: str, token: int) -> tuple[list[float], str]:
    e = rms_norm(dequant(model.row("token_embd.weight", token), model.shape("token_embd.weight")[1]))
    blk = ".".join(name.split(".")[:2]) if name.startswith("blk.") else ""
    kind = name.split(".")[-2] if blk else "output"
    norm = NORM_OF.get(kind, "output_norm")
    nw = model.f32_vec(f"{blk}.{norm}.weight" if blk else "output_norm.weight")
    x = [a * b for a, b in zip(e, nw)] if nw is not None and len(nw) == len(e) else e
    if kind != "ffn_down":
        return x, f"tok{token} rmsnorm(embd)*{norm}"
    up = model.matvec(f"{blk}.ffn_up.weight", x)
    gate = model.matvec(f"{blk}.ffn_gate.weight", x)
    if up is None:
        raise SystemExit(f"no Q8_0 ffn_up for {name}")
    if gate is not None:
        return [g / (1.0 + math.exp(-g)) * u for g, u in zip(gate, up)], f"tok{token} swiglu"
    return [0.5 * u * (1.0 + math.tanh(0.7978845608 * (u + 0.044715 * u ** 3))) for u in up], f"tok{token} gelu"


def pick_rows(n: int, count: int, seed: int) -> list[int]:
    if count <= 0 or count >= n:
        return list(range(n))
    head = list(range(min(16, count)))
    rest = random.Random(seed).sample(range(len(head), n), count - len(head))
    return head + sorted(rest)


def default_tensors(model: Model) -> list[str]:
    blocks = sorted({int(n.split(".")[1]) for n in model.tensors if n.startswith("blk.")})
    keep = (f"blk.{blocks[0]}.", f"blk.{blocks[-1]}.") if blocks else ()
    names = [n for n in model.tensors if n.startswith(keep) or n == "output.weight"]
    return [n for n in names if model.is_q8_0_2d(n) and model.shape(n)[1] <= MAX_COLS]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("gguf", type=Path)
    ap.add_argument("--out", type=Path, required=True, help="output directory (not in the repository)")
    ap.add_argument("--tensor", action="append", help="tensor name; default: first and last block, and output.weight")
    ap.add_argument("--rows", type=int, default=64, help="rows per tensor: the first 16 plus random ones; 0 = all")
    ap.add_argument("--token", type=int, default=9707, help="token id for the activation")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    # Checked before any file is opened: struct.pack("<4I") needs 0 <= value < 2^32.
    if not 0 <= args.seed < 2**32:
        raise SystemExit(f"--seed must be in 0 .. 2^32-1, got {args.seed}")
    if not 0 <= args.rows < 2**32:
        raise SystemExit(f"--rows must be in 0 .. 2^32-1, got {args.rows}")

    model = Model(args.gguf)
    if not model.is_q8_0_2d("token_embd.weight"):
        raise SystemExit("model has no Q8_0 token_embd.weight")
    token = args.token % model.shape("token_embd.weight")[0]
    args.out.mkdir(parents=True, exist_ok=True)
    # Tensors of one block that read the same input share one activation (the ffn_down one costs two matvecs).
    cache: dict[tuple[str, str], tuple[list[float], str]] = {}
    for name in args.tensor or default_tensors(model):
        if not model.is_q8_0_2d(name):
            raise SystemExit(f"{name}: not a 2D Q8_0 tensor")
        rows, cols = model.shape(name)
        sel = pick_rows(rows, args.rows, args.seed)
        key = activation_key(name)
        if key not in cache:
            cache[key] = activation(model, name, token)
        x, src = cache[key]
        # Encode first, then cut: a non-ASCII name can take more bytes than characters. 63 bytes keep a NUL;
        # errors="ignore" drops a multi-byte character the cut splits.
        label = f"{args.gguf.stem}:{name}".encode()[:63].decode(errors="ignore").encode()
        path = args.out / f"{args.gguf.stem}.{name}.bin"
        # Written under a temporary name and renamed when complete, so a failure leaves no truncated file
        # for the next make check.
        tmp = path.with_name(path.name + ".tmp")
        with open(tmp, "wb") as f:
            f.write(MAGIC + struct.pack("<4I", len(sel), cols, args.seed, 0) + label.ljust(64, b"\0"))
            for r in sel:
                f.write(record(model.row(name, r), cols))
            f.write(quantize(x))
        tmp.replace(path)
        log.info("%s: %d of %d rows x %d cols, activation %s -> %s", name, len(sel), rows, cols, src, path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
