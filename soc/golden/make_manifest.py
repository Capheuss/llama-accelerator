#!/usr/bin/env python3
"""Manifest of the #104 golden vectors: every file, its shape and SHA-256, the models and the prompts.

    make_manifest.py VECTOR_DIR OUT.json

VECTOR_DIR is capture_vectors' output tree: <model>/<prompt>/{pp,dec0}/<weight>.bin and .../ref/*.f32,
with prompts/ and each run's run.txt. Paths in the manifest are relative to VECTOR_DIR.
"""

import hashlib
import json
import logging
import struct
import sys
from pathlib import Path

log = logging.getLogger("make_manifest")

FMT = {2: "Q4_0", 8: "Q8_0"}


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_info(p: Path) -> dict:
    out = {}
    for line in p.read_text().splitlines():
        k, _, v = line.partition(" ")
        out[k] = v
    return out


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if len(sys.argv) != 3:
        log.info(__doc__)
        return 2
    root, out = Path(sys.argv[1]), Path(sys.argv[2])
    man = {"format": "soc/golden/gemv_exact.h (SOCGEMV2); ref tensors raw little-endian F32, ggml order",
           "prompts": {}, "models": {}, "runs": []}
    for p in sorted((root / "prompts").glob("*.txt")):
        man["prompts"][p.stem] = {"file": str(p.relative_to(root)), "sha256": sha256(p), "text": p.read_text()}
    for run_txt in sorted(root.glob("*/*/run.txt")):
        run_dir = run_txt.parent
        info = run_info(run_txt)
        model = Path(info["model"])
        if model.name not in man["models"] and model.exists():
            man["models"][model.name] = {"sha256": sha256(model), "bytes": model.stat().st_size}
        run = {"model": model.name, "prompt": run_dir.name, "dir": str(run_dir.relative_to(root)),
               "prompt_tokens": int(info["prompt_tokens"]), "generated": info.get("generated", ""),
               "checks": {k: int(v) for k, v in info.items() if k.startswith(("activation_", "model_mul_mat"))},
               "phases": {}}
        for phase in sorted(d for d in run_dir.iterdir() if d.is_dir()):
            gemv = []
            for b in sorted(phase.glob("*.bin")):
                with open(b, "rb") as f:
                    magic, fmt, rows, cols, vecs, _row_first, _res = struct.unpack("<8s6I", f.read(32))
                assert magic == b"SOCGEMV2", b
                gemv.append({"file": str(b.relative_to(root)), "tensor": b.stem, "fmt": FMT[fmt], "rows": rows,
                             "cols": cols, "vecs": vecs, "sha256": sha256(b)})
            refs = []
            shapes = phase / "ref" / "shapes.txt"
            if shapes.exists():
                for line in shapes.read_text().splitlines():
                    name, *ne = line.split()
                    f32 = phase / "ref" / f"{name}.f32"
                    refs.append({"file": str(f32.relative_to(root)), "name": name, "ne": [int(x) for x in ne],
                                 "sha256": sha256(f32)})
            run["phases"][phase.name] = {"gemv": gemv, "ref": refs}
        man["runs"].append(run)
    out.write_text(json.dumps(man, indent=1) + "\n")
    n_g = sum(len(p["gemv"]) for r in man["runs"] for p in r["phases"].values())
    n_r = sum(len(p["ref"]) for r in man["runs"] for p in r["phases"].values())
    log.info(f"{out}: {len(man['runs'])} runs, {n_g} GEMV files, {n_r} reference tensors")
    return 0


if __name__ == "__main__":
    sys.exit(main())
