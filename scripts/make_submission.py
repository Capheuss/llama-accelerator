#!/usr/bin/env python3
"""Write your submission.json with correct checksum hashes.

    python make_submission.py --bit your_design.bit \
        --model-url https://huggingface.co/org/repo/resolve/main/your_model.gguf

The .hwh defaults to the file beside the .bit with the same basename. The model
is downloaded once to compute its sha256; pass --model-sha256 to skip that if
you already know the hash.

After rebuilding your bitstream, rerun this script with no arguments to rehash
the files already named in submission.json.

Team 2 addition (not in the course copy): the optional "kernel" block. Name a
kernel module and its device tree overlay with --ko and --dtbo (both, together);
a rerun keeps and rehashes them, and --no-kernel removes the block.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
from pathlib import Path


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while block := fh.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def sha256_url(url: str) -> str:
    """Stream the download through the hash without keeping it in memory."""
    h = hashlib.sha256()
    total = 0
    print(f"downloading {url} to hash it")
    req = urllib.request.Request(url, headers={"User-Agent": "make_submission"})
    with urllib.request.urlopen(req) as resp:
        while chunk := resp.read(1 << 20):
            h.update(chunk)
            total += len(chunk)
            print(f"  {total / 1e6:.0f} MB", end="\r", flush=True)
    print(f"  {total / 1e6:.0f} MB done")
    return h.hexdigest()


def rel(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        sys.exit(f"error: {path} is outside the repository root {root}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--bit", type=Path, help="the Vivado .bit")
    ap.add_argument("--hwh", type=Path, help="defaults to <bit basename>.hwh")
    ap.add_argument("--model-url")
    ap.add_argument("--model-sha256", help="skip the download if you know the hash")
    ap.add_argument("--ko", type=Path, help="kernel module the grader insmods (with --dtbo)")
    ap.add_argument("--dtbo", type=Path, help="device tree overlay the grader applies (with --ko)")
    ap.add_argument("--no-kernel", action="store_true", help="remove the kernel block")
    args = ap.parse_args()

    root = args.root
    out = root / "submission.json"
    existing: dict = {}
    if out.exists():
        try:
            existing = json.loads(out.read_text())
        except json.JSONDecodeError:
            existing = {}
    old_bs = existing.get("bitstream") or {}
    old_m = existing.get("model") or {}
    old_k = existing.get("kernel") or {}

    # --- bitstream ----------------------------------------------------------
    bit_rel = rel(args.bit, root) if args.bit else old_bs.get("bitstream_path")
    if not bit_rel:
        sys.exit("error: --bit is required")
    bit = root / bit_rel
    if not bit.is_file() or bit.suffix != ".bit":
        sys.exit(f"error: no .bit file at {bit_rel}")

    if args.hwh:
        hwh_rel = rel(args.hwh, root)
    elif not args.bit and old_bs.get("hwh_path"):
        hwh_rel = old_bs["hwh_path"]
    else:
        hwh_rel = Path(bit_rel).with_suffix(".hwh").as_posix()
    hwh = root / hwh_rel
    if not hwh.is_file():
        sys.exit(f"error: no .hwh file at {hwh_rel}")
    if hwh.stem != bit.stem:
        sys.exit(f"error: the .bit and .hwh must share a basename "
                 f"({bit.name} vs {hwh.name})")

    # --- model --------------------------------------------------------------
    url = args.model_url or old_m.get("url")
    if not url:
        sys.exit("error: --model-url is required")
    if args.model_sha256:
        model_sha = args.model_sha256
    elif not args.model_url and old_m.get("sha256"):
        model_sha = old_m["sha256"]          # same URL as before: keep the hash
    else:
        model_sha = sha256_url(url)

    # --- kernel module and device tree overlay (optional) ----------------------
    kernel = None
    if bool(args.ko) != bool(args.dtbo):
        sys.exit("error: --ko and --dtbo go together")
    if args.no_kernel and args.ko:
        sys.exit("error: --no-kernel and --ko/--dtbo exclude each other")
    if args.ko:
        ko_rel, dtbo_rel = rel(args.ko, root), rel(args.dtbo, root)
    elif not args.no_kernel and (old_k.get("module_path") or old_k.get("devicetree_path")):
        missing = [k for k in ("module_path", "devicetree_path") if not old_k.get(k)]
        if missing:
            sys.exit(f"error: kernel block is incomplete: {', '.join(missing)} missing; "
                     "pass --ko and --dtbo, or --no-kernel")
        ko_rel, dtbo_rel = old_k["module_path"], old_k["devicetree_path"]
    else:
        ko_rel = dtbo_rel = ""
    if ko_rel:
        for r, suffix in ((ko_rel, ".ko"), (dtbo_rel, ".dtbo")):
            if not r.endswith(suffix):
                sys.exit(f"error: {r} must end in {suffix}")
            if not (root / r).is_file():
                sys.exit(f"error: no file at {r}")
        kernel = {
            "module_path": ko_rel,
            "module_sha256": sha256_file(root / ko_rel),
            "devicetree_path": dtbo_rel,
            "devicetree_sha256": sha256_file(root / dtbo_rel),
        }

    manifest: dict = {
        "schema_version": 1,
        "bitstream": {
            "bitstream_path": bit_rel,
            "bitstream_sha256": sha256_file(bit),
            "hwh_path": hwh_rel,
            "hwh_sha256": sha256_file(hwh),
        },
        "model": {
            "url": url,
            "sha256": model_sha,
        },
    }
    if kernel:
        manifest["kernel"] = kernel
    out.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
