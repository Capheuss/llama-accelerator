#!/usr/bin/env python3
"""Check that submission.json is ready to be graded.

    python3 scripts/check_submission.py [--root DIR]

Checks the rules in submission.schema.json (keys, patterns) and the things a
schema cannot: the .bit and .hwh exist, share a basename and match their
recorded hashes. The model is not downloaded. Exit code 0 means ready.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import sys
from pathlib import Path

log = logging.getLogger("check_submission")

SHA = re.compile(r"^[a-f0-9]{64}$")
MODEL_URL = re.compile(r"^https://[^?#]*/[A-Za-z0-9._-]+\.gguf([?#].*)?$")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while block := fh.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def check(root: Path) -> list[str]:
    path = root / "submission.json"
    if not path.is_file():
        return ["submission.json is missing"]
    try:
        doc = json.loads(path.read_text())
    except json.JSONDecodeError as e:
        return [f"submission.json is not valid JSON: {e}"]
    if not isinstance(doc, dict):
        return ["submission.json must be an object"]

    errors: list[str] = []

    def keys(obj: dict, name: str, wanted: set[str]) -> None:
        for k in sorted(wanted - obj.keys()):
            errors.append(f"{name}: missing key '{k}'")
        for k in sorted(obj.keys() - wanted):
            errors.append(f"{name}: unexpected key '{k}'")

    keys(doc, "top level", {"schema_version", "bitstream", "model"})
    if doc.get("schema_version") != 1:
        errors.append("schema_version must be 1")

    bs = doc.get("bitstream")
    if isinstance(bs, dict):
        keys(bs, "bitstream", {"bitstream_path", "bitstream_sha256", "hwh_path", "hwh_sha256"})
        stems = []
        for kind, suffix in (("bitstream", ".bit"), ("hwh", ".hwh")):
            rel = bs.get(f"{kind}_path")
            digest = bs.get(f"{kind}_sha256")
            if not isinstance(rel, str) or not rel.endswith(suffix):
                errors.append(f"{kind}_path must be a path ending in {suffix}")
                continue
            if not isinstance(digest, str) or not SHA.match(digest):
                errors.append(f"{kind}_sha256 must be 64 lowercase hex characters")
            file = root / rel
            if Path(rel).is_absolute() or ".." in Path(rel).parts:
                errors.append(f"{kind}_path must be relative to the repository root")
            elif not file.is_file():
                errors.append(f"{kind}_path: no file at {rel}")
            elif isinstance(digest, str) and sha256_file(file) != digest:
                errors.append(f"{kind}_sha256 does not match {rel}; rerun scripts/make_submission.py")
            stems.append(Path(rel).stem)
        if len(stems) == 2 and stems[0] != stems[1]:
            errors.append("the .bit and .hwh must share a basename")
    else:
        errors.append("bitstream must be an object")

    model = doc.get("model")
    if isinstance(model, dict):
        keys(model, "model", {"url", "sha256"})
        url = model.get("url")
        digest = model.get("sha256")
        if not isinstance(url, str) or not MODEL_URL.match(url):
            errors.append("model.url must be a direct https URL whose last segment ends in .gguf")
        if not isinstance(digest, str) or not SHA.match(digest):
            errors.append("model.sha256 must be 64 lowercase hex characters")
        elif len(set(digest)) <= 2:
            errors.append("model.sha256 looks like a placeholder")
    else:
        errors.append("model must be an object")

    return errors


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stderr)
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=Path("."))
    args = ap.parse_args()

    errors = check(args.root)
    for e in errors:
        log.error("submission check: %s", e)
    if errors:
        log.error("submission check: FAILED (%d problem%s)", len(errors), "" if len(errors) == 1 else "s")
        return 1
    log.info("submission check: ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
