#!/usr/bin/env python3
"""Check that submission.json is ready to be graded.

    python3 scripts/check_submission.py [--root DIR] [--model]

Checks the rules in submission.schema.json (keys, types, patterns) and the
things a schema cannot: the .bit and .hwh exist, are tracked by git, share a
basename and match their recorded hashes, and so do the optional kernel
module (.ko) and device tree overlay (.dtbo). With --model it also downloads the
model anonymously and checks its sha256 (about 0.7 GB for Qwen2.5-0.5B Q8_0).
Exit code 0 means ready.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import subprocess
import sys
import urllib.request
from pathlib import Path

log = logging.getLogger("check_submission")

# Same patterns as submission.schema.json. Use fullmatch: in Python `$` also
# matches before a trailing newline, which the schema does not allow.
SHA = re.compile(r"[a-f0-9]{64}")
MODEL_URL = re.compile(r"https://[^?#]*/[A-Za-z0-9._-]+\.gguf([?#].*)?")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while block := fh.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def sha256_url(url: str) -> str:
    """Download without credentials, as the grader does, hashing as it streams."""
    h = hashlib.sha256()
    total = 0
    req = urllib.request.Request(url, headers={"User-Agent": "check_submission"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        while chunk := resp.read(1 << 20):
            h.update(chunk)
            total += len(chunk)
    log.info("submission check: downloaded %d bytes from %s", total, url)
    return h.hexdigest()


def is_sha(value: object) -> bool:
    return isinstance(value, str) and SHA.fullmatch(value) is not None


def git_untracked(root: Path, rel: str) -> bool:
    """True if root is a git work tree and rel is not tracked in it."""
    try:
        inside = subprocess.run(["git", "-C", str(root), "rev-parse", "--is-inside-work-tree"],
                                capture_output=True, text=True)
    except FileNotFoundError:
        return False
    if inside.returncode != 0 or inside.stdout.strip() != "true":
        return False
    tracked = subprocess.run(["git", "-C", str(root), "ls-files", "--error-unmatch", "--", rel],
                             capture_output=True)
    return tracked.returncode != 0


def check(root: Path, model: bool = False) -> list[str]:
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

    def keys(obj: dict, name: str, wanted: set[str], optional: frozenset[str] = frozenset()) -> None:
        for k in sorted(wanted - obj.keys()):
            errors.append(f"{name}: missing key '{k}'")
        for k in sorted(obj.keys() - wanted - optional):
            errors.append(f"{name}: unexpected key '{k}'")

    def repo_file(kind: str, rel: object, digest: object, suffix: str) -> bool:
        """Check one committed file and its hash. True only if the file is there, in the repository,
        so that comparisons between paths (the .bit and .hwh basenames) mean something."""
        if not isinstance(rel, str) or not rel.endswith(suffix):
            errors.append(f"{kind}_path must be a path ending in {suffix}")
            return False
        if not is_sha(digest):
            errors.append(f"{kind}_sha256 must be 64 lowercase hex characters")
        file = root / rel
        if Path(rel).is_absolute() or ".." in Path(rel).parts:
            errors.append(f"{kind}_path must be relative to the repository root")
            return False
        if not file.is_file():
            errors.append(f"{kind}_path: no file at {rel}")
            return False
        if is_sha(digest) and sha256_file(file) != digest:
            errors.append(f"{kind}_sha256 does not match {rel}; rerun scripts/make_submission.py")
        if git_untracked(root, rel):
            errors.append(f"{kind}_path: {rel} is not tracked by git, so the grader's clone will not have it")
        return True

    keys(doc, "top level", {"schema_version", "bitstream", "model"}, frozenset({"kernel"}))
    version = doc.get("schema_version")
    # bool is a subclass of int in Python, but JSON true is not the number 1.
    if isinstance(version, bool) or version != 1:
        errors.append("schema_version must be 1")

    bs = doc.get("bitstream")
    if isinstance(bs, dict):
        keys(bs, "bitstream", {"bitstream_path", "bitstream_sha256", "hwh_path", "hwh_sha256"})
        stems = []
        for kind, suffix in (("bitstream", ".bit"), ("hwh", ".hwh")):
            rel = bs.get(f"{kind}_path")
            if repo_file(kind, rel, bs.get(f"{kind}_sha256"), suffix):
                stems.append(Path(str(rel)).stem)
        if len(stems) == 2 and stems[0] != stems[1]:
            errors.append("the .bit and .hwh must share a basename")
    else:
        errors.append("bitstream must be an object")

    # Optional: the grader insmods the module, then applies the device tree overlay.
    if "kernel" in doc:
        kn = doc["kernel"]
        if isinstance(kn, dict):
            keys(kn, "kernel", {"module_path", "module_sha256", "devicetree_path", "devicetree_sha256"})
            repo_file("module", kn.get("module_path"), kn.get("module_sha256"), ".ko")
            repo_file("devicetree", kn.get("devicetree_path"), kn.get("devicetree_sha256"), ".dtbo")
        else:
            errors.append("kernel must be an object")

    md = doc.get("model")
    if isinstance(md, dict):
        keys(md, "model", {"url", "sha256"})
        url = md.get("url")
        digest = md.get("sha256")
        url_ok = isinstance(url, str) and MODEL_URL.fullmatch(url) is not None
        if not url_ok:
            errors.append("model.url must be a direct https URL whose last segment ends in .gguf")
        if not is_sha(digest):
            errors.append("model.sha256 must be 64 lowercase hex characters")
        elif len(set(str(digest))) <= 2:
            errors.append("model.sha256 looks like a placeholder")
        elif model and url_ok:
            try:
                got = sha256_url(str(url))
            except OSError as e:
                errors.append(f"model.url could not be downloaded anonymously: {e}")
            else:
                if got != digest:
                    errors.append(f"model.sha256 does not match the download (got {got}); "
                                  "check that the URL serves the file itself, not a web page")
    else:
        errors.append("model must be an object")

    return errors


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stderr)
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--model", action="store_true",
                    help="also download the model and check its sha256")
    args = ap.parse_args()

    errors = check(args.root, model=args.model)
    for e in errors:
        log.error("submission check: %s", e)
    if errors:
        log.error("submission check: FAILED (%d problem%s)", len(errors), "" if len(errors) == 1 else "s")
        return 1
    log.info("submission check: ok%s", " (model downloaded and verified)" if args.model else "")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
