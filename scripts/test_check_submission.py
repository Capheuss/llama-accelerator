#!/usr/bin/env python3
"""Tests for scripts/check_submission.py.

    python3 scripts/test_check_submission.py
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_submission as cs  # noqa: E402

MODEL_SHA = hashlib.sha256(b"model").hexdigest()


class CheckSubmission(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root)
        overlay = self.root / "soc" / "overlay"
        overlay.mkdir(parents=True)
        (overlay / "llama_accel.bit").write_bytes(b"bit")
        (overlay / "llama_accel.hwh").write_bytes(b"hwh")
        self.doc: dict[str, Any] = {
            "schema_version": 1,
            "bitstream": {
                "bitstream_path": "soc/overlay/llama_accel.bit",
                "bitstream_sha256": hashlib.sha256(b"bit").hexdigest(),
                "hwh_path": "soc/overlay/llama_accel.hwh",
                "hwh_sha256": hashlib.sha256(b"hwh").hexdigest(),
            },
            "model": {
                "url": "https://huggingface.co/org/repo/resolve/main/model.gguf",
                "sha256": MODEL_SHA,
            },
        }

    def errors(self, model: bool = False) -> list[str]:
        (self.root / "submission.json").write_text(json.dumps(self.doc))
        return cs.check(self.root, model=model)

    def assertFails(self, needle: str, model: bool = False) -> None:
        errors = self.errors(model)
        self.assertTrue(any(needle in e for e in errors), f"expected '{needle}' in {errors}")

    def add_kernel(self) -> None:
        drv = self.root / "soc" / "driver"
        drv.mkdir(parents=True)
        (drv / "accel.ko").write_bytes(b"ko")
        (drv / "accel.dtbo").write_bytes(b"dtbo")
        self.doc["kernel"] = {
            "module_path": "soc/driver/accel.ko",
            "module_sha256": hashlib.sha256(b"ko").hexdigest(),
            "devicetree_path": "soc/driver/accel.dtbo",
            "devicetree_sha256": hashlib.sha256(b"dtbo").hexdigest(),
        }

    def test_bad_bit_path_gives_one_error(self) -> None:
        """A path outside the repository is reported once, not also as a basename mismatch."""
        self.doc["bitstream"]["bitstream_path"] = "../elsewhere.bit"
        errors = self.errors()
        self.assertTrue(any("bitstream_path must be relative" in e for e in errors), errors)
        self.assertFalse(any("share a basename" in e for e in errors), errors)

    def test_missing_bit_gives_one_error(self) -> None:
        self.doc["bitstream"]["bitstream_path"] = "soc/overlay/other.bit"
        errors = self.errors()
        self.assertTrue(any("no file at soc/overlay/other.bit" in e for e in errors), errors)
        self.assertFalse(any("share a basename" in e for e in errors), errors)

    def test_kernel_block_valid(self) -> None:
        self.add_kernel()
        self.assertEqual(self.errors(), [])

    def test_kernel_module_hash_mismatch(self) -> None:
        self.add_kernel()
        self.doc["kernel"]["module_sha256"] = hashlib.sha256(b"other").hexdigest()
        self.assertFails("module_sha256 does not match")

    def test_kernel_missing_dtbo(self) -> None:
        self.add_kernel()
        (self.root / "soc" / "driver" / "accel.dtbo").unlink()
        self.assertFails("devicetree_path: no file at")

    def test_kernel_wrong_suffix(self) -> None:
        self.add_kernel()
        self.doc["kernel"]["module_path"] = "soc/driver/accel.o"
        self.assertFails("module_path must be a path ending in .ko")

    def test_kernel_missing_key(self) -> None:
        self.add_kernel()
        del self.doc["kernel"]["devicetree_sha256"]
        self.assertFails("kernel: missing key 'devicetree_sha256'")

    def test_kernel_extra_key(self) -> None:
        self.add_kernel()
        self.doc["kernel"]["params"] = "x"
        self.assertFails("kernel: unexpected key 'params'")

    def test_kernel_not_object(self) -> None:
        self.doc["kernel"] = "soc/driver/accel.ko"
        self.assertFails("kernel must be an object")

    def test_kernel_path_outside_repo(self) -> None:
        self.add_kernel()
        self.doc["kernel"]["devicetree_path"] = "../accel.dtbo"
        self.assertFails("devicetree_path must be relative to the repository root")

    def test_valid(self) -> None:
        self.assertEqual(self.errors(), [])

    def test_schema_version_float_is_one(self) -> None:
        self.doc["schema_version"] = 1.0
        self.assertEqual(self.errors(), [])

    def test_schema_version_true_rejected(self) -> None:
        self.doc["schema_version"] = True
        self.assertFails("schema_version must be 1")

    def test_trailing_comma_rejected(self) -> None:
        (self.root / "submission.json").write_text('{"schema_version": 1,}')
        self.assertTrue(cs.check(self.root)[0].startswith("submission.json is not valid JSON"))

    def test_model_sha_trailing_newline_rejected(self) -> None:
        self.doc["model"]["sha256"] += "\n"
        self.assertFails("model.sha256 must be 64 lowercase hex")

    def test_model_url_trailing_newline_rejected(self) -> None:
        self.doc["model"]["url"] += "\n"
        self.assertFails("model.url must be")

    def test_model_url_not_gguf_rejected(self) -> None:
        self.doc["model"]["url"] = "https://huggingface.co/org/repo/resolve/main/model.bin"
        self.assertFails("model.url must be")

    def test_placeholder_model_sha_rejected(self) -> None:
        self.doc["model"]["sha256"] = "ab" * 32
        self.assertFails("placeholder")

    def test_bit_sha_uppercase_rejected(self) -> None:
        self.doc["bitstream"]["bitstream_sha256"] = self.doc["bitstream"]["bitstream_sha256"].upper()
        self.assertFails("bitstream_sha256 must be 64 lowercase hex")

    def test_bit_hash_mismatch(self) -> None:
        (self.root / "soc" / "overlay" / "llama_accel.bit").write_bytes(b"rebuilt")
        self.assertFails("bitstream_sha256 does not match")

    def test_missing_hwh(self) -> None:
        (self.root / "soc" / "overlay" / "llama_accel.hwh").unlink()
        self.assertFails("hwh_path: no file")

    def test_basename_mismatch(self) -> None:
        other = self.root / "soc" / "overlay" / "other.hwh"
        other.write_bytes(b"hwh")
        self.doc["bitstream"]["hwh_path"] = "soc/overlay/other.hwh"
        self.assertFails("share a basename")

    def test_path_outside_repo(self) -> None:
        self.doc["bitstream"]["bitstream_path"] = "../llama_accel.bit"
        self.assertFails("relative to the repository root")

    def test_extra_key_rejected(self) -> None:
        self.doc["model"]["name"] = "qwen"
        self.assertFails("model: unexpected key 'name'")

    @unittest.skipUnless(shutil.which("git"), "git not installed")
    def test_untracked_bitstream_in_git_repo(self) -> None:
        git = ["git", "-C", str(self.root)]
        subprocess.run([*git, "init", "-q"], check=True)
        subprocess.run([*git, "add", "soc/overlay/llama_accel.hwh"], check=True)
        errors = self.errors()
        self.assertTrue(any("llama_accel.bit is not tracked" in e for e in errors), errors)
        self.assertFalse(any("llama_accel.hwh is not tracked" in e for e in errors), errors)
        subprocess.run([*git, "add", "soc/overlay/llama_accel.bit"], check=True)
        self.assertEqual(self.errors(), [])

    def test_model_download_match(self) -> None:
        with mock.patch.object(cs, "sha256_url", return_value=MODEL_SHA) as fetch:
            self.assertEqual(self.errors(model=True), [])
        fetch.assert_called_once_with(self.doc["model"]["url"])

    def test_model_download_mismatch(self) -> None:
        with mock.patch.object(cs, "sha256_url", return_value="0" * 64):
            self.assertFails("does not match the download", model=True)

    def test_model_download_error(self) -> None:
        with mock.patch.object(cs, "sha256_url", side_effect=OSError("HTTP Error 401")):
            self.assertFails("could not be downloaded anonymously", model=True)

    def test_model_not_downloaded_by_default(self) -> None:
        with mock.patch.object(cs, "sha256_url") as fetch:
            self.assertEqual(self.errors(), [])
        fetch.assert_not_called()


if __name__ == "__main__":
    unittest.main()
