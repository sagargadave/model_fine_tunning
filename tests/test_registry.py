"""Tests for the versioned model registry."""

from __future__ import annotations

import shutil
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from visionforge.registry.manager import ModelRegistry


class TestRegistry(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="vf_test_reg_"))

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_register_promote_and_verify(self) -> None:
        weights = self.tmp / "model.onnx"
        weights.write_bytes(b"fake-onnx-binary-for-checksum-test")
        reg = ModelRegistry(self.tmp / "registry.json")

        rec = reg.register(
            task="classification",
            version="1.0.0",
            weights_path=weights,
            architecture="mobilenetv4_conv_medium",
            dataset="imagenette2-320",
            metrics={"top1": 0.91},
        )
        self.assertEqual(rec["status"], "ready")
        self.assertIsNotNone(rec["sha256"])

        reg.promote("classification", "1.0.0", "production")
        active = reg.get_active("classification")
        self.assertEqual(active["stage"], "production")

        checks = reg.verify_all(base_dir=Path("."))
        self.assertEqual(len(checks), 1)
        self.assertTrue(checks[0][2])

        # Tamper with artifact to verify checksum failure is detected
        weights.write_bytes(b"tampered")
        checks_after = reg.verify_all(base_dir=Path("."))
        self.assertFalse(checks_after[0][2])


if __name__ == "__main__":
    unittest.main()
