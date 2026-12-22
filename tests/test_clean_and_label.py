"""Tests for image cleaning, deduplication, splitting, and annotation conversion."""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from visionforge.data.clean import CleaningConfig, clean_dataset, compute_dhash, hamming_distance
from visionforge.data.label import (
    coco_json_to_yolo_dir,
    coco_to_yolo_bbox,
    materialize_splits,
    yolo_to_coco_bbox,
)


class TestCleanAndLabel(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="vf_test_data_"))

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _make_textured_image(self, path: Path, size: int = 128, seed: int = 0) -> None:
        rng = np.random.default_rng(seed)
        img = rng.integers(30, 220, size=(size, size, 3), dtype=np.uint8)
        cv2.rectangle(img, (20, 20), (size - 20, size - 20), (255, 255, 255), 3)
        path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(path), img)

    def test_clean_removes_corrupt_small_and_duplicate(self) -> None:
        raw = self.tmp / "raw"
        cleaned = self.tmp / "cleaned"
        self._make_textured_image(raw / "cat" / "a.png", size=128, seed=1)
        shutil.copy2(raw / "cat" / "a.png", raw / "cat" / "a_dup.png")
        self._make_textured_image(raw / "cat" / "small.png", size=32, seed=2)
        corrupt = raw / "cat" / "bad.jpg"
        corrupt.write_bytes(b"not-a-valid-image")

        # Unique image in second class
        self._make_textured_image(raw / "dog" / "b.png", size=128, seed=99)

        cfg = CleaningConfig(min_width=64, min_height=64, min_blur_variance=5.0)
        report = clean_dataset(raw, cleaned, cfg)

        self.assertEqual(report["total_scanned"], 5)
        self.assertEqual(report["total_kept"], 2)
        self.assertEqual(report["rejection_breakdown"]["exact_duplicate_md5"], 1)
        self.assertEqual(report["rejection_breakdown"]["resolution_too_small"], 1)
        self.assertEqual(report["rejection_breakdown"]["corrupt_or_unreadable"], 1)

    def test_dhash_distance_identical_is_zero(self) -> None:
        gray = np.arange(64 * 64, dtype=np.uint8).reshape(64, 64)
        h1 = compute_dhash(gray)
        h2 = compute_dhash(gray)
        self.assertEqual(hamming_distance(h1, h2), 0)

    def test_stratified_split_and_bbox_conversion(self) -> None:
        raw = self.tmp / "cls"
        out = self.tmp / "splits"
        for c in ("alpha", "beta"):
            for i in range(10):
                self._make_textured_image(raw / c / f"img_{i}.png", seed=i + (0 if c == "alpha" else 100))

        manifest = materialize_splits(raw, out, 0.7, 0.15, 0.15, seed=42)
        self.assertEqual(sum(manifest["counts"].values()), 20)
        self.assertEqual(manifest["classes"], ["alpha", "beta"])

        yolo = coco_to_yolo_bbox(100, 50, 200, 100, 1000, 500)
        coco = yolo_to_coco_bbox(yolo[0], yolo[1], yolo[2], yolo[3], 1000, 500)
        self.assertAlmostEqual(coco[0], 100.0, delta=0.5)
        self.assertAlmostEqual(coco[1], 50.0, delta=0.5)

        coco_json = self.tmp / "instances.json"
        coco_json.write_text(
            json.dumps(
                {
                    "categories": [{"id": 10, "name": "box"}],
                    "images": [{"id": 1, "file_name": "frame1.jpg", "width": 100, "height": 100}],
                    "annotations": [{"id": 1, "image_id": 1, "category_id": 10, "bbox": [10, 20, 30, 40]}],
                }
            ),
            encoding="utf-8",
        )
        summary = coco_json_to_yolo_dir(coco_json, self.tmp / "yolo_labels")
        self.assertEqual(summary["files_written"], 1)
        self.assertTrue((self.tmp / "yolo_labels" / "frame1.txt").exists())


if __name__ == "__main__":
    unittest.main()
