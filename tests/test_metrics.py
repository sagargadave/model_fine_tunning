"""Tests for pure-NumPy evaluation metrics."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from visionforge.eval.metrics import (
    bootstrap_ci,
    box_iou_xyxy,
    classification_metrics,
    expected_calibration_error,
    latency_percentiles,
    retrieval_recall_at_k,
    segmentation_metrics_from_confusion,
)


class TestMetrics(unittest.TestCase):
    def test_classification_and_ece(self) -> None:
        targets = [0, 1, 2, 0]
        preds = [0, 1, 1, 0]
        probs = np.array(
            [
                [0.9, 0.05, 0.05],
                [0.1, 0.8, 0.1],
                [0.1, 0.6, 0.3],
                [0.85, 0.1, 0.05],
            ]
        )
        m = classification_metrics(targets, preds, probs=probs)
        self.assertEqual(m["top1"], 0.75)
        self.assertEqual(m["top5"], 1.0)
        ece = expected_calibration_error(targets, probs, n_bins=5)
        self.assertGreaterEqual(ece, 0.0)
        self.assertLessEqual(ece, 1.0)

    def test_box_iou(self) -> None:
        self.assertAlmostEqual(box_iou_xyxy([0, 0, 10, 10], [0, 0, 10, 10]), 1.0)
        self.assertAlmostEqual(box_iou_xyxy([0, 0, 10, 10], [20, 20, 30, 30]), 0.0)

    def test_segmentation_metrics(self) -> None:
        conf = np.array([[50, 5], [5, 40]])
        m = segmentation_metrics_from_confusion(conf)
        self.assertGreater(m["miou"], 0.75)
        self.assertAlmostEqual(m["pixel_accuracy"], 0.9)

    def test_retrieval_recall(self) -> None:
        g = np.array([[1.0, 0.0], [0.0, 1.0]])
        q = np.array([[0.99, 0.01], [0.05, 0.95]])
        res = retrieval_recall_at_k(q, ["a", "b"], g, ["a", "b"], ks=[1, 2])
        self.assertEqual(res["recall@1"], 1.0)

    def test_bootstrap_and_latency(self) -> None:
        lo, hi = bootstrap_ci([1.0, 1.0, 0.0, 1.0], n_resamples=200)
        self.assertLessEqual(lo, hi)
        lat = latency_percentiles([10.0, 12.0, 11.0, 20.0])
        self.assertGreater(lat["fps"], 0.0)


if __name__ == "__main__":
    unittest.main()
