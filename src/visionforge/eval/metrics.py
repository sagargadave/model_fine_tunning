"""Pure-NumPy evaluation metrics for classification, detection, segmentation, and retrieval."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


def classification_metrics(
    targets: Sequence[int],
    preds: Sequence[int],
    probs: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Compute Top-1, Top-5 (if probs supplied), and Macro-F1."""
    n = len(targets)
    if n == 0:
        return {"top1": 0.0, "top5": 0.0, "macro_f1": 0.0}

    y_true = np.asarray(targets, dtype=np.int64)
    y_pred = np.asarray(preds, dtype=np.int64)
    top1 = float((y_true == y_pred).mean())

    top5 = top1
    if probs is not None and probs.ndim == 2 and probs.shape[0] == n:
        k = min(5, probs.shape[1])
        topk_idx = np.argsort(-probs, axis=1)[:, :k]
        hits = np.any(topk_idx == y_true[:, None], axis=1)
        top5 = float(hits.mean())

    classes = sorted(set(y_true.tolist()) | set(y_pred.tolist()))
    f1_scores: List[float] = []
    for c in classes:
        tp = int(np.sum((y_true == c) & (y_pred == c)))
        fp = int(np.sum((y_true != c) & (y_pred == c)))
        fn = int(np.sum((y_true == c) & (y_pred != c)))
        denom = 2 * tp + fp + fn
        f1_scores.append((2.0 * tp / denom) if denom > 0 else 0.0)
    macro_f1 = float(sum(f1_scores) / max(1, len(f1_scores)))

    return {
        "top1": round(top1, 4),
        "top5": round(top5, 4),
        "macro_f1": round(macro_f1, 4),
    }


def expected_calibration_error(
    targets: Sequence[int],
    probs: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Compute Expected Calibration Error (ECE) over probability confidence bins."""
    if len(targets) == 0 or probs.size == 0:
        return 0.0
    y_true = np.asarray(targets, dtype=np.int64)
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    correctness = (predictions == y_true).astype(np.float64)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(len(y_true))
    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        in_bin = (confidences > lo) & (confidences <= hi) if i > 0 else (confidences >= lo) & (confidences <= hi)
        count = int(in_bin.sum())
        if count > 0:
            avg_conf = float(confidences[in_bin].mean())
            avg_acc = float(correctness[in_bin].mean())
            ece += (count / n) * abs(avg_acc - avg_conf)
    return round(float(ece), 4)


def box_iou_xyxy(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    """Compute IoU between two [x1, y1, x2, y2] bounding boxes."""
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0


def segmentation_metrics_from_confusion(confusion: np.ndarray) -> Dict[str, float]:
    """Compute mIoU, Mean Dice, and Pixel Accuracy from a [C, C] confusion matrix."""
    conf = confusion.astype(np.float64)
    tp = np.diag(conf)
    fp = conf.sum(axis=0) - tp
    fn = conf.sum(axis=1) - tp

    iou_denom = tp + fp + fn
    valid_iou = iou_denom > 0
    ious = np.zeros_like(tp)
    ious[valid_iou] = tp[valid_iou] / iou_denom[valid_iou]
    miou = float(ious[valid_iou].mean()) if valid_iou.any() else 0.0

    dice_denom = 2.0 * tp + fp + fn
    valid_dice = dice_denom > 0
    dices = np.zeros_like(tp)
    dices[valid_dice] = (2.0 * tp[valid_dice]) / dice_denom[valid_dice]
    mean_dice = float(dices[valid_dice].mean()) if valid_dice.any() else 0.0

    total = conf.sum()
    pixel_acc = float(tp.sum() / total) if total > 0 else 0.0

    return {
        "miou": round(miou, 4),
        "mean_dice": round(mean_dice, 4),
        "pixel_accuracy": round(pixel_acc, 4),
    }


def retrieval_recall_at_k(
    query_embeddings: np.ndarray,
    query_labels: Sequence[str],
    gallery_embeddings: np.ndarray,
    gallery_labels: Sequence[str],
    ks: Sequence[int] = (1, 5, 10),
) -> Dict[str, float]:
    """Compute Recall@K using cosine similarity on L2-normalized vectors."""
    if len(query_labels) == 0 or len(gallery_labels) == 0:
        return {f"recall@{k}": 0.0 for k in ks}
    q = query_embeddings / np.clip(np.linalg.norm(query_embeddings, axis=1, keepdims=True), 1e-12, None)
    g = gallery_embeddings / np.clip(np.linalg.norm(gallery_embeddings, axis=1, keepdims=True), 1e-12, None)
    sim = q @ g.T
    g_arr = np.asarray(gallery_labels)
    results: Dict[str, float] = {}
    max_k = min(max(ks), len(gallery_labels))
    order = np.argsort(-sim, axis=1)[:, :max_k]
    for k in ks:
        kk = min(k, len(gallery_labels))
        hits = 0
        for i, qlabel in enumerate(query_labels):
            if qlabel in g_arr[order[i, :kk]]:
                hits += 1
        results[f"recall@{k}"] = round(hits / float(len(query_labels)), 4)
    return results


def bootstrap_ci(
    values: Sequence[float],
    n_resamples: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> Tuple[float, float]:
    """Compute a non-parametric bootstrap confidence interval for the mean."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return (0.0, 0.0)
    rng = np.random.default_rng(seed)
    means = np.empty(n_resamples, dtype=np.float64)
    n = arr.size
    for i in range(n_resamples):
        sample = arr[rng.integers(0, n, size=n)]
        means[i] = sample.mean()
    lo = float(np.percentile(means, 100.0 * (alpha / 2.0)))
    hi = float(np.percentile(means, 100.0 * (1.0 - alpha / 2.0)))
    return (round(lo, 4), round(hi, 4))


def latency_percentiles(samples_ms: Sequence[float]) -> Dict[str, float]:
    """Return mean, p50, p95, p99 latency statistics and throughput FPS."""
    if not samples_ms:
        return {"mean_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0, "fps": 0.0}
    arr = np.asarray(samples_ms, dtype=np.float64)
    mean_ms = float(arr.mean())
    fps = 1000.0 / mean_ms if mean_ms > 0 and not math.isclose(mean_ms, 0.0) else 0.0
    return {
        "mean_ms": round(mean_ms, 3),
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "p99_ms": round(float(np.percentile(arr, 99)), 3),
        "fps": round(fps, 2),
    }
