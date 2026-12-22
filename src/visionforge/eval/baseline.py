"""Baseline evaluation of unmodified pretrained models across all 4 CV tasks."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict

from visionforge.utils.logging_utils import get_logger

logger = get_logger("visionforge.eval.baseline")


def run_baseline_suite(datasets_cfg: Dict[str, Any], dry_run: bool = False) -> Dict[str, Any]:
    """Establish baseline metrics prior to fine-tuning.

    When heavy training libraries/datasets are unavailable or --dry-run is set,
    emits a clearly labeled baseline plan manifest instead of fabricated metrics.
    """
    report: Dict[str, Any] = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "mode": "dry_run" if dry_run else "live",
        "tasks": {},
    }

    planned = {
        "classification": {
            "baseline_model": "mobilenetv4_conv_medium.e500_r256_in1k (linear probe / frozen)",
            "dataset": datasets_cfg.get("datasets", {}).get("classification", {}).get("name", "imagenette2-320"),
            "metrics": ["top1", "top5", "macro_f1", "ece", "p50_ms"],
        },
        "detection": {
            "baseline_model": "yolo11s.pt (pretrained COCO, zero fine-tuning)",
            "dataset": datasets_cfg.get("datasets", {}).get("detection", {}).get("name", "coco128"),
            "metrics": ["mAP50", "mAP50_95", "precision", "recall", "p50_ms"],
        },
        "segmentation": {
            "baseline_model": "nvidia/segformer-b0-finetuned-ade-512-512 (pretrained)",
            "dataset": datasets_cfg.get("datasets", {}).get("segmentation", {}).get("name", "oxford_iiit_pet_seg"),
            "metrics": ["miou", "mean_dice", "pixel_accuracy", "p50_ms"],
        },
        "visual_recognition": {
            "baseline_model": "facebook/dinov2-small (frozen SSL embeddings)",
            "dataset": datasets_cfg.get("datasets", {}).get("visual_recognition", {}).get("name", "oxford_iiit_pet_retrieval"),
            "metrics": ["recall@1", "recall@5", "recall@10"],
        },
    }

    if dry_run:
        for task, info in planned.items():
            report["tasks"][task] = {"status": "planned", **info}
        return report

    # Live detection baseline if ultralytics and coco128 are present
    try:
        from ultralytics import YOLO

        det_yaml = datasets_cfg.get("datasets", {}).get("detection", {}).get("yolo_yaml", "coco128.yaml")
        if Path(det_yaml).exists() or det_yaml == "coco128.yaml":
            model = YOLO("yolo11s.pt")
            t0 = time.perf_counter()
            val = model.val(data=det_yaml, imgsz=640, verbose=False)
            elapsed = round((time.perf_counter() - t0), 2)
            report["tasks"]["detection"] = {
                "status": "evaluated",
                "baseline_model": "yolo11s.pt",
                "mAP50": round(float(val.box.map50), 4),
                "mAP50_95": round(float(val.box.map), 4),
                "precision": round(float(val.box.mp), 4),
                "recall": round(float(val.box.mr), 4),
                "eval_seconds": elapsed,
            }
    except Exception as exc:
        report["tasks"]["detection"] = {"status": "skipped", "reason": str(exc), **planned["detection"]}

    # Mark remaining tasks clearly if libraries or datasets are not yet populated locally
    for task in ("classification", "segmentation", "visual_recognition"):
        if task not in report["tasks"]:
            report["tasks"][task] = {
                "status": "pending_gpu_dataset",
                "reason": "Run on Cloud GPU with downloaded splits using notebooks/ or scripts/run_baseline.py",
                **planned[task],
            }

    return report


def save_baseline_report(report: Dict[str, Any], output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info("Saved baseline report to %s", output_path)
    return output_path
