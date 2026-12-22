"""Fine-tune object detection models using Ultralytics YOLO11 / YOLO26.

Note: Ultralytics YOLO is licensed under AGPL-3.0 (Enterprise license required
for closed-source commercial deployment).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict

from visionforge.utils.config import load_yaml
from visionforge.utils.logging_utils import get_logger
from visionforge.utils.seed import seed_everything

logger = get_logger("visionforge.training.detection")


def train(cfg: Dict[str, Any], dry_run: bool = False) -> Dict[str, Any]:
    """Run YOLO object detection fine-tuning from YAML config."""
    seed_everything(int(cfg.get("seed", 42)))
    model_cfg = cfg["model"]
    data_cfg = cfg["data"]
    train_cfg = cfg["training"]
    out_cfg = cfg["output"]

    if dry_run:
        summary = {
            "status": "dry_run_ok",
            "task": "detection",
            "weights": model_cfg["weights"],
            "data_yaml": data_cfg["yaml"],
            "imgsz": model_cfg.get("imgsz", 640),
            "epochs": train_cfg.get("epochs", 50),
            "project": out_cfg.get("project", "runs/detection"),
            "name": out_cfg.get("name", "exp"),
        }
        logger.info("DRY RUN: %s", json.dumps(summary))
        return summary

    from ultralytics import YOLO

    model = YOLO(model_cfg["weights"])
    results = model.train(
        data=data_cfg["yaml"],
        epochs=int(train_cfg.get("epochs", 50)),
        imgsz=int(model_cfg.get("imgsz", 640)),
        batch=int(train_cfg.get("batch", 16)),
        device=train_cfg.get("device", "0"),
        workers=int(train_cfg.get("workers", 4)),
        patience=int(train_cfg.get("patience", 15)),
        optimizer=train_cfg.get("optimizer", "AdamW"),
        lr0=float(train_cfg.get("lr0", 1e-3)),
        lrf=float(train_cfg.get("lrf", 0.01)),
        weight_decay=float(train_cfg.get("weight_decay", 5e-4)),
        warmup_epochs=float(train_cfg.get("warmup_epochs", 3.0)),
        freeze=int(train_cfg.get("freeze", 0)),
        cos_lr=bool(train_cfg.get("cos_lr", True)),
        amp=bool(train_cfg.get("amp", True)),
        mosaic=float(train_cfg.get("mosaic", 1.0)),
        close_mosaic=int(train_cfg.get("close_mosaic", 10)),
        mixup=float(train_cfg.get("mixup", 0.0)),
        fliplr=float(train_cfg.get("fliplr", 0.5)),
        hsv_h=float(train_cfg.get("hsv_h", 0.015)),
        hsv_s=float(train_cfg.get("hsv_s", 0.7)),
        hsv_v=float(train_cfg.get("hsv_v", 0.4)),
        seed=int(cfg.get("seed", 42)),
        project=out_cfg.get("project", "runs/detection"),
        name=out_cfg.get("name", "yolo_exp"),
        exist_ok=bool(out_cfg.get("exist_ok", True)),
    )

    save_dir = Path(results.save_dir)
    best_weights = save_dir / "weights" / "best.pt"
    val_metrics = YOLO(str(best_weights)).val(data=data_cfg["yaml"], imgsz=int(model_cfg.get("imgsz", 640)))
    summary = {
        "weights": model_cfg["weights"],
        "best_checkpoint": str(best_weights),
        "save_dir": str(save_dir),
        "mAP50": float(round(val_metrics.box.map50, 4)),
        "mAP50_95": float(round(val_metrics.box.map, 4)),
        "precision": float(round(val_metrics.box.mp, 4)),
        "recall": float(round(val_metrics.box.mr, 4)),
    }
    (save_dir / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("Detection fine-tuning finished: %s", json.dumps(summary))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune a VisionForge object detector (YOLO).")
    parser.add_argument("--config", default="configs/train_detection.yaml")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    cfg = load_yaml(args.config)
    train(cfg, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
