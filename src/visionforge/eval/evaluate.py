"""Independent hold-out test set evaluation with data-leakage verification."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, Optional

from visionforge.data.clean import check_split_leakage
from visionforge.eval.metrics import bootstrap_ci, classification_metrics, expected_calibration_error
from visionforge.utils.logging_utils import get_logger

logger = get_logger("visionforge.eval.evaluate")


def evaluate_classification_checkpoint(
    checkpoint_path: Path,
    test_dir: Path,
    train_dir: Optional[Path] = None,
    batch_size: int = 32,
) -> Dict[str, Any]:
    """Evaluate a fine-tuned classification checkpoint on an independent test split."""
    import numpy as np
    import timm
    import torch
    from torch.utils.data import DataLoader
    from torchvision import datasets, transforms

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(str(checkpoint_path), map_location=device)
    image_size = int(ckpt.get("image_size", 256))
    classes = ckpt["classes"]

    model = timm.create_model(ckpt["architecture"], pretrained=False, num_classes=len(classes))
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()

    tfm = transforms.Compose(
        [
            transforms.Resize(int(round(image_size * 1.14))),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    ds = datasets.ImageFolder(str(test_dir), transform=tfm)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=2)

    all_targets, all_preds, all_probs = [], [], []
    with torch.no_grad():
        for imgs, targets in loader:
            logits = model(imgs.to(device))
            probs = torch.softmax(logits.float(), dim=1).cpu().numpy()
            all_probs.append(probs)
            all_preds.extend(probs.argmax(axis=1).tolist())
            all_targets.extend(targets.tolist())

    probs_mat = np.concatenate(all_probs, axis=0) if all_probs else np.zeros((0, len(classes)))
    metrics = classification_metrics(all_targets, all_preds, probs=probs_mat)
    ece = expected_calibration_error(all_targets, probs_mat)
    correct_flags = [1.0 if t == p else 0.0 for t, p in zip(all_targets, all_preds)]
    ci_lo, ci_hi = bootstrap_ci(correct_flags)

    result: Dict[str, Any] = {
        "task": "classification",
        "checkpoint": str(checkpoint_path),
        "test_dir": str(test_dir),
        "test_samples": len(all_targets),
        "metrics": metrics,
        "top1_ci_95": [ci_lo, ci_hi],
        "ece": ece,
        "evaluated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    if train_dir is not None and train_dir.exists():
        result["leakage_check"] = check_split_leakage(train_dir, test_dir)
    return result


def write_evaluation_markdown(report: Dict[str, Any], out_path: Path) -> Path:
    """Render evaluation JSON into a clean Markdown portfolio summary."""
    lines = [
        "# VisionForge Independent Evaluation Report",
        "",
        f"- Generated: `{report.get('generated_at_utc', '')}`",
        f"- Registry: `{report.get('registry_path', '')}`",
        "",
        "| Task | Version | Stage | Status | Primary Metric |",
        "| :--- | :--- | :--- | :--- | :--- |",
    ]
    for task, entry in report.get("models", {}).items():
        status = entry.get("status", "unknown")
        version = entry.get("version", "-")
        stage = entry.get("stage", "-")
        metric_str = json.dumps(entry.get("metrics", {}))
        lines.append(f"| `{task}` | `{version}` | `{stage}` | `{status}` | `{metric_str}` |")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path
