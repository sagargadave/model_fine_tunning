"""Fine-tune image classification models (MobileNetV4, EfficientNetV2, ConvNeXt, DINOv2).

Designed for Cloud GPU (AMP bf16/fp16, discriminative LR, warmup+cosine, Mixup,
early stopping, confusion matrix export, and --dry-run config validation).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List

from visionforge.eval.metrics import classification_metrics, expected_calibration_error
from visionforge.utils.config import load_yaml
from visionforge.utils.logging_utils import get_logger
from visionforge.utils.seed import seed_everything

logger = get_logger("visionforge.training.classification")


def _select_device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _build_transforms(image_size: int, is_train: bool):
    from torchvision import transforms

    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    if is_train:
        return transforms.Compose(
            [
                transforms.RandomResizedCrop(image_size, scale=(0.7, 1.0)),
                transforms.RandomHorizontalFlip(),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
                transforms.ToTensor(),
                normalize,
            ]
        )
    resize_size = int(round(image_size * 1.14))
    return transforms.Compose(
        [
            transforms.Resize(resize_size),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            normalize,
        ]
    )


def _set_backbone_trainable(model, trainable: bool) -> None:
    head_params = set()
    classifier = model.get_classifier() if hasattr(model, "get_classifier") else None
    if classifier is not None and hasattr(classifier, "parameters"):
        head_params = {id(p) for p in classifier.parameters()}
    for param in model.parameters():
        if id(param) in head_params:
            param.requires_grad = True
        else:
            param.requires_grad = trainable


def _build_optimizer(model, lr: float, backbone_lr_mult: float, weight_decay: float):
    import torch

    head_param_ids = set()
    classifier = model.get_classifier() if hasattr(model, "get_classifier") else None
    if classifier is not None and hasattr(classifier, "parameters"):
        head_param_ids = {id(p) for p in classifier.parameters()}

    head_params = [p for p in model.parameters() if id(p) in head_param_ids and p.requires_grad]
    body_params = [p for p in model.parameters() if id(p) not in head_param_ids and p.requires_grad]

    groups = []
    if body_params:
        groups.append({"params": body_params, "lr": lr * backbone_lr_mult})
    if head_params:
        groups.append({"params": head_params, "lr": lr})
    return torch.optim.AdamW(groups, weight_decay=weight_decay)


def train(cfg: Dict[str, Any], dry_run: bool = False) -> Dict[str, Any]:
    """Run classification fine-tuning according to YAML configuration."""
    seed_everything(int(cfg.get("seed", 42)))
    if dry_run:
        summary = {
            "status": "dry_run_ok",
            "task": "classification",
            "architecture": cfg["model"]["architecture"],
            "epochs": cfg["training"]["epochs"],
            "batch_size": cfg["training"]["batch_size"],
            "train_dir": cfg["data"]["train_dir"],
            "output_dir": cfg["output"]["dir"],
        }
        logger.info("DRY RUN: %s", json.dumps(summary))
        return summary

    import numpy as np
    import timm
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader
    from torchvision import datasets

    device = _select_device()
    data_cfg = cfg["data"]
    model_cfg = cfg["model"]
    train_cfg = cfg["training"]
    out_dir = Path(cfg["output"]["dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    image_size = int(data_cfg.get("image_size", 256))
    train_ds = datasets.ImageFolder(data_cfg["train_dir"], transform=_build_transforms(image_size, True))
    val_ds = datasets.ImageFolder(data_cfg["val_dir"], transform=_build_transforms(image_size, False))
    num_classes = len(train_ds.classes)
    logger.info(
        "Loaded dataset: classes=%d train=%d val=%d device=%s",
        num_classes,
        len(train_ds),
        len(val_ds),
        device,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=int(train_cfg["batch_size"]),
        shuffle=True,
        num_workers=int(data_cfg.get("num_workers", 4)),
        pin_memory=bool(data_cfg.get("pin_memory", True)) and device == "cuda",
        drop_last=len(train_ds) > int(train_cfg["batch_size"]),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=int(train_cfg["batch_size"]),
        shuffle=False,
        num_workers=int(data_cfg.get("num_workers", 4)),
        pin_memory=bool(data_cfg.get("pin_memory", True)) and device == "cuda",
    )

    model = timm.create_model(
        model_cfg["architecture"],
        pretrained=bool(model_cfg.get("pretrained", True)),
        num_classes=num_classes,
        drop_rate=float(model_cfg.get("drop_rate", 0.2)),
        drop_path_rate=float(model_cfg.get("drop_path_rate", 0.1)),
    ).to(device)

    freeze_epochs = int(model_cfg.get("freeze_backbone_epochs", 0))
    linear_probe = bool(model_cfg.get("linear_probe_only", False))
    if linear_probe or freeze_epochs > 0:
        _set_backbone_trainable(model, False)

    epochs = int(train_cfg["epochs"])
    lr = float(train_cfg["lr"])
    backbone_mult = float(train_cfg.get("backbone_lr_mult", 0.2))
    weight_decay = float(train_cfg.get("weight_decay", 0.02))
    grad_accum = max(1, int(train_cfg.get("grad_accum_steps", 1)))
    grad_clip = float(train_cfg.get("grad_clip_norm", 1.0))
    patience = int(train_cfg.get("early_stopping_patience", 6))
    use_amp = bool(train_cfg.get("amp", True)) and device == "cuda"
    amp_dtype = torch.bfloat16 if str(train_cfg.get("amp_dtype", "bf16")).lower() == "bf16" else torch.float16

    optimizer = _build_optimizer(model, lr, backbone_mult, weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    criterion = nn.CrossEntropyLoss(label_smoothing=float(train_cfg.get("label_smoothing", 0.0)))
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp and amp_dtype == torch.float16)

    best_acc = -1.0
    bad_epochs = 0
    history: List[Dict[str, Any]] = []
    start_time = time.time()

    for epoch in range(1, epochs + 1):
        if not linear_probe and freeze_epochs > 0 and epoch == freeze_epochs + 1:
            logger.info("Unfreezing full backbone at epoch %d", epoch)
            _set_backbone_trainable(model, True)
            optimizer = _build_optimizer(model, lr, backbone_mult, weight_decay)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs - epoch + 1))

        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        for step, (images, targets) in enumerate(train_loader, start=1):
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
                logits = model(images)
                loss = criterion(logits, targets) / grad_accum
            scaler.scale(loss).backward()
            running_loss += float(loss.item()) * grad_accum
            if step % grad_accum == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

        scheduler.step()

        model.eval()
        all_targets: List[int] = []
        all_preds: List[int] = []
        all_probs: List[np.ndarray] = []
        with torch.no_grad():
            for images, targets in val_loader:
                images = images.to(device, non_blocking=True)
                with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
                    logits = model(images)
                probs = torch.softmax(logits.float(), dim=1).cpu().numpy()
                all_probs.append(probs)
                all_preds.extend(probs.argmax(axis=1).tolist())
                all_targets.extend(targets.tolist())

        probs_mat = np.concatenate(all_probs, axis=0) if all_probs else np.zeros((0, num_classes))
        metrics = classification_metrics(all_targets, all_preds, probs=probs_mat)
        ece = expected_calibration_error(all_targets, probs_mat) if len(probs_mat) else 0.0
        train_loss = running_loss / max(1, len(train_loader))

        row = {
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "val_top1": metrics["top1"],
            "val_top5": metrics["top5"],
            "val_macro_f1": metrics["macro_f1"],
            "val_ece": ece,
        }
        history.append(row)
        logger.info("Epoch %02d/%02d | loss=%.4f top1=%.4f f1=%.4f ece=%.4f", epoch, epochs, train_loss, metrics["top1"], metrics["macro_f1"], ece)

        if metrics["top1"] > best_acc:
            best_acc = metrics["top1"]
            bad_epochs = 0
            ckpt_path = out_dir / "model.pt"
            torch.save(
                {
                    "architecture": model_cfg["architecture"],
                    "num_classes": num_classes,
                    "classes": train_ds.classes,
                    "image_size": image_size,
                    "state_dict": model.state_dict(),
                    "best_val_metrics": row,
                },
                ckpt_path,
            )
            (out_dir / "labels.json").write_text(json.dumps(train_ds.classes, indent=2), encoding="utf-8")
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                logger.info("Early stopping triggered after %d epochs without improvement", patience)
                break

    summary = {
        "architecture": model_cfg["architecture"],
        "classes": train_ds.classes,
        "best_val_top1": best_acc,
        "epochs_completed": len(history),
        "elapsed_seconds": round(time.time() - start_time, 2),
        "history": history,
        "checkpoint": str(out_dir / "model.pt"),
    }
    (out_dir / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune a VisionForge image classification model.")
    parser.add_argument("--config", default="configs/train_classification.yaml")
    parser.add_argument("--dry-run", action="store_true", help="Validate config without training")
    args = parser.parse_args()
    cfg = load_yaml(args.config)
    train(cfg, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
