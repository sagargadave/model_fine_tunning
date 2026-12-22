"""Fine-tune image segmentation models: Semantic (SegFormer / DeepLabV3) or Instance (YOLO11-seg)."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List

from visionforge.eval.metrics import segmentation_metrics_from_confusion
from visionforge.utils.config import load_yaml
from visionforge.utils.logging_utils import get_logger
from visionforge.utils.seed import seed_everything

logger = get_logger("visionforge.training.segmentation")


def _dice_loss(logits, targets, num_classes: int, ignore_index: int = 255):
    import torch
    import torch.nn.functional as F

    probs = torch.softmax(logits, dim=1)
    valid = targets != ignore_index
    safe_targets = targets.clone()
    safe_targets[~valid] = 0
    one_hot = F.one_hot(safe_targets, num_classes=num_classes).permute(0, 3, 1, 2).float()
    mask = valid.unsqueeze(1).float()
    probs = probs * mask
    one_hot = one_hot * mask
    dims = (0, 2, 3)
    intersection = (probs * one_hot).sum(dim=dims)
    cardinality = (probs + one_hot).sum(dim=dims)
    dice = (2.0 * intersection + 1e-6) / (cardinality + 1e-6)
    return 1.0 - dice.mean()


def _train_semantic(cfg: Dict[str, Any]) -> Dict[str, Any]:
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from PIL import Image
    from torch.utils.data import DataLoader, Dataset
    from torchvision.transforms import functional as TF

    class TrimapDataset(Dataset):
        def __init__(self, list_file: Path, images_dir: Path, masks_dir: Path, size: int, offset: int = -1, train: bool = False):
            self.stems = [line.strip().split()[0] for line in list_file.read_text(encoding="utf-8").splitlines() if line.strip()]
            self.images_dir = images_dir
            self.masks_dir = masks_dir
            self.size = size
            self.offset = offset
            self.train = train

        def __len__(self) -> int:
            return len(self.stems)

        def __getitem__(self, idx: int):
            stem = self.stems[idx]
            img = Image.open(self.images_dir / f"{stem}.jpg").convert("RGB")
            mask = Image.open(self.masks_dir / f"{stem}.png")
            img = TF.resize(img, [self.size, self.size], interpolation=TF.InterpolationMode.BILINEAR)
            mask = TF.resize(mask, [self.size, self.size], interpolation=TF.InterpolationMode.NEAREST)
            if self.train and torch.rand(1).item() > 0.5:
                img = TF.hflip(img)
                mask = TF.hflip(mask)
            img_t = TF.normalize(TF.to_tensor(img), mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            mask_np = np.array(mask, dtype=np.int64) + self.offset
            return img_t, torch.from_numpy(mask_np)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    data_cfg = cfg["data"]
    model_cfg = cfg["semantic_model"]
    train_cfg = cfg["training"]
    out_dir = Path(cfg["output"]["dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    num_classes = int(data_cfg["num_classes"])
    ignore_idx = int(data_cfg.get("ignore_index", 255))
    size = int(data_cfg.get("image_size", 512))
    offset = int(data_cfg.get("mask_value_offset", -1))

    train_ds = TrimapDataset(Path(data_cfg["train_list"]), Path(data_cfg["images_dir"]), Path(data_cfg["masks_dir"]), size, offset, train=True)
    val_ds = TrimapDataset(Path(data_cfg["val_list"]), Path(data_cfg["images_dir"]), Path(data_cfg["masks_dir"]), size, offset, train=False)

    train_loader = DataLoader(train_ds, batch_size=int(train_cfg["batch_size"]), shuffle=True, num_workers=int(data_cfg.get("num_workers", 4)))
    val_loader = DataLoader(val_ds, batch_size=int(train_cfg["batch_size"]), shuffle=False, num_workers=int(data_cfg.get("num_workers", 4)))

    family = model_cfg.get("family", "segformer").lower()
    if family == "segformer":
        from transformers import SegformerForSemanticSegmentation

        model = SegformerForSemanticSegmentation.from_pretrained(
            model_cfg["pretrained_id"],
            num_labels=num_classes,
            ignore_mismatched_sizes=True,
        ).to(device)
    else:
        from torchvision.models.segmentation import deeplabv3_resnet50

        model = deeplabv3_resnet50(weights="DEFAULT")
        model.classifier[4] = nn.Conv2d(256, num_classes, kernel_size=1)
        model = model.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=float(train_cfg["lr"]), weight_decay=float(train_cfg.get("weight_decay", 0.01)))
    epochs = int(train_cfg["epochs"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    ce_loss_fn = nn.CrossEntropyLoss(ignore_index=ignore_idx)
    ce_w = float(train_cfg.get("ce_weight", 0.5))
    dice_w = float(train_cfg.get("dice_weight", 0.5))
    use_amp = bool(train_cfg.get("amp", True)) and device == "cuda"

    best_miou = -1.0
    history: List[Dict[str, Any]] = []
    start = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for imgs, masks in train_loader:
            imgs, masks = imgs.to(device), masks.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type="cuda", enabled=use_amp):
                out = model(pixel_values=imgs).logits if family == "segformer" else model(imgs)["out"]
                out = F.interpolate(out, size=masks.shape[-2:], mode="bilinear", align_corners=False)
                loss = ce_w * ce_loss_fn(out, masks) + dice_w * _dice_loss(out, masks, num_classes, ignore_idx)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item())
        scheduler.step()

        model.eval()
        conf = np.zeros((num_classes, num_classes), dtype=np.int64)
        with torch.no_grad():
            for imgs, masks in val_loader:
                imgs = imgs.to(device)
                out = model(pixel_values=imgs).logits if family == "segformer" else model(imgs)["out"]
                out = F.interpolate(out, size=masks.shape[-2:], mode="bilinear", align_corners=False)
                preds = out.argmax(dim=1).cpu().numpy()
                trues = masks.numpy()
                valid = (trues >= 0) & (trues < num_classes)
                indices = trues[valid] * num_classes + preds[valid]
                conf += np.bincount(indices, minlength=num_classes * num_classes).reshape(num_classes, num_classes)

        metrics = segmentation_metrics_from_confusion(conf)
        row = {"epoch": epoch, "train_loss": round(running_loss / max(1, len(train_loader)), 4), **metrics}
        history.append(row)
        logger.info("Epoch %02d/%02d | loss=%.4f mIoU=%.4f dice=%.4f", epoch, epochs, row["train_loss"], row["miou"], row["mean_dice"])

        if metrics["miou"] > best_miou:
            best_miou = metrics["miou"]
            torch.save(
                {
                    "family": family,
                    "pretrained_id": model_cfg["pretrained_id"],
                    "num_classes": num_classes,
                    "class_names": data_cfg.get("class_names", []),
                    "image_size": size,
                    "state_dict": model.state_dict(),
                    "best_val_metrics": row,
                },
                out_dir / "model.pt",
            )

    summary = {
        "mode": "semantic",
        "family": family,
        "best_val_miou": best_miou,
        "elapsed_seconds": round(time.time() - start, 2),
        "history": history,
        "checkpoint": str(out_dir / "model.pt"),
    }
    (out_dir / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _train_instance(cfg: Dict[str, Any]) -> Dict[str, Any]:
    from ultralytics import YOLO

    inst_cfg = cfg["instance_model"]
    train_cfg = cfg["training"]
    model = YOLO(inst_cfg["weights"])
    results = model.train(
        data=inst_cfg["data_yaml"],
        epochs=int(train_cfg.get("epochs", 25)),
        imgsz=int(inst_cfg.get("imgsz", 640)),
        batch=int(train_cfg.get("batch_size", 16)),
        project=str(Path(cfg["output"]["dir"]).parent),
        name=Path(cfg["output"]["dir"]).name,
        exist_ok=True,
    )
    return {"mode": "instance", "save_dir": str(results.save_dir)}


def train(cfg: Dict[str, Any], dry_run: bool = False) -> Dict[str, Any]:
    seed_everything(int(cfg.get("seed", 42)))
    mode = cfg.get("mode", "semantic").lower()
    if dry_run:
        summary = {"status": "dry_run_ok", "task": "segmentation", "mode": mode, "output_dir": cfg["output"]["dir"]}
        logger.info("DRY RUN: %s", json.dumps(summary))
        return summary
    return _train_semantic(cfg) if mode == "semantic" else _train_instance(cfg)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune a VisionForge segmentation model.")
    parser.add_argument("--config", default="configs/train_segmentation.yaml")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    train(load_yaml(args.config), dry_run=args.dry_run)


if __name__ == "__main__":
    main()
