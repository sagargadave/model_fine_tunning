"""Dataset splitting, annotation format conversion, and Label Studio export."""

from __future__ import annotations

import argparse
import json
import random
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

from visionforge.data.clean import scan_images
from visionforge.utils.logging_utils import get_logger

logger = get_logger("visionforge.data.label")


def stratified_split_files(
    input_dir: Path,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> Dict[str, List[Tuple[Path, str]]]:
    """Deterministically split an ImageFolder directory into train/val/test."""
    total = train_ratio + val_ratio + test_ratio
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f"Split ratios must sum to 1.0, got {total:.4f}")

    by_class: Dict[str, List[Path]] = defaultdict(list)
    for img in scan_images(input_dir):
        rel = img.relative_to(input_dir)
        cls_name = rel.parts[0] if len(rel.parts) > 1 else "unlabeled"
        by_class[cls_name].append(img)

    rng = random.Random(seed)
    splits: Dict[str, List[Tuple[Path, str]]] = {"train": [], "val": [], "test": []}

    for cls_name in sorted(by_class.keys()):
        items = list(by_class[cls_name])
        rng.shuffle(items)
        n = len(items)
        n_train = int(round(n * train_ratio))
        n_val = int(round(n * val_ratio))
        if n >= 3:
            n_train = max(1, min(n - 2, n_train))
            n_val = max(1, min(n - n_train - 1, n_val))
        train_items = items[:n_train]
        val_items = items[n_train : n_train + n_val]
        test_items = items[n_train + n_val :]

        splits["train"].extend((p, cls_name) for p in train_items)
        splits["val"].extend((p, cls_name) for p in val_items)
        splits["test"].extend((p, cls_name) for p in test_items)

    return splits


def materialize_splits(
    input_dir: Path,
    output_dir: Path,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> Dict:
    """Copy images into output_dir/{train,val,test}/{class_name}/ and write manifest."""
    splits = stratified_split_files(input_dir, train_ratio, val_ratio, test_ratio, seed)
    counts: Dict[str, int] = {}
    for split_name, items in splits.items():
        counts[split_name] = len(items)
        for src, cls_name in items:
            dest = output_dir / split_name / cls_name / src.name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dest)

    classes = sorted({cls_name for items in splits.values() for _, cls_name in items})
    manifest = {
        "source_dir": str(input_dir),
        "output_dir": str(output_dir),
        "seed": seed,
        "ratios": {"train": train_ratio, "val": val_ratio, "test": test_ratio},
        "classes": classes,
        "counts": counts,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "split_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def yolo_to_coco_bbox(
    cx: float, cy: float, w: float, h: float, img_width: int, img_height: int
) -> List[float]:
    """Convert normalized YOLO (cx, cy, w, h) to COCO pixel [x_min, y_min, width, height]."""
    bw = w * img_width
    bh = h * img_height
    x_min = (cx * img_width) - (bw / 2.0)
    y_min = (cy * img_height) - (bh / 2.0)
    return [round(max(0.0, x_min), 2), round(max(0.0, y_min), 2), round(bw, 2), round(bh, 2)]


def coco_to_yolo_bbox(
    x_min: float, y_min: float, width: float, height: float, img_width: int, img_height: int
) -> List[float]:
    """Convert COCO pixel [x_min, y_min, width, height] to normalized YOLO (cx, cy, w, h)."""
    cx = (x_min + width / 2.0) / img_width
    cy = (y_min + height / 2.0) / img_height
    w = width / img_width
    h = height / img_height
    return [
        round(min(1.0, max(0.0, cx)), 6),
        round(min(1.0, max(0.0, cy)), 6),
        round(min(1.0, max(0.0, w)), 6),
        round(min(1.0, max(0.0, h)), 6),
    ]


def coco_json_to_yolo_dir(coco_json_path: Path, labels_out_dir: Path) -> Dict:
    """Convert a COCO instances JSON file into per-image YOLO .txt label files."""
    coco = json.loads(coco_json_path.read_text(encoding="utf-8"))
    categories = sorted(coco.get("categories", []), key=lambda c: c["id"])
    cat_id_to_idx = {c["id"]: i for i, c in enumerate(categories)}
    images_by_id = {img["id"]: img for img in coco.get("images", [])}

    grouped: Dict[int, List[str]] = defaultdict(list)
    for ann in coco.get("annotations", []):
        img = images_by_id.get(ann["image_id"])
        cls_idx = cat_id_to_idx.get(ann["category_id"])
        if img is None or cls_idx is None:
            continue
        x, y, w, h = ann["bbox"]
        yolo_box = coco_to_yolo_bbox(x, y, w, h, int(img["width"]), int(img["height"]))
        grouped[img["id"]].append(f"{cls_idx} {yolo_box[0]} {yolo_box[1]} {yolo_box[2]} {yolo_box[3]}")

    labels_out_dir.mkdir(parents=True, exist_ok=True)
    files_written = 0
    for img_id, img in images_by_id.items():
        stem = Path(img["file_name"]).stem
        out_file = labels_out_dir / f"{stem}.txt"
        out_file.write_text("\n".join(grouped.get(img_id, [])), encoding="utf-8")
        files_written += 1

    names = [c["name"] for c in categories]
    return {"files_written": files_written, "num_classes": len(names), "class_names": names}


def export_label_studio_tasks(
    image_paths: Sequence[Path],
    output_json: Path,
    base_url: str = "/data/local-files/?d=",
) -> Path:
    """Export an image list into Label Studio JSON import format for human review."""
    tasks = [{"data": {"image": f"{base_url}{p.as_posix()}"}} for p in image_paths]
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(tasks, indent=2), encoding="utf-8")
    return output_json


def main() -> None:
    parser = argparse.ArgumentParser(description="Dataset splitting and labeling utilities.")
    sub = parser.add_subparsers(dest="command", required=True)

    split_p = sub.add_parser("split", help="Stratified train/val/test split")
    split_p.add_argument("--input", required=True)
    split_p.add_argument("--output", required=True)
    split_p.add_argument("--train-ratio", type=float, default=0.70)
    split_p.add_argument("--val-ratio", type=float, default=0.15)
    split_p.add_argument("--test-ratio", type=float, default=0.15)
    split_p.add_argument("--seed", type=int, default=42)

    coco_p = sub.add_parser("coco-to-yolo", help="Convert COCO JSON annotations to YOLO txt")
    coco_p.add_argument("--coco-json", required=True)
    coco_p.add_argument("--output-dir", required=True)

    ls_p = sub.add_parser("label-studio", help="Export image folder to Label Studio JSON")
    ls_p.add_argument("--input", required=True)
    ls_p.add_argument("--output", required=True)

    args = parser.parse_args()
    if args.command == "split":
        manifest = materialize_splits(
            Path(args.input), Path(args.output), args.train_ratio, args.val_ratio, args.test_ratio, args.seed
        )
        logger.info("Split complete: %s", manifest["counts"])
    elif args.command == "coco-to-yolo":
        summary = coco_json_to_yolo_dir(Path(args.coco_json), Path(args.output_dir))
        logger.info("Converted %d annotation files (%d classes)", summary["files_written"], summary["num_classes"])
    elif args.command == "label-studio":
        imgs = scan_images(Path(args.input))
        out = export_label_studio_tasks(imgs, Path(args.output))
        logger.info("Exported %d tasks to %s", len(imgs), out)


if __name__ == "__main__":
    main()
