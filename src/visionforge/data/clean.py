"""Image dataset cleaning, quality filtering, and deduplication pipeline.

Supports:
- Corruption / unreadable file detection
- Minimum resolution & extreme aspect-ratio filtering
- Blur scoring via Laplacian variance (OpenCV)
- Brightness (under/over-exposure) filtering
- Exact MD5 & perceptual dHash (64-bit) near-duplicate removal
- Class distribution and JSON quality report export
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from visionforge.utils.config import load_yaml
from visionforge.utils.logging_utils import get_logger

logger = get_logger("visionforge.data.clean")

DEFAULT_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


@dataclass
class CleaningConfig:
    min_width: int = 64
    min_height: int = 64
    max_aspect_ratio: float = 6.0
    min_blur_variance: float = 25.0
    min_brightness: float = 8.0
    max_brightness: float = 247.0
    dedup_exact_md5: bool = True
    dedup_perceptual_dhash: bool = True
    dhash_hamming_threshold: int = 4
    allowed_extensions: Tuple[str, ...] = tuple(sorted(DEFAULT_EXTS))


def compute_md5(path: Path) -> str:
    """Compute MD5 hex digest for exact duplicate detection."""
    hasher = hashlib.md5()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def compute_dhash(gray_image: np.ndarray, hash_size: int = 8) -> int:
    """Compute a 64-bit difference hash (dHash) from a grayscale image."""
    resized = cv2.resize(gray_image, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    bits = diff.flatten()
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return value


def hamming_distance(a: int, b: int) -> int:
    """Return Hamming distance between two integer hashes."""
    return bin(a ^ b).count("1")


def compute_blur_variance(gray_image: np.ndarray) -> float:
    """Higher variance of the Laplacian corresponds to sharper edges."""
    return float(cv2.Laplacian(gray_image, cv2.CV_64F).var())


def compute_image_quality(path: Path) -> Optional[Dict[str, float]]:
    """Load an image via OpenCV and compute basic quality & hash metrics."""
    try:
        # Use imdecode to handle Windows Unicode paths cleanly.
        raw = np.fromfile(str(path), dtype=np.uint8)
        if raw.size == 0:
            return None
        img = cv2.imdecode(raw, cv2.IMREAD_COLOR)
        if img is None or img.size == 0:
            return None
    except Exception:
        return None

    height, width = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = compute_blur_variance(gray)
    brightness = float(gray.mean())
    dhash = compute_dhash(gray)
    aspect_ratio = max(width, height) / max(1, min(width, height))
    return {
        "width": float(width),
        "height": float(height),
        "aspect_ratio": float(round(aspect_ratio, 3)),
        "blur_variance": float(round(blur, 3)),
        "brightness": float(round(brightness, 3)),
        "dhash": dhash,
    }


def scan_images(root: Path, extensions: Sequence[str] = tuple(DEFAULT_EXTS)) -> List[Path]:
    """Recursively list image files with allowed extensions."""
    allowed = {ext.lower() for ext in extensions}
    return sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in allowed)


def clean_dataset(
    input_dir: Path,
    output_dir: Optional[Path],
    cfg: CleaningConfig,
    copy_files: bool = True,
) -> Dict:
    """Validate, filter, deduplicate, and optionally copy clean images."""
    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")

    files = scan_images(input_dir, cfg.allowed_extensions)
    seen_md5 = set()
    seen_dhashes: List[Tuple[int, Path]] = []

    kept_files: List[Path] = []
    rejected: List[Dict[str, str]] = []
    reason_counts: Counter = Counter()
    class_counts: Counter = Counter()

    for img_path in files:
        rel = img_path.relative_to(input_dir)
        class_name = rel.parts[0] if len(rel.parts) > 1 else "unlabeled"

        if cfg.dedup_exact_md5:
            digest = compute_md5(img_path)
            if digest in seen_md5:
                rejected.append({"path": str(rel), "reason": "exact_duplicate_md5"})
                reason_counts["exact_duplicate_md5"] += 1
                continue
            seen_md5.add(digest)

        metrics = compute_image_quality(img_path)
        if metrics is None:
            rejected.append({"path": str(rel), "reason": "corrupt_or_unreadable"})
            reason_counts["corrupt_or_unreadable"] += 1
            continue

        if metrics["width"] < cfg.min_width or metrics["height"] < cfg.min_height:
            rejected.append({"path": str(rel), "reason": "resolution_too_small"})
            reason_counts["resolution_too_small"] += 1
            continue

        if metrics["aspect_ratio"] > cfg.max_aspect_ratio:
            rejected.append({"path": str(rel), "reason": "extreme_aspect_ratio"})
            reason_counts["extreme_aspect_ratio"] += 1
            continue

        if metrics["blur_variance"] < cfg.min_blur_variance:
            rejected.append({"path": str(rel), "reason": "too_blurry"})
            reason_counts["too_blurry"] += 1
            continue

        if metrics["brightness"] < cfg.min_brightness:
            rejected.append({"path": str(rel), "reason": "too_dark"})
            reason_counts["too_dark"] += 1
            continue

        if metrics["brightness"] > cfg.max_brightness:
            rejected.append({"path": str(rel), "reason": "overexposed"})
            reason_counts["overexposed"] += 1
            continue

        if cfg.dedup_perceptual_dhash:
            current_hash = int(metrics["dhash"])
            is_dup = any(
                hamming_distance(current_hash, prev_hash) <= cfg.dhash_hamming_threshold
                for prev_hash, _ in seen_dhashes
            )
            if is_dup:
                rejected.append({"path": str(rel), "reason": "near_duplicate_dhash"})
                reason_counts["near_duplicate_dhash"] += 1
                continue
            seen_dhashes.append((current_hash, img_path))

        kept_files.append(img_path)
        class_counts[class_name] += 1

        if output_dir is not None and copy_files:
            dest = output_dir / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(img_path, dest)

    imbalance_ratio = None
    if class_counts:
        values = list(class_counts.values())
        imbalance_ratio = round(max(values) / max(1, min(values)), 3)

    report = {
        "input_dir": str(input_dir),
        "output_dir": str(output_dir) if output_dir else None,
        "config": asdict(cfg),
        "total_scanned": len(files),
        "total_kept": len(kept_files),
        "total_rejected": len(rejected),
        "rejection_breakdown": dict(reason_counts),
        "class_distribution": dict(sorted(class_counts.items())),
        "class_imbalance_ratio": imbalance_ratio,
        "rejected_samples": rejected[:100],
    }
    return report


def check_split_leakage(train_dir: Path, test_dir: Path, dhash_threshold: int = 4) -> Dict:
    """Detect exact MD5 and near-duplicate dHash leakage between train and test splits."""
    train_files = scan_images(train_dir)
    test_files = scan_images(test_dir)

    train_md5 = {}
    train_dhash: List[Tuple[int, str]] = []
    for path in train_files:
        train_md5[compute_md5(path)] = str(path)
        m = compute_image_quality(path)
        if m is not None:
            train_dhash.append((int(m["dhash"]), str(path)))

    exact_leaks: List[Dict[str, str]] = []
    near_leaks: List[Dict[str, str]] = []
    for path in test_files:
        digest = compute_md5(path)
        if digest in train_md5:
            exact_leaks.append({"test": str(path), "train": train_md5[digest]})
            continue
        m = compute_image_quality(path)
        if m is not None:
            h = int(m["dhash"])
            for th, tpath in train_dhash:
                if hamming_distance(h, th) <= dhash_threshold:
                    near_leaks.append({"test": str(path), "train": tpath})
                    break

    return {
        "train_count": len(train_files),
        "test_count": len(test_files),
        "exact_leak_count": len(exact_leaks),
        "near_leak_count": len(near_leaks),
        "clean": len(exact_leaks) == 0 and len(near_leaks) == 0,
        "exact_leak_samples": exact_leaks[:25],
        "near_leak_samples": near_leaks[:25],
    }


def _config_from_yaml(path: Optional[str]) -> CleaningConfig:
    if not path:
        return CleaningConfig()
    data = load_yaml(path)
    section = data.get("cleaning", data)
    return CleaningConfig(
        min_width=int(section.get("min_width", 64)),
        min_height=int(section.get("min_height", 64)),
        max_aspect_ratio=float(section.get("max_aspect_ratio", 6.0)),
        min_blur_variance=float(section.get("min_blur_variance", 25.0)),
        min_brightness=float(section.get("min_brightness", 8.0)),
        max_brightness=float(section.get("max_brightness", 247.0)),
        dedup_exact_md5=bool(section.get("dedup_exact_md5", True)),
        dedup_perceptual_dhash=bool(section.get("dedup_perceptual_dhash", True)),
        dhash_hamming_threshold=int(section.get("dhash_hamming_threshold", 4)),
        allowed_extensions=tuple(section.get("allowed_extensions", sorted(DEFAULT_EXTS))),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean, filter, and deduplicate image datasets.")
    parser.add_argument("--input", required=True, help="Input image folder")
    parser.add_argument("--output", default=None, help="Output folder for cleaned images")
    parser.add_argument("--config", default=None, help="Optional datasets.yaml config path")
    parser.add_argument("--report", default="reports/clean_report.json", help="Output JSON report path")
    parser.add_argument("--dry-run", action="store_true", help="Analyze without copying images")
    args = parser.parse_args()

    cfg = _config_from_yaml(args.config)
    out_dir = Path(args.output) if args.output else None
    report = clean_dataset(Path(args.input), out_dir, cfg, copy_files=not args.dry_run)

    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info(
        "Cleaning complete: kept=%d/%d rejected=%d | report=%s",
        report["total_kept"],
        report["total_scanned"],
        report["total_rejected"],
        report_path,
    )


if __name__ == "__main__":
    main()
