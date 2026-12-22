"""Reproducible downloader for documented benchmark datasets."""

from __future__ import annotations

import argparse
import shutil
import tarfile
import urllib.request
import zipfile
from pathlib import Path
from typing import Dict, List

from visionforge.utils.config import load_yaml
from visionforge.utils.logging_utils import get_logger

logger = get_logger("visionforge.data.download")


def _download_file(url: str, dest: Path, force: bool = False) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and not force:
        logger.info("Archive already exists, skipping download: %s", dest)
        return dest
    logger.info("Downloading %s -> %s", url, dest)
    tmp_path = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url, timeout=120) as response, tmp_path.open("wb") as out:
        shutil.copyfileobj(response, out)
    tmp_path.replace(dest)
    logger.info("Saved %.2f MB to %s", dest.stat().st_size / (1024 * 1024), dest)
    return dest


def _safe_extract_tar(archive: Path, target_dir: Path) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    base = target_dir.resolve()
    with tarfile.open(archive, "r:*") as tf:
        for member in tf.getmembers():
            member_path = (target_dir / member.name).resolve()
            if not str(member_path).startswith(str(base)):
                raise RuntimeError(f"Unsafe archive member blocked: {member.name}")
        tf.extractall(target_dir)


def _safe_extract_zip(archive: Path, target_dir: Path) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    base = target_dir.resolve()
    with zipfile.ZipFile(archive, "r") as zf:
        for name in zf.namelist():
            member_path = (target_dir / name).resolve()
            if not str(member_path).startswith(str(base)):
                raise RuntimeError(f"Unsafe archive member blocked: {name}")
        zf.extractall(target_dir)


def _extract_archive(archive: Path, target_dir: Path) -> None:
    logger.info("Extracting %s -> %s", archive, target_dir)
    if archive.suffix == ".zip":
        _safe_extract_zip(archive, target_dir)
    elif archive.suffix in {".tgz", ".gz"} or archive.name.endswith(".tar.gz"):
        _safe_extract_tar(archive, target_dir)
    else:
        raise ValueError(f"Unsupported archive format: {archive}")


def download_task_dataset(cfg: Dict, task: str, cache_dir: Path, force: bool = False, dry_run: bool = False) -> List[str]:
    """Download and extract a configured dataset for a given task."""
    datasets_cfg = cfg.get("datasets", {})
    if task not in datasets_cfg:
        raise KeyError(f"Unknown task '{task}'. Available: {sorted(datasets_cfg.keys())}")
    spec = datasets_cfg[task]
    raw_dir = Path(spec["raw_dir"])
    urls: List[str] = []
    if "url" in spec:
        urls.append(spec["url"])
    if "images_url" in spec:
        urls.append(spec["images_url"])
    if "annotations_url" in spec:
        urls.append(spec["annotations_url"])

    if dry_run:
        logger.info("[DRY RUN] Task=%s | Dataset=%s | URLs=%s | RawDir=%s", task, spec["name"], urls, raw_dir)
        return urls

    if raw_dir.exists() and any(raw_dir.iterdir()) and not force:
        logger.info("Dataset directory already populated: %s (use --force to re-download)", raw_dir)
        return urls

    extract_root = raw_dir.parent if task in {"classification", "detection"} else raw_dir
    for url in urls:
        filename = url.split("/")[-1]
        archive_path = cache_dir / filename
        _download_file(url, archive_path, force=force)
        _extract_archive(archive_path, extract_root)

    logger.info("Task '%s' dataset ready at %s", task, raw_dir)
    return urls


def main() -> None:
    parser = argparse.ArgumentParser(description="Download documented VisionForge datasets.")
    parser.add_argument("--config", default="configs/datasets.yaml", help="Path to datasets.yaml")
    parser.add_argument(
        "--task",
        default="all",
        choices=["all", "classification", "detection", "segmentation", "visual_recognition"],
    )
    parser.add_argument("--cache-dir", default="data/raw/_archives", help="Archive cache directory")
    parser.add_argument("--force", action="store_true", help="Re-download even if files exist")
    parser.add_argument("--dry-run", action="store_true", help="Show planned downloads without fetching")
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    tasks = list(cfg.get("datasets", {}).keys()) if args.task == "all" else [args.task]
    seen_dirs = set()
    for task in tasks:
        raw_dir = cfg["datasets"][task]["raw_dir"]
        if raw_dir in seen_dirs:
            logger.info("Skipping duplicate raw_dir already handled: %s (%s)", raw_dir, task)
            continue
        seen_dirs.add(raw_dir)
        download_task_dataset(cfg, task, Path(args.cache_dir), force=args.force, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
