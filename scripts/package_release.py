"""Create a reproducible, checksum-verified VisionForge deployment & distribution bundle."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tarfile
from pathlib import Path


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def build_bundle(root: Path, version: str, out_base: Path) -> Path:
    bundle_name = f"visionforge-v{version}"
    stage_dir = out_base / bundle_name
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)

    include_files = [
        "README.md",
        "pyproject.toml",
        "requirements.txt",
        "requirements-train.txt",
        "Dockerfile",
        "Dockerfile.gpu",
        "docker-compose.yml",
        ".env.example",
        "Makefile",
    ]
    for rel in include_files:
        src = root / rel
        if src.exists():
            shutil.copy2(src, stage_dir / rel)

    for rel_dir in ("src", "configs", "models", "docs", "scripts"):
        src_dir = root / rel_dir
        if src_dir.exists():
            shutil.copytree(
                src_dir,
                stage_dir / rel_dir,
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
            )

    checksums = []
    for fpath in sorted(p for p in stage_dir.rglob("*") if p.is_file()):
        rel = fpath.relative_to(stage_dir).as_posix()
        checksums.append(f"{_sha256(fpath)}  {rel}")
    (stage_dir / "SHA256SUMS.txt").write_text("\n".join(checksums) + "\n", encoding="utf-8")

    manifest = {
        "name": "visionforge",
        "version": version,
        "file_count": len(checksums),
        "checksum_file": "SHA256SUMS.txt",
    }
    (stage_dir / "RELEASE_MANIFEST.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    archive_path = out_base / f"{bundle_name}.tar.gz"
    with tarfile.open(archive_path, "w:gz") as tf:
        tf.add(stage_dir, arcname=bundle_name)
    return archive_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Package a VisionForge release distribution.")
    parser.add_argument("--version", default="1.0.0")
    parser.add_argument("--output", default="dist/release")
    args = parser.parse_args()

    archive = build_bundle(Path(__file__).resolve().parents[1], args.version, Path(args.output))
    print(f"Release bundle created: {archive}")


if __name__ == "__main__":
    main()
