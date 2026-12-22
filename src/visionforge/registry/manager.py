"""Manage semantic-versioned model weights, SHA-256 checksums, and promotion stages."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

VALID_STAGES = ("candidate", "staging", "production", "archived")


def compute_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


class ModelRegistry:
    """JSON-backed semantic-versioned model registry."""

    def __init__(self, registry_path: Path = Path("models/registry.json")) -> None:
        self.registry_path = Path(registry_path)
        self.data = self._load()

    def _load(self) -> Dict[str, Any]:
        if not self.registry_path.exists():
            return {
                "schema_version": "1.0.0",
                "portfolio": "VisionForge",
                "updated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "models": {},
            }
        return json.loads(self.registry_path.read_text(encoding="utf-8"))

    def save(self) -> None:
        self.data["updated_at_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        self.registry_path.parent.mkdir(parents=True, exist_ok=True)
        self.registry_path.write_text(json.dumps(self.data, indent=2), encoding="utf-8")

    def list_tasks(self) -> List[str]:
        return sorted(self.data.get("models", {}).keys())

    def get_active(self, task: str) -> Optional[Dict[str, Any]]:
        entry = self.data.get("models", {}).get(task)
        if not entry:
            return None
        active = entry.get("active_version")
        return entry.get("versions", {}).get(active) if active else None

    def get_version(self, task: str, version: str) -> Optional[Dict[str, Any]]:
        return self.data.get("models", {}).get(task, {}).get("versions", {}).get(version)

    def register(
        self,
        task: str,
        version: str,
        weights_path: Path,
        architecture: str,
        dataset: str,
        model_format: str = "onnx",
        model_license: str = "Apache-2.0",
        metrics: Optional[Dict[str, Any]] = None,
        stage: str = "candidate",
        notes: str = "",
        set_active: bool = True,
    ) -> Dict[str, Any]:
        if stage not in VALID_STAGES:
            raise ValueError(f"Invalid stage '{stage}'. Must be one of {VALID_STAGES}")
        exists = weights_path.exists()
        sha256 = compute_sha256(weights_path) if exists else None
        record: Dict[str, Any] = {
            "task": task,
            "version": version,
            "stage": stage,
            "status": "ready" if exists else "awaiting_artifact",
            "architecture": architecture,
            "dataset": dataset,
            "license": model_license,
            "format": model_format,
            "weights_path": weights_path.as_posix(),
            "sha256": sha256,
            "metrics": metrics or {},
            "registered_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "notes": notes,
        }
        models = self.data.setdefault("models", {})
        task_entry = models.setdefault(task, {"active_version": version, "versions": {}})
        task_entry["versions"][version] = record
        if set_active:
            task_entry["active_version"] = version
        self.save()
        return record

    def promote(self, task: str, version: str, stage: str) -> Dict[str, Any]:
        if stage not in VALID_STAGES:
            raise ValueError(f"Invalid stage '{stage}'. Must be one of {VALID_STAGES}")
        record = self.get_version(task, version)
        if record is None:
            raise KeyError(f"Model {task}:{version} not found in registry")
        record["stage"] = stage
        if stage == "production":
            self.data["models"][task]["active_version"] = version
        self.save()
        return record

    def verify_all(self, base_dir: Optional[Path] = None) -> List[Tuple[str, str, bool, str]]:
        """Verify SHA-256 checksums for all registered artifacts."""
        results: List[Tuple[str, str, bool, str]] = []
        root = base_dir if base_dir is not None else Path(".")
        for task, task_entry in self.data.get("models", {}).items():
            for version, rec in task_entry.get("versions", {}).items():
                wpath = root / rec["weights_path"]
                expected = rec.get("sha256")
                if not wpath.exists():
                    results.append((task, version, False, f"missing:{rec['weights_path']}"))
                    continue
                if not expected:
                    results.append((task, version, False, "no_checksum_recorded"))
                    continue
                actual = compute_sha256(wpath)
                if actual == expected:
                    results.append((task, version, True, "ok"))
                else:
                    results.append((task, version, False, f"checksum_mismatch:{actual[:12]}"))
        return results


def main() -> None:
    parser = argparse.ArgumentParser(description="VisionForge versioned model registry CLI.")
    parser.add_argument("--registry", default="models/registry.json")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("list", help="List all registered models and active versions")
    sub.add_parser("verify", help="Verify SHA-256 checksums for all artifacts")

    reg = sub.add_parser("register", help="Register a model weight artifact")
    reg.add_argument("--task", required=True)
    reg.add_argument("--version", required=True)
    reg.add_argument("--weights", required=True)
    reg.add_argument("--architecture", required=True)
    reg.add_argument("--dataset", required=True)
    reg.add_argument("--format", default="onnx")
    reg.add_argument("--license", default="Apache-2.0")
    reg.add_argument("--stage", default="candidate", choices=VALID_STAGES)
    reg.add_argument("--notes", default="")

    prom = sub.add_parser("promote", help="Promote a model version to a stage")
    prom.add_argument("--task", required=True)
    prom.add_argument("--version", required=True)
    prom.add_argument("--stage", required=True, choices=VALID_STAGES)

    args = parser.parse_args()
    registry = ModelRegistry(Path(args.registry))

    if args.command == "list":
        print(json.dumps(registry.data, indent=2))
    elif args.command == "register":
        rec = registry.register(
            task=args.task,
            version=args.version,
            weights_path=Path(args.weights),
            architecture=args.architecture,
            dataset=args.dataset,
            model_format=args.format,
            model_license=args.license,
            stage=args.stage,
            notes=args.notes,
        )
        print(json.dumps(rec, indent=2))
    elif args.command == "promote":
        rec = registry.promote(args.task, args.version, args.stage)
        print(json.dumps(rec, indent=2))
    elif args.command == "verify":
        rows = registry.verify_all()
        for task, version, ok, detail in rows:
            print(f"{'PASS' if ok else 'WARN'} | {task}:{version} | {detail}")


if __name__ == "__main__":
    main()
