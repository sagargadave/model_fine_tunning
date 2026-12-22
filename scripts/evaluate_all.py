"""Evaluate all registered models on independent test splits and emit Markdown summary."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from visionforge.eval.evaluate import evaluate_classification_checkpoint, write_evaluation_markdown
from visionforge.registry.manager import ModelRegistry


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate all registered VisionForge models.")
    parser.add_argument("--registry", default="models/registry.json")
    parser.add_argument("--cls-test-dir", default="data/splits/classification/test")
    parser.add_argument("--cls-train-dir", default="data/splits/classification/train")
    parser.add_argument("--output", default="reports/independent_eval.json")
    parser.add_argument("--markdown", default="reports/independent_eval.md")
    args = parser.parse_args()

    reg = ModelRegistry(Path(args.registry))
    report = {
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "registry_path": args.registry,
        "models": {},
    }

    for task in reg.list_tasks():
        meta = reg.get_active(task) or {}
        version = meta.get("version", "-")
        stage = meta.get("stage", "-")
        wpath = Path(meta.get("weights_path", ""))
        if not wpath.exists():
            report["models"][task] = {
                "version": version,
                "stage": stage,
                "status": "awaiting_artifact",
                "metrics": meta.get("metrics", {}),
            }
            continue

        if task == "classification" and wpath.suffix == ".pt" and Path(args.cls_test_dir).exists():
            res = evaluate_classification_checkpoint(
                wpath, Path(args.cls_test_dir), Path(args.cls_train_dir)
            )
            report["models"][task] = {
                "version": version,
                "stage": stage,
                "status": "evaluated",
                "metrics": res["metrics"],
                "details": res,
            }
        else:
            report["models"][task] = {
                "version": version,
                "stage": stage,
                "status": "artifact_present",
                "metrics": meta.get("metrics", {}),
            }

    out_json = Path(args.output)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    write_evaluation_markdown(report, Path(args.markdown))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
