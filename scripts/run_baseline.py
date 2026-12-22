"""CLI runner to establish baseline model performance prior to fine-tuning."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from visionforge.eval.baseline import run_baseline_suite, save_baseline_report
from visionforge.utils.config import load_yaml


def main() -> None:
    parser = argparse.ArgumentParser(description="Run baseline evaluation suite.")
    parser.add_argument("--config", default="configs/datasets.yaml")
    parser.add_argument("--output", default="reports/baseline_report.json")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    report = run_baseline_suite(cfg, dry_run=args.dry_run)
    save_baseline_report(report, Path(args.output))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
