.PHONY: install install-train test lint api demo clean-data baseline eval export package

install:
	python -m pip install -e ".[dev]"

install-train:
	python -m pip install -e ".[train,dev]"

test:
	pytest -v

lint:
	ruff check src tests scripts

api:
	uvicorn visionforge.api.main:app --host 0.0.0.0 --port 8000 --reload

demo:
	VISIONFORGE_DEMO_MODE=true uvicorn visionforge.api.main:app --host 0.0.0.0 --port 8000 --reload

baseline:
	python scripts/run_baseline.py --config configs/datasets.yaml --output reports/baseline_report.json

eval:
	python scripts/evaluate_all.py --registry models/registry.json --output reports/independent_eval.json

export:
	python -m visionforge.optimize.export --config configs/optimize.yaml

package:
	python scripts/package_release.py --version 1.0.0 --output dist/release
