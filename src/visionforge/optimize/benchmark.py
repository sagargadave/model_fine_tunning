"""Benchmark ONNX Runtime inference latency, throughput (FPS), and model size."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from visionforge.eval.metrics import latency_percentiles
from visionforge.utils.config import load_yaml
from visionforge.utils.logging_utils import get_logger

logger = get_logger("visionforge.optimize.benchmark")


def benchmark_onnx_model(
    onnx_path: Path,
    input_shape: List[int],
    providers: List[str],
    warmup_runs: int = 10,
    timed_runs: int = 50,
) -> Dict[str, Any]:
    """Measure CPU/CUDA ONNX Runtime latency percentiles for one artifact."""
    import onnxruntime as ort

    session = ort.InferenceSession(str(onnx_path), providers=providers)
    inp_meta = session.get_inputs()[0]
    dummy = np.random.randn(*input_shape).astype(np.float32)

    for _ in range(warmup_runs):
        session.run(None, {inp_meta.name: dummy})

    samples_ms: List[float] = []
    for _ in range(timed_runs):
        t0 = time.perf_counter()
        session.run(None, {inp_meta.name: dummy})
        samples_ms.append((time.perf_counter() - t0) * 1000.0)

    return {
        "model_path": str(onnx_path),
        "size_mb": round(onnx_path.stat().st_size / (1024 * 1024), 3),
        "input_shape": input_shape,
        "providers": session.get_providers(),
        **latency_percentiles(samples_ms),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark exported ONNX models.")
    parser.add_argument("--config", default="configs/optimize.yaml")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    bench_cfg = cfg.get("benchmark", {})
    report: Dict[str, Any] = {"results": {}}

    for name, target in cfg.get("targets", {}).items():
        if not target.get("enabled", True):
            continue
        out_dir = Path(target["output_dir"])
        candidates = [out_dir / "model.onnx", out_dir / "model.int8.onnx"]
        if args.dry_run:
            report["results"][name] = {"status": "dry_run_ok", "candidates": [str(c) for c in candidates]}
            continue
        task_results = {}
        for cand in candidates:
            if cand.exists():
                task_results[cand.name] = benchmark_onnx_model(
                    cand,
                    list(target["input_shape"]),
                    list(bench_cfg.get("providers", ["CPUExecutionProvider"])),
                    int(bench_cfg.get("warmup_runs", 10)),
                    int(bench_cfg.get("timed_runs", 50)),
                )
        report["results"][name] = task_results if task_results else {"status": "no_onnx_artifacts"}

    out_path = Path(bench_cfg.get("output_report", "reports/optimization_benchmark.json"))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info("Benchmark report saved to %s", out_path)


if __name__ == "__main__":
    main()
