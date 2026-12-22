"""Export PyTorch/timm/HuggingFace/Ultralytics models to ONNX FP32 and INT8."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from visionforge.utils.config import load_yaml
from visionforge.utils.logging_utils import get_logger

logger = get_logger("visionforge.optimize.export")


def _file_size_mb(path: Path) -> float:
    return round(path.stat().st_size / (1024 * 1024), 3) if path.exists() else 0.0


def verify_onnx_numerical_parity(onnx_path: Path, dummy_input: np.ndarray, reference_output: np.ndarray, atol: float = 1e-3) -> Dict[str, Any]:
    """Compare ONNX Runtime output against PyTorch FP32 reference."""
    import onnxruntime as ort

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    ort_out = session.run(None, {input_name: dummy_input})[0]
    max_abs_err = float(np.max(np.abs(ort_out - reference_output)))
    return {
        "max_abs_error": round(max_abs_err, 6),
        "within_tolerance": bool(max_abs_err <= atol),
        "atol": atol,
    }


def quantize_onnx_int8(fp32_path: Path, int8_path: Path) -> Dict[str, Any]:
    """Apply ONNX Runtime dynamic INT8 weight quantization."""
    from onnxruntime.quantization import QuantType, quantize_dynamic

    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        weight_type=QuantType.QInt8,
    )
    return {
        "fp32_mb": _file_size_mb(fp32_path),
        "int8_mb": _file_size_mb(int8_path),
        "size_reduction_pct": round(
            (1.0 - (_file_size_mb(int8_path) / max(1e-6, _file_size_mb(fp32_path)))) * 100.0, 2
        ),
        "int8_path": str(int8_path),
    }


def export_target(name: str, target: Dict[str, Any], dry_run: bool = False) -> Dict[str, Any]:
    """Export one configured model target to ONNX (+ optional INT8)."""
    out_dir = Path(target["output_dir"])
    ckpt_path = Path(target["checkpoint"])
    if dry_run:
        return {
            "target": name,
            "status": "dry_run_ok",
            "checkpoint": str(ckpt_path),
            "onnx_path": str(out_dir / "model.onnx"),
            "quantize_int8": bool(target.get("quantize_int8", False)),
        }

    if not ckpt_path.exists():
        return {"target": name, "status": "missing_checkpoint", "checkpoint": str(ckpt_path)}

    import torch

    out_dir.mkdir(parents=True, exist_ok=True)
    task = target["task"]
    input_shape: List[int] = list(target["input_shape"])
    opset = int(target.get("opset", 17))
    onnx_path = out_dir / "model.onnx"
    dynamic_axes = {"input": {0: "batch"}, "output": {0: "batch"}} if target.get("dynamic_batch") else None

    if task == "detection":
        from ultralytics import YOLO

        model = YOLO(str(ckpt_path))
        exported = Path(model.export(format="onnx", opset=opset, imgsz=input_shape[-1], simplify=True))
        if exported != onnx_path and exported.exists():
            exported.replace(onnx_path)
        return {"target": name, "status": "exported", "onnx_path": str(onnx_path), "fp32_mb": _file_size_mb(onnx_path)}

    dummy = torch.randn(*input_shape, dtype=torch.float32)
    if task == "classification":
        import timm

        ckpt = torch.load(str(ckpt_path), map_location="cpu")
        model = timm.create_model(ckpt["architecture"], pretrained=False, num_classes=ckpt["num_classes"])
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        with torch.no_grad():
            ref = model(dummy).numpy()
    elif task == "segmentation":
        from transformers import SegformerForSemanticSegmentation

        ckpt = torch.load(str(ckpt_path), map_location="cpu")
        model = SegformerForSemanticSegmentation.from_pretrained(
            ckpt["pretrained_id"], num_labels=ckpt["num_classes"], ignore_mismatched_sizes=True
        )
        model.load_state_dict(ckpt["state_dict"])
        model.eval()

        class _Wrapper(torch.nn.Module):
            def __init__(self, inner):
                super().__init__()
                self.inner = inner

            def forward(self, x):
                return self.inner(pixel_values=x).logits

        model = _Wrapper(model).eval()
        with torch.no_grad():
            ref = model(dummy).numpy()
    elif task == "recognition":
        from transformers import AutoModel

        base = AutoModel.from_pretrained(target["architecture"]).eval()

        class _EmbWrapper(torch.nn.Module):
            def __init__(self, inner):
                super().__init__()
                self.inner = inner

            def forward(self, x):
                return torch.nn.functional.normalize(self.inner(pixel_values=x).last_hidden_state[:, 0, :], p=2, dim=1)

        model = _EmbWrapper(base).eval()
        with torch.no_grad():
            ref = model(dummy).numpy()
    else:
        raise ValueError(f"Unsupported export task: {task}")

    torch.onnx.export(
        model,
        dummy,
        str(onnx_path),
        input_names=["input"],
        output_names=["output"],
        opset_version=opset,
        dynamic_axes=dynamic_axes,
    )

    result: Dict[str, Any] = {
        "target": name,
        "status": "exported",
        "onnx_path": str(onnx_path),
        "fp32_mb": _file_size_mb(onnx_path),
        "parity": verify_onnx_numerical_parity(onnx_path, dummy.numpy(), ref),
    }
    if target.get("quantize_int8", False):
        result["int8"] = quantize_onnx_int8(onnx_path, out_dir / "model.int8.onnx")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Export VisionForge models to ONNX / INT8.")
    parser.add_argument("--config", default="configs/optimize.yaml")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    results = {}
    for name, target in cfg.get("targets", {}).items():
        if not target.get("enabled", True):
            continue
        results[name] = export_target(name, target, dry_run=args.dry_run)
        logger.info("%s -> %s", name, results[name]["status"])
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
