# 05 — Model Card Template

Use one filled copy of this template per promoted model version inside `models/artifacts/<task>/<version>/MODEL_CARD.md`.

## Model Details
- **Model Name / Task:** `<task> / <architecture>`
- **Version:** `vX.Y.Z`
- **Stage:** `candidate | staging | production`
- **Base Pretrained Checkpoint:** `<timm / huggingface / ultralytics id>`
- **License:** `<Apache-2.0 / AGPL-3.0 / Custom>`
- **SHA-256:** `<checksum>`

## Intended Use
- **Primary use cases:**
- **Out-of-scope / prohibited uses:**

## Training & Data
- **Training dataset & version:**
- **Cleaning & filtering summary:** (duplicates removed, corrupt images dropped, blur threshold)
- **Augmentations & hyperparameters:**
- **Compute hardware & duration:**

## Evaluation (Independent Hold-Out Test Set)
- **Test dataset (confirmed zero dHash leakage):**
- **Primary metric (+ 95% bootstrap CI):**
- **Baseline vs. Fine-tuned delta:**
- **Calibration (ECE, if classifier):**
- **Known failure modes / per-class weak spots:**

## Inference & Optimization
- **Export format:** `ONNX FP32 | ONNX INT8 | TensorRT FP16 | PyTorch`
- **Artifact size (MB):**
- **Latency p50 / p95 / p99 (ms) & hardware:**
- **Numerical drift vs PyTorch FP32 (max abs error):**
