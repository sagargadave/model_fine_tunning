# 03 — Cloud GPU Training Guide (Colab / Kaggle / RunPod / AWS)

This environment targets **cloud GPU training** (`T4`, `L4`, `A10G`, `A100`) for full-scale fine-tuning while keeping API serving lightweight on CPU or GPU via ONNX Runtime.

## Recommended Compute Tiers

| Task | Dataset | Recommended GPU | Approx. VRAM | Typical Training Time |
| :--- | :--- | :--- | :---: | :---: |
| Classification (`mobilenetv4_conv_medium`) | Imagenette (20 ep) | T4 / L4 | 4–6 GB | ~6–12 min |
| Classification (`vit_small_patch14_dinov2`) | Imagenette (15 ep) | L4 / A10G | 8–12 GB | ~10–18 min |
| Detection (`yolo11s`, 640px) | COCO128 / VOC | T4 / L4 | 6–10 GB | ~5 min (COCO128), ~40–60 min (VOC) |
| Segmentation (`segformer-b0`, 512px) | Oxford-IIIT Pet (25 ep) | T4 / L4 | 6–8 GB | ~15–25 min |
| DINOv2 Embedding Index | Oxford-IIIT Pet (~7.3k) | T4 (or CPU) | 2–4 GB | ~1–2 min GPU |

## Quick Start (Google Colab / Kaggle)

Open the ready-to-run notebooks under `notebooks/`:
1. `01_classification_finetune_colab.ipynb`
2. `02_detection_segmentation_yolo_colab.ipynb`
3. `03_dinov2_visual_recognition_colab.ipynb`
4. `04_export_benchmark_onnx_colab.ipynb`

## CLI Workflow on a Cloud GPU VM (RunPod / Lambda / AWS EC2)

```bash
# 1. Install training extras
pip install -e ".[train,dev]"

# 2. Download, clean, and split datasets
python -m visionforge.data.download --config configs/datasets.yaml --task all
python -m visionforge.data.clean --input data/raw/imagenette2-320 --output data/cleaned/classification --report reports/clean_cls.json
python -m visionforge.data.label split --input data/cleaned/classification --output data/splits/classification

# 3. Baseline performance (unmodified pretrained models)
python scripts/run_baseline.py --config configs/datasets.yaml --output reports/baseline_report.json

# 4. Fine-tune all models
python -m visionforge.training.train_classification --config configs/train_classification.yaml
python -m visionforge.training.train_detection --config configs/train_detection.yaml
python -m visionforge.training.train_segmentation --config configs/train_segmentation.yaml
python -m visionforge.training.build_embedding_index --config configs/embedding_index.yaml

# 5. Export to ONNX & INT8 + benchmark
python -m visionforge.optimize.export --config configs/optimize.yaml
python -m visionforge.optimize.benchmark --config configs/optimize.yaml

# 6. Register versioned weights with SHA-256 checksums
python -m visionforge.registry.manager register \
  --task classification --version 1.0.0 \
  --weights models/artifacts/classification/v1.0.0/model.onnx \
  --architecture mobilenetv4_conv_medium.e500_r256_in1k \
  --dataset imagenette2-320

# 7. Independent hold-out evaluation
python scripts/evaluate_all.py --registry models/registry.json --output reports/independent_eval.json
```
