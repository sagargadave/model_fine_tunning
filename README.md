<<<<<<< HEAD
# VisionForge — Computer Vision Model Portfolio

An end-to-end, modular computer vision portfolio covering **image classification**, **object detection**, **image segmentation**, and **visual recognition / similarity search** — engineered for **cloud GPU fine-tuning** (Colab / Kaggle / RunPod / AWS) and lightweight **ONNX Runtime + FastAPI** production serving.

---

## Scope of Work Traceability

| # | Scope Item | Where Implemented |
| :-: | :--- | :--- |
| 1 | Research CV architectures | [`docs/01_architecture_research.md`](docs/01_architecture_research.md) |
| 2 | Identify suitable image datasets | [`docs/02_dataset_catalog.md`](docs/02_dataset_catalog.md), [`configs/datasets.yaml`](configs/datasets.yaml) |
| 3 | Collect, clean & label images | [`src/visionforge/data/download.py`](src/visionforge/data/download.py), [`clean.py`](src/visionforge/data/clean.py), [`label.py`](src/visionforge/data/label.py) |
| 4 | Establish baseline performance | [`src/visionforge/eval/baseline.py`](src/visionforge/eval/baseline.py), [`scripts/run_baseline.py`](scripts/run_baseline.py) |
| 5 | Fine-tune image classification | [`src/visionforge/training/train_classification.py`](src/visionforge/training/train_classification.py), [`notebooks/01_classification_finetune_colab.ipynb`](notebooks/01_classification_finetune_colab.ipynb) |
| 6 | Fine-tune object detection | [`src/visionforge/training/train_detection.py`](src/visionforge/training/train_detection.py), [`notebooks/02_detection_segmentation_yolo_colab.ipynb`](notebooks/02_detection_segmentation_yolo_colab.ipynb) |
| 7 | Experiment with segmentation (+ visual recognition) | [`src/visionforge/training/train_segmentation.py`](src/visionforge/training/train_segmentation.py), [`build_embedding_index.py`](src/visionforge/training/build_embedding_index.py), [`notebooks/03_dinov2_visual_recognition_colab.ipynb`](notebooks/03_dinov2_visual_recognition_colab.ipynb) |
| 8 | Evaluate on independent test sets | [`src/visionforge/eval/evaluate.py`](src/visionforge/eval/evaluate.py), [`metrics.py`](src/visionforge/eval/metrics.py), [`scripts/evaluate_all.py`](scripts/evaluate_all.py) |
| 9 | Optimize inference performance | [`src/visionforge/optimize/export.py`](src/visionforge/optimize/export.py), [`benchmark.py`](src/visionforge/optimize/benchmark.py), [`notebooks/04_export_benchmark_onnx_colab.ipynb`](notebooks/04_export_benchmark_onnx_colab.ipynb) |
| 10 | Prepare versioned model weights | [`src/visionforge/registry/manager.py`](src/visionforge/registry/manager.py), [`models/registry.json`](models/registry.json) |
| 11 | Develop image analysis APIs | [`src/visionforge/api/main.py`](src/visionforge/api/main.py), [`engine.py`](src/visionforge/api/engine.py), [`schemas.py`](src/visionforge/api/schemas.py) |
| 12 | Create demonstration application | [`src/visionforge/api/static/index.html`](src/visionforge/api/static/index.html) (served at `/` by FastAPI) |
| 13 | Deployment & distribution packages | [`Dockerfile`](Dockerfile), [`Dockerfile.gpu`](Dockerfile.gpu), [`docker-compose.yml`](docker-compose.yml), [`.github/workflows/ci.yml`](.github/workflows/ci.yml), [`scripts/package_release.py`](scripts/package_release.py) |

---

## Selected Model Portfolio

| Task | Default Architecture | License | Primary Dataset |
| :--- | :--- | :--- | :--- |
| Classification | `mobilenetv4_conv_medium.e500_r256_in1k` (alt: EfficientNetV2-S, ConvNeXt-Tiny) | Apache-2.0 | Imagenette2-320 |
| Object Detection | `YOLO11s` (alt: NMS-free `YOLO26s`, RT-DETR) | AGPL-3.0 (Enterprise opt.) | COCO128 → COCO2017 / VOC |
| Segmentation | `SegFormer-B0` semantic (alt: DeepLabV3+, `YOLO11n-seg`, MobileSAM) | Apache-2.0 / MIT | Oxford-IIIT Pet Trimaps |
| Visual Recognition | `facebook/dinov2-small` (384-d cosine / FAISS index) | Apache-2.0 | Oxford-IIIT Pet (37 breeds) |

---

## System Flow

```mermaid
flowchart LR
  A[Documented Datasets] --> B[Clean, Filter & Deduplicate]
  B --> C[Stratified Splits & Label Export]
  C --> D[Cloud GPU Fine-Tuning]
  D --> E[Independent Test Eval + Leakage Check]
  E --> F[ONNX FP32 / INT8 Export & Benchmark]
  F --> G[Versioned Model Registry + SHA-256]
  G --> H[FastAPI Service + Web Demo Studio]
```

---

## Quick Start

### 1. Run the API + Interactive Demo Studio (Preview Mode)

Requires Python **3.10+** (recommended: Python 3.11 virtual environment):

```bash
python -m pip install -e ".[dev]"
VISIONFORGE_DEMO_MODE=true uvicorn visionforge.api.main:app --host 0.0.0.0 --port 8000 --reload
```

- Web Studio: `http://127.0.0.1:8000/`
- Swagger / OpenAPI: `http://127.0.0.1:8000/docs`

> In production (`VISIONFORGE_DEMO_MODE=false`), endpoints return HTTP `503` until real ONNX artifacts are placed in `models/artifacts/`. Demo mode is strictly opt-in and flagged in every response (`"demo_mode": true`).

### 2. Fine-Tune on Cloud GPU (Colab / Kaggle / RunPod)

See [`docs/03_cloud_gpu_training.md`](docs/03_cloud_gpu_training.md) or launch the notebooks directly in `notebooks/`:
- `01_classification_finetune_colab.ipynb`
- `02_detection_segmentation_yolo_colab.ipynb`
- `03_dinov2_visual_recognition_colab.ipynb`
- `04_export_benchmark_onnx_colab.ipynb`

### 3. Docker & Release Packaging

```bash
docker compose up --build -d
python scripts/package_release.py --version 1.0.0 --output dist/release
```

### 4. Verify Data Pipeline & Unit Tests

```bash
pytest -v
```
=======
# model_fine_tunning
>>>>>>> ba60c66f586248ffb1a5677575a0d5fb786fc31d
