# 01 — Computer Vision Architecture Research

> Last updated: December 2026. Benchmarks are cited from published model cards and papers; validate locally on your independent hold-out split before promotion.

## Executive Summary & Portfolio Selection

VisionForge covers four core computer vision capabilities. Rather than relying on a single monolithic model, we select specialized, Pareto-optimal pretrained architectures paired with licensing appropriate for both research and production deployment:

| Task | Primary Selected Model | Alternative / Upgrade Path | License | Why Chosen |
| :--- | :--- | :--- | :--- | :--- |
| **Image Classification** | `mobilenetv4_conv_medium` (9.7M params) | `tf_efficientnetv2_s` (21.5M), `convnext_tiny` (28.6M) | Apache-2.0 | Edge-ready Universal Inverted Bottleneck (UIB), fast fine-tuning, smooth INT8 ONNX export |
| **Object Detection** | `YOLO11s` (9.4M params, 21.6B FLOPs) | `YOLO26s` (9.5M, NMS-free), `RT-DETR` | AGPL-3.0 (Enterprise opt.) | Mature ecosystem, strong COCO mAP@50-95 (47.0), easy fine-tuning & ONNX export |
| **Image Segmentation (Semantic)** | `SegFormer-B0` (3.7M params) | `SegFormer-B2`, `DeepLabV3+ (ResNet-50)` | Apache-2.0 / MIT | Hierarchical transformer + MLP decoder, strong accuracy/compute ratio |
| **Image Segmentation (Instance / Promptable)** | `YOLO11n-seg` / `MobileSAM` (5M) | `SAM 2` (~312M) | AGPL-3.0 / Apache-2.0 | Real-time masks on edge or zero-shot interactive masking |
| **Visual Recognition & Retrieval** | `DINOv2-Small` (`vit_small_patch14_dinov2`, 22M) | `DINOv2-Base` (86M), `DINOv3` (custom license) | Apache-2.0 | Self-supervised universal features, strong k-NN & cosine retrieval, permissive Apache-2.0 license |

---

## 1. Image Classification Backbones

| Architecture | Params (M) | ImageNet-1K Top-1 | Default Res | Strengths | Trade-offs |
| :--- | :---: | :---: | :---: | :--- | :--- |
| **MobileNetV4-Conv-Small** | 3.8 | ~73.8% | 224 | Ultra-low latency CPU/mobile | Lower fine-grained accuracy |
| **MobileNetV4-Conv-Medium** | 9.7 | ~79.5% | 256 | Best CPU/edge Pareto point, UIB blocks | Slightly less global context than ViTs |
| **MobileNetV4-Conv-Large** | 32.7 | ~83.4% | 384 | High accuracy while staying ConvNet-only | Larger memory footprint |
| **MobileNetV4-Hybrid-Large** | 37.8 | ~84.3% | 384 | Conv + Mobile MQA attention | Slightly trickier INT8 calibration |
| **EfficientNetV2-S** | 21.5 | ~83.9–84.3% | 300 | Fused-MBConv + progressive training | Higher activation memory than MNv4 |
| **ConvNeXt-Tiny** | 28.6 | ~82.1% (V2: 82.9%) | 224 | Modernized 7x7 depthwise ConvNet, strong transfer | Slightly slower on pure CPU than MNv4 |
| **ConvNeXt-Base** | 88.6 | ~85.3–87.1% | 224/384 | Top-tier supervised transfer backbone | Heavy for real-time CPU serving |

**Recommendation:** Use `mobilenetv4_conv_medium` as the production default and run `tf_efficientnetv2_s` and `convnext_tiny` in ablations on Cloud GPU.

---

## 2. Object Detection Architectures

### YOLO11 vs. YOLO26 (COCO val2017, 640×640)

| Model | Params (M) | FLOPs (B) | COCO mAP50-95 | Notes |
| :--- | :---: | :---: | :---: | :--- |
| **YOLO11n** | 2.6 | 6.5 | ~39.5 | Lightweight baseline, C3k2 + C2PSA blocks |
| **YOLO11s** | 9.4 | 21.6 | ~47.0 | **Portfolio default**: strong accuracy/speed balance |
| **YOLO11m** | 20.1 | 68.1 | ~51.5 | Cloud GPU high-accuracy tier |
| **YOLO26n** | ~2.4 | — | ~39.9 | End-to-end **NMS-free** dual head, drops DFL, up to 43% lower CPU latency |
| **YOLO26s** | ~9.5 | — | ~47.2 | Ideal upgrade path for edge/ONNX deployments |
| **YOLO26m** | ~20.4 | — | ~52.0 | High-accuracy NMS-free production option |

> **Licensing Warning:** Ultralytics YOLO11 and YOLO26 use **AGPL-3.0**. Academic, personal, and open-source projects are permitted; deploying closed-source commercial SaaS or internal corporate tools requires an Ultralytics Enterprise license. For permissive Apache-2.0 commercial detectors, consider **RT-DETR (Hugging Face)** or **YOLOX / Torchvision FCOS/Faster-RCNN**.

---

## 3. Image Segmentation Architectures

Two distinct paradigms are supported in VisionForge:

1. **Closed-Vocabulary Semantic Segmentation** (pixel-level class label, evaluated via mIoU & Dice):
   - **SegFormer (MiT-B0 to MiT-B5)**: 3.7M–84.7M params, ~37.4 to ~51.8 mIoU on ADE20K. Positional-encoding-free hierarchical encoder + lightweight All-MLP decoder. **Selected default: MiT-B0.**
   - **DeepLabV3+ (ResNet-50/101)**: ~23M–60M+ params, strong boundary precision via Atrous Spatial Pyramid Pooling (ASPP); ~80%+ mIoU on Cityscapes. Good CNN baseline for ablation.
2. **Instance & Promptable Segmentation**:
   - **YOLO11n-seg**: Combined box + instance mask prediction at real-time speed.
   - **MobileSAM (~5M params)**: TinyViT encoder + promptable mask decoder (~5× faster than original SAM), great for interactive click-to-segment tools.
   - **SAM 2 (~312M params)**: Zero-shot foundation segmentation and video tracking via streaming memory. Not suitable for direct closed-vocabulary mIoU comparison without task adaptation.

---

## 4. Visual Recognition & Self-Supervised Backbones

| Model | Pretraining | License | Key Innovations | Portfolio Role |
| :--- | :--- | :--- | :--- | :--- |
| **DINOv2** (ViT-S/14, ViT-B/14, ViT-L/14) | Self-supervised LVD-142M | **Apache-2.0** | Self-distillation without labels; rich global & dense patch features | **Selected default**: embeddings, k-NN recognition, cosine retrieval, linear probing |
| **DINOv3** (up to ViT-7B + ConvNeXt variants) | Self-supervised ~1.7B images | Custom DINOv3 License | *Gram anchoring* prevents dense feature degradation; SOTA frozen probing | Future upgrade if custom attribution/license terms fit your org |

**Why DINOv2 first?** Its **Apache-2.0** license keeps commercial redistribution simple, `dinov2-small` (384-d embeddings) runs smoothly on CPU after ONNX export, and its embeddings transfer cleanly to unseen categories with zero gradient updates.

---

## 5. Inference Optimization Strategy

1. **PyTorch FP32** → Baseline correctness reference (verify max absolute logit drift `< 1e-4` on FP32 ONNX).
2. **ONNX FP32** → Framework-independent serving artifact (removes PyTorch dependency in production Docker image).
3. **ONNX INT8 Dynamic Quantization** → Typical 2–4× model size reduction and significant CPU speedup on linear/attention layers; validate accuracy drop `< 1.0%` on independent test set.
4. **CUDA FP16 / TensorRT** → Recommended for cloud GPU serving (`L4`, `T4`, `A10G`, `A100`).
