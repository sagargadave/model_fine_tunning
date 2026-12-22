# 02 — Documented Dataset Catalog & Data Governance

All datasets selected for VisionForge are publicly documented, reproducible benchmarks with clear train/validation/independent-test separation and explicit license notes.

## Primary Benchmark Matrix

| Task | Dataset | Size / Classes | License | Download Source | Purpose |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Classification** | **Imagenette2-320** | ~13.4k images, 10 classes | Apache-2.0 / ImageNet research terms | FastAI S3 archive | Fast, realistic classification fine-tuning & ablation |
| **Object Detection** | **COCO128** | 128 images, 80 classes | CC-BY-4.0 (annotations) | Ultralytics release zip | End-to-end detection pipeline verification; scale to COCO2017/VOC on GPU |
| **Semantic Segmentation** | **Oxford-IIIT Pet (Trimaps)** | 7,349 images, 3 mask classes (fg/bg/boundary) | CC-BY-SA-4.0 | Oxford VGG | Semantic segmentation fine-tuning & boundary IoU evaluation |
| **Instance Segmentation** | **COCO128-seg** | 128 images, 80 classes | CC-BY-4.0 | Ultralytics release zip | Instance mask pipeline verification |
| **Visual Recognition** | **Oxford-IIIT Pet (37 breeds)** | 7,349 images, 37 classes | CC-BY-SA-4.0 | Oxford VGG | DINOv2 gallery/query embedding retrieval (`Recall@1`, `Recall@5`, `mAP`) |

## Scale-Up Datasets (Cloud GPU)

Once pipelines are verified on the primary benchmarks, swap the paths in `configs/*.yaml`:
- **Classification**: ImageNet-1K, Food-101, iNaturalist, or custom `ImageFolder` dataset.
- **Detection**: COCO2017 (`train2017` / `val2017`) or Pascal VOC 2007+2012.
- **Segmentation**: ADE20K (150 classes), Cityscapes (urban driving, 19 classes), or Penn-Fudan Pedestrian.
- **Retrieval**: SOP (Stanford Online Products) or In-Shop Clothes Retrieval.

## Data Hygiene & Leakage Prevention Checklist

Handled automatically by `src/visionforge/data/clean.py` and `src/visionforge/data/label.py`:
1. **Integrity check**: Decode every image via Pillow; quarantine corrupted or truncated files.
2. **Resolution & aspect-ratio filtering**: Reject images smaller than `64×64` or aspect ratio `> 6.0`.
3. **Quality filtering**: Flag overly blurry images via Laplacian variance (`< 25.0`) and under/over-exposed frames via mean luminance (`< 8` or `> 247`).
4. **Deduplication**: Exact **MD5** + near-duplicate **perceptual dHash** (64-bit, Hamming threshold `≤ 4`).
5. **Cross-split leakage check**: Before independent test evaluation, `evaluate.py` hashes train vs. test images to verify zero exact/near-duplicate leakage.
6. **Stratified splitting**: Deterministic `70% train / 15% val / 15% test` split (fixed seed `42`).

## Annotation & Labeling Formats

`src/visionforge/data/label.py` supports:
- **YOLO (`class cx cy w h`)** ↔ **COCO JSON (`[x, y, w, h]`)** conversion.
- **Label Studio JSON export** for human-in-the-loop review and active learning correction.
- **Pre-labeling hook** to run pretrained YOLO/classifier checkpoints and emit draft annotations for human verification.
