# Versioned Model Registry

Model binary weights (`.pt`, `.onnx`, `.engine`) are excluded from Git via `.gitignore` and stored in object storage (S3, GCS, Hugging Face Hub, or local `models/artifacts/`).

Every promoted version is tracked in [`registry.json`](registry.json) with:
- Semantic version (`1.0.0`)
- Lifecycle stage (`candidate` → `staging` → `production`)
- Architecture, license, and training dataset lineage
- Artifact path and **SHA-256 checksum**
- Verified evaluation metrics from independent hold-out test runs

## Managing Versions via CLI

```bash
# List registered models
python -m visionforge.registry.manager list

# Register a newly trained artifact
python -m visionforge.registry.manager register \
  --task classification --version 1.0.0 \
  --weights models/artifacts/classification/v1.0.0/model.onnx \
  --architecture mobilenetv4_conv_medium.e500_r256_in1k \
  --dataset imagenette2-320 --license Apache-2.0

# Promote candidate -> production
python -m visionforge.registry.manager promote \
  --task classification --version 1.0.0 --stage production

# Verify checksums of all on-disk artifacts
python -m visionforge.registry.manager verify
```
