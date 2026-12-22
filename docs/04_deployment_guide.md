# 04 — Deployment & Distribution Guide

## 1. Local Demo Mode (No Trained Weights Required)

To inspect the API contracts, interactive web demo studio, and end-to-end UI flow before downloading cloud-trained weights:

```bash
pip install -e ".[dev]"
VISIONFORGE_DEMO_MODE=true uvicorn visionforge.api.main:app --host 0.0.0.0 --port 8000 --reload
```

Open `http://127.0.0.1:8000/` in your browser. Interactive OpenAPI docs are available at `http://127.0.0.1:8000/docs`.

> **Important:** In production (`VISIONFORGE_DEMO_MODE=false`, default), endpoints return HTTP `503 Service Unavailable` with clear diagnostics if a model artifact is missing from `models/artifacts/`. Demo mode is strictly opt-in and every response explicitly sets `"demo_mode": true`.

## 2. Docker Deployment (CPU Serving — Recommended)

```bash
# Place versioned ONNX/PT artifacts in models/artifacts/ matching models/registry.json
docker compose up --build -d
curl http://localhost:8000/health
```

## 3. Docker Deployment (NVIDIA GPU Serving)

```bash
docker build -t visionforge-gpu:1.0.0 -f Dockerfile.gpu .
docker run --gpus all -p 8000:8000 \
  -v $(pwd)/models:/app/models:ro \
  -v $(pwd)/data/indices:/app/data/indices:ro \
  visionforge-gpu:1.0.0
```

## 4. Packaging a Versioned Distribution Release

Create a reproducible release bundle containing the wheel, API config, `registry.json`, checksums manifest (`SHA256SUMS.txt`), and deployment configs:

```bash
python scripts/package_release.py --version 1.0.0 --output dist/release
```

Verify bundle integrity after transfer:

```bash
cd dist/release/visionforge-v1.0.0 && sha256sum -c SHA256SUMS.txt
```

## 5. Production Readiness Checklist

- [ ] Set `VISIONFORGE_DEMO_MODE=false`.
- [ ] Pin `VISIONFORGE_CORS_ORIGINS` to your application domain(s).
- [ ] Place reverse proxy (Nginx / Caddy / Cloud Run / ALB) with TLS and rate limiting in front of Uvicorn.
- [ ] Verify SHA-256 checksums via `python -m visionforge.registry.manager verify`.
- [ ] Confirm licensing compliance (especially AGPL-3.0 vs. Enterprise for Ultralytics YOLO weights).
- [ ] Monitor `/health`, latency `p50`/`p95`/`p99`, and prediction confidence drift.
