FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    VISIONFORGE_HOST=0.0.0.0 \
    VISIONFORGE_PORT=8000 \
    VISIONFORGE_REGISTRY_PATH=/app/models/registry.json \
    VISIONFORGE_MODELS_DIR=/app/models

RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 libsm6 libxext6 libxrender1 libgl1 curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY pyproject.toml requirements.txt README.md ./
COPY src ./src
COPY configs ./configs
COPY models/registry.json ./models/registry.json
COPY models/README.md ./models/README.md

RUN pip install --upgrade pip && \
    pip install -r requirements.txt && \
    pip install --no-deps .

RUN useradd --create-home --uid 10001 visionforge && \
    mkdir -p /app/models/artifacts /app/data/indices /app/reports && \
    chown -R visionforge:visionforge /app

USER visionforge

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8000/health || exit 1

CMD ["uvicorn", "visionforge.api.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
