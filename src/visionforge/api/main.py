"""FastAPI REST API serving VisionForge CV models and the interactive web demo UI."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from visionforge import __version__
from visionforge.api.engine import ModelNotReadyError, VisionInferenceEngine
from visionforge.api.schemas import (
    ClassificationResponse,
    DetectionResponse,
    HealthResponse,
    ModelStatus,
    RecognitionResponse,
    SegmentationResponse,
    UnifiedAnalysisResponse,
)

STATIC_DIR = Path(__file__).parent / "static"
MAX_UPLOAD_BYTES = int(float(os.getenv("VISIONFORGE_MAX_UPLOAD_MB", "15")) * 1024 * 1024)


def create_app(engine: Optional[VisionInferenceEngine] = None) -> FastAPI:
    app = FastAPI(
        title="VisionForge API",
        version=__version__,
        description="Unified image classification, object detection, segmentation, and visual recognition API.",
    )

    origins = [o.strip() for o in os.getenv("VISIONFORGE_CORS_ORIGINS", "*").split(",") if o.strip()]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.state.engine = engine or VisionInferenceEngine()

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    async def _read_image(file: UploadFile):
        if file.content_type and not file.content_type.startswith("image/"):
            raise HTTPException(status_code=400, detail=f"Unsupported content type: {file.content_type}")
        raw = await file.read()
        if not raw:
            raise HTTPException(status_code=400, detail="Empty upload received.")
        if len(raw) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="Image exceeds maximum allowed upload size.")
        try:
            return app.state.engine.decode_image(raw)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/", include_in_schema=False)
    async def index_page():
        index_html = STATIC_DIR / "index.html"
        if index_html.exists():
            return FileResponse(str(index_html))
        return JSONResponse({"name": "VisionForge API", "version": __version__, "docs": "/docs"})

    @app.get("/health", response_model=HealthResponse, tags=["system"])
    async def health():
        eng: VisionInferenceEngine = app.state.engine
        return HealthResponse(
            status="ok",
            version=__version__,
            demo_mode=eng.demo_mode,
            backend=eng.backend,
            models_ready=eng.readiness_map(),
        )

    @app.get("/api/v1/models", response_model=List[ModelStatus], tags=["models"])
    async def list_models():
        return app.state.engine.list_models()

    @app.post("/api/v1/models/{task}/reload", tags=["models"])
    async def reload_model(task: str):
        valid = {"classification", "detection", "segmentation", "visual_recognition", "all"}
        if task not in valid:
            raise HTTPException(status_code=404, detail=f"Unknown task '{task}'.")
        readiness = app.state.engine.reload(None if task == "all" else task)
        return {"reloaded": task, "models_ready": readiness}

    @app.post("/api/v1/classify", response_model=ClassificationResponse, tags=["inference"])
    async def classify(
        file: UploadFile = File(...),
        top_k: int = Query(5, ge=1, le=20),
    ):
        img = await _read_image(file)
        try:
            return app.state.engine.classify(img, top_k=top_k)
        except ModelNotReadyError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.post("/api/v1/detect", response_model=DetectionResponse, tags=["inference"])
    async def detect(
        file: UploadFile = File(...),
        conf: float = Query(0.25, ge=0.01, le=0.99),
    ):
        img = await _read_image(file)
        try:
            return app.state.engine.detect(img, conf_threshold=conf)
        except ModelNotReadyError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.post("/api/v1/segment", response_model=SegmentationResponse, tags=["inference"])
    async def segment(file: UploadFile = File(...)):
        img = await _read_image(file)
        try:
            return app.state.engine.segment(img)
        except ModelNotReadyError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.post("/api/v1/recognize", response_model=RecognitionResponse, tags=["inference"])
    async def recognize(
        file: UploadFile = File(...),
        top_k: int = Query(5, ge=1, le=20),
    ):
        img = await _read_image(file)
        try:
            return app.state.engine.recognize(img, top_k=top_k)
        except ModelNotReadyError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.post("/api/v1/analyze", response_model=UnifiedAnalysisResponse, tags=["inference"])
    async def analyze(
        file: UploadFile = File(...),
        tasks: str = Form("classification,detection,segmentation,visual_recognition"),
        top_k: int = Form(5),
        conf: float = Form(0.25),
    ):
        t0 = time.perf_counter()
        img = await _read_image(file)
        h, w = img.shape[:2]
        requested = {t.strip() for t in tasks.split(",") if t.strip()}
        eng: VisionInferenceEngine = app.state.engine
        try:
            cls_res = eng.classify(img, top_k=top_k) if "classification" in requested else None
            det_res = eng.detect(img, conf_threshold=conf) if "detection" in requested else None
            seg_res = eng.segment(img) if "segmentation" in requested else None
            rec_res = eng.recognize(img, top_k=top_k) if "visual_recognition" in requested else None
        except ModelNotReadyError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        return UnifiedAnalysisResponse(
            image_size=[w, h],
            total_latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            demo_mode=any(
                r is not None and r.get("demo_mode", False) for r in (cls_res, det_res, seg_res, rec_res)
            ),
            classification=cls_res,
            detection=det_res,
            segmentation=seg_res,
            visual_recognition=rec_res,
        )

    @app.post("/api/v1/index/add", tags=["gallery"])
    async def index_add(
        file: UploadFile = File(...),
        item_id: str = Form(...),
        label: str = Form(...),
    ):
        img = await _read_image(file)
        try:
            return app.state.engine.add_to_gallery(img, item_id=item_id, label=label)
        except ModelNotReadyError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.get("/api/v1/index/items", tags=["gallery"])
    async def index_items():
        items = app.state.engine.gallery_items()
        return {"count": len(items), "items": items}

    return app


app = create_app()
