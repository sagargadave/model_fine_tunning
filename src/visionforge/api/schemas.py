"""Pydantic request/response schemas for VisionForge REST API."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    version: str
    demo_mode: bool
    backend: str
    models_ready: Dict[str, bool]


class ModelStatus(BaseModel):
    task: str
    active_version: Optional[str] = None
    architecture: Optional[str] = None
    dataset: Optional[str] = None
    license: Optional[str] = None
    stage: Optional[str] = None
    format: Optional[str] = None
    artifact_present: bool = False
    loaded: bool = False
    demo_mode: bool = False
    metrics: Dict[str, Any] = Field(default_factory=dict)


class ClassificationPrediction(BaseModel):
    label: str
    confidence: float
    class_id: int


class ClassificationResponse(BaseModel):
    task: str = "classification"
    model_version: str
    architecture: str
    demo_mode: bool
    latency_ms: float
    image_size: List[int]
    predictions: List[ClassificationPrediction]


class BoundingBox(BaseModel):
    x1: float
    y1: float
    x2: float
    y2: float


class DetectionItem(BaseModel):
    label: str
    confidence: float
    class_id: int
    bbox: BoundingBox


class DetectionResponse(BaseModel):
    task: str = "detection"
    model_version: str
    architecture: str
    demo_mode: bool
    latency_ms: float
    image_size: List[int]
    count: int
    detections: List[DetectionItem]


class SegmentClassStat(BaseModel):
    class_id: int
    label: str
    area_pct: float
    color_hex: str


class SegmentationResponse(BaseModel):
    task: str = "segmentation"
    model_version: str
    architecture: str
    demo_mode: bool
    latency_ms: float
    image_size: List[int]
    mask_png_base64: str
    classes: List[SegmentClassStat]


class RecognitionMatch(BaseModel):
    id: str
    label: str
    similarity: float
    metadata: Dict[str, Any] = Field(default_factory=dict)


class RecognitionResponse(BaseModel):
    task: str = "visual_recognition"
    model_version: str
    architecture: str
    demo_mode: bool
    latency_ms: float
    embedding_dim: int
    embedding_preview: List[float]
    matches: List[RecognitionMatch]


class UnifiedAnalysisResponse(BaseModel):
    image_size: List[int]
    total_latency_ms: float
    demo_mode: bool
    classification: Optional[ClassificationResponse] = None
    detection: Optional[DetectionResponse] = None
    segmentation: Optional[SegmentationResponse] = None
    visual_recognition: Optional[RecognitionResponse] = None
