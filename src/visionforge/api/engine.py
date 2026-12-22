"""Unified inference engine wrapping ONNX Runtime, optional PyTorch/YOLO, and explicit demo mode.

In production (VISIONFORGE_DEMO_MODE=false), missing model artifacts raise ModelNotReadyError
(mapped to HTTP 503). Demo mode uses deterministic lightweight OpenCV image-analysis
heuristics solely so the API contract and interactive UI can be explored before
cloud-trained weights are mounted. Every demo response explicitly marks demo_mode=True.
"""

from __future__ import annotations

import base64
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from visionforge.registry.manager import ModelRegistry
from visionforge.utils.logging_utils import get_logger

logger = get_logger("visionforge.api.engine")

DEFAULT_IMAGENETTE_CLASSES = [
    "tench",
    "English springer",
    "cassette player",
    "chain saw",
    "church",
    "French horn",
    "garbage truck",
    "gas pump",
    "golf ball",
    "parachute",
]

SEGMENT_PALETTE = [
    (56, 189, 248),   # foreground: sky blue
    (15, 23, 42),     # background: dark slate
    (251, 191, 36),   # boundary: amber
    (52, 211, 153),   # extra: emerald
    (244, 114, 182),  # extra: pink
]
SEGMENT_HEX = ["#38bdf8", "#0f172a", "#fbbf24", "#34d399", "#f472b6"]


class ModelNotReadyError(RuntimeError):
    """Raised when a requested model artifact is missing and demo mode is disabled."""


class VisionInferenceEngine:
    """Loads active models from ModelRegistry and executes multi-task CV inference."""

    def __init__(
        self,
        registry_path: Optional[Path] = None,
        index_dir: Optional[Path] = None,
        demo_mode: Optional[bool] = None,
    ) -> None:
        self.registry_path = registry_path or Path(os.getenv("VISIONFORGE_REGISTRY_PATH", "models/registry.json"))
        self.index_dir = index_dir or Path(os.getenv("VISIONFORGE_INDEX_DIR", "data/indices/dinov2"))
        env_demo = os.getenv("VISIONFORGE_DEMO_MODE", "false").strip().lower() in {"1", "true", "yes"}
        self.demo_mode = env_demo if demo_mode is None else bool(demo_mode)
        self.backend = os.getenv("VISIONFORGE_BACKEND", "auto").lower()
        self.registry = ModelRegistry(self.registry_path)
        self._sessions: Dict[str, Any] = {}
        self._labels: Dict[str, List[str]] = {}
        self._gallery_embeddings: Optional[np.ndarray] = None
        self._gallery_items: List[Dict[str, Any]] = []
        self._load_available()

    def _load_available(self) -> None:
        self._sessions.clear()
        for task in ("classification", "detection", "segmentation", "visual_recognition"):
            self._try_load_task(task)
        self._load_gallery()

    def _try_load_task(self, task: str) -> bool:
        meta = self.registry.get_active(task)
        if not meta:
            return False
        weights_path = Path(meta.get("weights_path", ""))
        labels_path = meta.get("labels_path")
        if labels_path and Path(labels_path).exists():
            try:
                self._labels[task] = json.loads(Path(labels_path).read_text(encoding="utf-8"))
            except Exception:
                pass
        if not weights_path.exists():
            return False
        if weights_path.suffix == ".onnx":
            try:
                import onnxruntime as ort

                providers = ["CPUExecutionProvider"]
                device_pref = os.getenv("VISIONFORGE_DEVICE", "auto").lower()
                if device_pref in {"cuda", "auto"} and "CUDAExecutionProvider" in ort.get_available_providers():
                    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
                self._sessions[task] = ort.InferenceSession(str(weights_path), providers=providers)
                logger.info("Loaded ONNX session for task=%s from %s", task, weights_path)
                return True
            except Exception as exc:
                logger.warning("Failed loading ONNX model for %s: %s", task, exc)
                return False
        return False

    def _load_gallery(self) -> None:
        emb_file = self.index_dir / "embeddings.npy"
        meta_file = self.index_dir / "metadata.json"
        if emb_file.exists() and meta_file.exists():
            try:
                self._gallery_embeddings = np.load(emb_file).astype(np.float32)
                meta = json.loads(meta_file.read_text(encoding="utf-8"))
                self._gallery_items = list(meta.get("items", []))
                logger.info("Loaded recognition gallery: %d items", len(self._gallery_items))
            except Exception as exc:
                logger.warning("Failed loading gallery index: %s", exc)

    def reload(self, task: Optional[str] = None) -> Dict[str, bool]:
        self.registry = ModelRegistry(self.registry_path)
        if task:
            self._sessions.pop(task, None)
            self._try_load_task(task)
        else:
            self._load_available()
        return self.readiness_map()

    def readiness_map(self) -> Dict[str, bool]:
        return {
            task: (task in self._sessions) or self.demo_mode
            for task in ("classification", "detection", "segmentation", "visual_recognition")
        }

    def list_models(self) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for task in ("classification", "detection", "segmentation", "visual_recognition"):
            meta = self.registry.get_active(task) or {}
            wpath = Path(meta.get("weights_path", "")) if meta.get("weights_path") else None
            out.append(
                {
                    "task": task,
                    "active_version": meta.get("version"),
                    "architecture": meta.get("architecture"),
                    "dataset": meta.get("dataset"),
                    "license": meta.get("license"),
                    "stage": meta.get("stage"),
                    "format": meta.get("format"),
                    "artifact_present": bool(wpath and wpath.exists()),
                    "loaded": task in self._sessions,
                    "demo_mode": self.demo_mode and (task not in self._sessions),
                    "metrics": meta.get("metrics", {}),
                }
            )
        return out

    @staticmethod
    def decode_image(image_bytes: bytes) -> np.ndarray:
        arr = np.frombuffer(image_bytes, dtype=np.uint8)
        img_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img_bgr is None or img_bgr.size == 0:
            raise ValueError("Unable to decode image bytes.")
        return img_bgr

    @staticmethod
    def _preprocess_chw(img_bgr: np.ndarray, size: Tuple[int, int]) -> np.ndarray:
        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (size[1], size[0]), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        norm = (resized - mean) / std
        return np.transpose(norm, (2, 0, 1))[None, ...]

    @staticmethod
    def _softmax(x: np.ndarray) -> np.ndarray:
        shifted = x - np.max(x)
        exp = np.exp(shifted)
        return exp / np.clip(exp.sum(), 1e-12, None)

    @staticmethod
    def _encode_png_base64(image_rgba_or_bgr: np.ndarray) -> str:
        ok, buf = cv2.imencode(".png", image_rgba_or_bgr)
        if not ok:
            raise RuntimeError("Failed encoding PNG mask")
        return base64.b64encode(buf.tobytes()).decode("ascii")

    def _color_histogram_embedding(self, img_bgr: np.ndarray, dim: int = 384) -> np.ndarray:
        """Deterministic visual descriptor for demo-mode similarity search (no weights)."""
        hsv = cv2.cvtColor(cv2.resize(img_bgr, (128, 128)), cv2.COLOR_BGR2HSV)
        h_hist = cv2.calcHist([hsv], [0], None, [64], [0, 180]).flatten()
        s_hist = cv2.calcHist([hsv], [1], None, [64], [0, 256]).flatten()
        v_hist = cv2.calcHist([hsv], [2], None, [64], [0, 256]).flatten()
        gray = cv2.cvtColor(cv2.resize(img_bgr, (16, 12)), cv2.COLOR_BGR2GRAY).flatten().astype(np.float32)
        vec = np.concatenate([h_hist, s_hist, v_hist, gray])[:dim].astype(np.float32)
        if vec.size < dim:
            vec = np.pad(vec, (0, dim - vec.size))
        norm = np.linalg.norm(vec)
        return vec / norm if norm > 1e-12 else vec

    def classify(self, img_bgr: np.ndarray, top_k: int = 5) -> Dict[str, Any]:
        t0 = time.perf_counter()
        h, w = img_bgr.shape[:2]
        meta = self.registry.get_active("classification") or {}
        labels = self._labels.get("classification", DEFAULT_IMAGENETTE_CLASSES)
        session = self._sessions.get("classification")

        if session is not None:
            size = tuple(meta.get("input_size", [256, 256]))
            inp = self._preprocess_chw(img_bgr, (int(size[0]), int(size[1])))
            logits = session.run(None, {session.get_inputs()[0].name: inp})[0][0]
            probs = self._softmax(logits)
            demo_used = False
        elif self.demo_mode:
            # Deterministic color/texture proxy score solely for UI/API demo inspection.
            emb = self._color_histogram_embedding(img_bgr, dim=len(labels))
            probs = self._softmax(emb * 5.0)
            demo_used = True
        else:
            raise ModelNotReadyError(
                "Classification model artifact is not loaded. Place ONNX weights at "
                f"{meta.get('weights_path', 'models/artifacts/classification/v1.0.0/model.onnx')} "
                "or set VISIONFORGE_DEMO_MODE=true for API/UI preview."
            )

        k = max(1, min(top_k, len(probs)))
        top_idx = np.argsort(-probs)[:k]
        preds = [
            {
                "label": labels[int(i)] if int(i) < len(labels) else f"class_{int(i)}",
                "confidence": round(float(probs[int(i)]), 4),
                "class_id": int(i),
            }
            for i in top_idx
        ]
        return {
            "task": "classification",
            "model_version": str(meta.get("version", "0.0.0")),
            "architecture": str(meta.get("architecture", "unknown")),
            "demo_mode": demo_used,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "image_size": [w, h],
            "predictions": preds,
        }

    def detect(self, img_bgr: np.ndarray, conf_threshold: float = 0.25) -> Dict[str, Any]:
        t0 = time.perf_counter()
        h, w = img_bgr.shape[:2]
        meta = self.registry.get_active("detection") or {}
        session = self._sessions.get("detection")

        detections: List[Dict[str, Any]] = []
        if session is not None:
            size = tuple(meta.get("input_size", [640, 640]))
            rgb = cv2.cvtColor(cv2.resize(img_bgr, (int(size[1]), int(size[0]))), cv2.COLOR_BGR2RGB)
            inp = np.transpose(rgb.astype(np.float32) / 255.0, (2, 0, 1))[None, ...]
            raw = session.run(None, {session.get_inputs()[0].name: inp})[0]
            # Handle standard Ultralytics [1, 84, 8400] output layout
            arr = raw[0] if raw.ndim == 3 else raw
            if arr.shape[0] < arr.shape[1]:
                arr = arr.T
            sx, sy = w / float(size[1]), h / float(size[0])
            boxes, scores, class_ids = [], [], []
            for row in arr:
                cx, cy, bw, bh = row[:4]
                cls_scores = row[4:]
                cid = int(np.argmax(cls_scores))
                conf = float(cls_scores[cid])
                if conf >= conf_threshold:
                    x1 = max(0.0, (cx - bw / 2.0) * sx)
                    y1 = max(0.0, (cy - bh / 2.0) * sy)
                    boxes.append([x1, y1, bw * sx, bh * sy])
                    scores.append(conf)
                    class_ids.append(cid)
            indices = cv2.dnn.NMSBoxes(boxes, scores, conf_threshold, 0.45) if boxes else []
            for idx_item in indices:
                idx = int(idx_item[0]) if isinstance(idx_item, (list, np.ndarray)) else int(idx_item)
                x, y, bw, bh = boxes[idx]
                detections.append(
                    {
                        "label": f"class_{class_ids[idx]}",
                        "confidence": round(scores[idx], 4),
                        "class_id": class_ids[idx],
                        "bbox": {
                            "x1": round(x, 1),
                            "y1": round(y, 1),
                            "x2": round(min(w, x + bw), 1),
                            "y2": round(min(h, y + bh), 1),
                        },
                    }
                )
            demo_used = False
        elif self.demo_mode:
            # OpenCV salient contour detector for transparent demo preview
            gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
            edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 50, 150)
            dilated = cv2.dilate(edges, np.ones((5, 5), np.uint8), iterations=2)
            contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            min_area = (w * h) * 0.015
            ranked = sorted(contours, key=cv2.contourArea, reverse=True)
            for idx, cnt in enumerate(ranked[:6]):
                area = cv2.contourArea(cnt)
                if area < min_area:
                    continue
                x, y, bw, bh = cv2.boundingRect(cnt)
                pseudo_conf = min(0.96, round(0.45 + 0.5 * (area / max(1.0, w * h)), 3))
                if pseudo_conf < conf_threshold:
                    continue
                detections.append(
                    {
                        "label": f"salient_region_{idx + 1}",
                        "confidence": pseudo_conf,
                        "class_id": idx,
                        "bbox": {"x1": float(x), "y1": float(y), "x2": float(x + bw), "y2": float(y + bh)},
                    }
                )
            demo_used = True
        else:
            raise ModelNotReadyError(
                "Detection model artifact is not loaded. Place ONNX weights at "
                f"{meta.get('weights_path', 'models/artifacts/detection/v1.0.0/model.onnx')} "
                "or set VISIONFORGE_DEMO_MODE=true for API/UI preview."
            )

        return {
            "task": "detection",
            "model_version": str(meta.get("version", "0.0.0")),
            "architecture": str(meta.get("architecture", "unknown")),
            "demo_mode": demo_used,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "image_size": [w, h],
            "count": len(detections),
            "detections": detections,
        }

    def segment(self, img_bgr: np.ndarray) -> Dict[str, Any]:
        t0 = time.perf_counter()
        h, w = img_bgr.shape[:2]
        meta = self.registry.get_active("segmentation") or {}
        class_names = ["foreground", "background", "boundary"]
        session = self._sessions.get("segmentation")

        if session is not None:
            size = tuple(meta.get("input_size", [512, 512]))
            inp = self._preprocess_chw(img_bgr, (int(size[0]), int(size[1])))
            logits = session.run(None, {session.get_inputs()[0].name: inp})[0][0]
            mask_small = np.argmax(logits, axis=0).astype(np.uint8)
            mask = cv2.resize(mask_small, (w, h), interpolation=cv2.INTER_NEAREST)
            demo_used = False
        elif self.demo_mode:
            # OpenCV edge/Otsu foreground-background-boundary mask for demo preview
            gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
            blur = cv2.GaussianBlur(gray, (5, 5), 0)
            _, fg = cv2.threshold(blur, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            grad = cv2.morphologyEx(fg, cv2.MORPH_GRADIENT, np.ones((7, 7), np.uint8))
            mask = np.where(fg == 1, 0, 1).astype(np.uint8)
            mask[grad > 0] = 2
            demo_used = True
        else:
            raise ModelNotReadyError(
                "Segmentation model artifact is not loaded. Place ONNX weights at "
                f"{meta.get('weights_path', 'models/artifacts/segmentation/v1.0.0/model.onnx')} "
                "or set VISIONFORGE_DEMO_MODE=true for API/UI preview."
            )

        rgba = np.zeros((h, w, 4), dtype=np.uint8)
        stats: List[Dict[str, Any]] = []
        total_px = float(max(1, h * w))
        unique_ids = sorted(int(c) for c in np.unique(mask))
        for cid in unique_ids:
            sel = mask == cid
            color_rgb = SEGMENT_PALETTE[cid % len(SEGMENT_PALETTE)]
            alpha = 185 if cid != 1 else 60
            # OpenCV imencode expects BGRA
            rgba[sel] = [color_rgb[2], color_rgb[1], color_rgb[0], alpha]
            stats.append(
                {
                    "class_id": cid,
                    "label": class_names[cid] if cid < len(class_names) else f"class_{cid}",
                    "area_pct": round(float(sel.sum()) / total_px * 100.0, 2),
                    "color_hex": SEGMENT_HEX[cid % len(SEGMENT_HEX)],
                }
            )

        return {
            "task": "segmentation",
            "model_version": str(meta.get("version", "0.0.0")),
            "architecture": str(meta.get("architecture", "unknown")),
            "demo_mode": demo_used,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "image_size": [w, h],
            "mask_png_base64": self._encode_png_base64(rgba),
            "classes": stats,
        }

    def recognize(self, img_bgr: np.ndarray, top_k: int = 5) -> Dict[str, Any]:
        t0 = time.perf_counter()
        meta = self.registry.get_active("visual_recognition") or {}
        session = self._sessions.get("visual_recognition")

        if session is not None:
            size = tuple(meta.get("input_size", [224, 224]))
            inp = self._preprocess_chw(img_bgr, (int(size[0]), int(size[1])))
            vec = session.run(None, {session.get_inputs()[0].name: inp})[0][0].astype(np.float32)
            norm = np.linalg.norm(vec)
            emb = vec / norm if norm > 1e-12 else vec
            demo_used = False
        elif self.demo_mode:
            emb = self._color_histogram_embedding(img_bgr, dim=384)
            demo_used = True
        else:
            raise ModelNotReadyError(
                "Visual recognition model artifact is not loaded. Place ONNX weights at "
                f"{meta.get('weights_path', 'models/artifacts/recognition/v1.0.0/model.onnx')} "
                "or set VISIONFORGE_DEMO_MODE=true for API/UI preview."
            )

        matches: List[Dict[str, Any]] = []
        if self._gallery_embeddings is not None and self._gallery_embeddings.shape[0] > 0:
            if self._gallery_embeddings.shape[1] == emb.shape[0]:
                sims = self._gallery_embeddings @ emb
                order = np.argsort(-sims)[: max(1, min(top_k, len(sims)))]
                for idx in order:
                    item = self._gallery_items[int(idx)]
                    matches.append(
                        {
                            "id": str(item.get("id", f"item_{int(idx)}")),
                            "label": str(item.get("label", "unknown")),
                            "similarity": round(float(sims[int(idx)]), 4),
                            "metadata": {"path": item.get("path", "")},
                        }
                    )
        elif demo_used:
            matches = [
                {
                    "id": "demo_hint",
                    "label": "gallery_empty_add_images_via_POST_/api/v1/index/add",
                    "similarity": 1.0,
                    "metadata": {"note": "Upload images to /api/v1/index/add to test live cosine similarity matching."},
                }
            ]

        return {
            "task": "visual_recognition",
            "model_version": str(meta.get("version", "0.0.0")),
            "architecture": str(meta.get("architecture", "unknown")),
            "demo_mode": demo_used,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "embedding_dim": int(emb.shape[0]),
            "embedding_preview": [round(float(v), 5) for v in emb[:12]],
            "matches": matches,
        }

    def add_to_gallery(self, img_bgr: np.ndarray, item_id: str, label: str) -> Dict[str, Any]:
        """Extract an embedding and append it to the in-memory + disk gallery index."""
        res = self.recognize(img_bgr, top_k=1)
        session = self._sessions.get("visual_recognition")
        if session is not None:
            meta = self.registry.get_active("visual_recognition") or {}
            size = tuple(meta.get("input_size", [224, 224]))
            inp = self._preprocess_chw(img_bgr, (int(size[0]), int(size[1])))
            vec = session.run(None, {session.get_inputs()[0].name: inp})[0][0].astype(np.float32)
            emb = vec / max(1e-12, float(np.linalg.norm(vec)))
        else:
            emb = self._color_histogram_embedding(img_bgr, dim=res["embedding_dim"])

        if self._gallery_embeddings is None or self._gallery_embeddings.size == 0:
            self._gallery_embeddings = emb[None, :]
        else:
            self._gallery_embeddings = np.vstack([self._gallery_embeddings, emb[None, :]])
        item = {"id": item_id, "label": label, "path": f"uploaded:{item_id}"}
        self._gallery_items.append(item)
        return {"id": item_id, "label": label, "gallery_size": len(self._gallery_items), "demo_mode": res["demo_mode"]}

    def gallery_items(self) -> List[Dict[str, Any]]:
        return list(self._gallery_items)
