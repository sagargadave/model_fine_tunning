"""API & inference engine tests (FastAPI client tests run when fastapi/httpx are installed)."""

from __future__ import annotations

import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from visionforge.api.engine import ModelNotReadyError, VisionInferenceEngine


class TestInferenceEngine(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="vf_test_eng_"))
        canvas = np.full((240, 320, 3), 25, dtype=np.uint8)
        cv2.rectangle(canvas, (40, 40), (140, 180), (240, 180, 60), -1)
        cv2.circle(canvas, (230, 120), 45, (40, 190, 250), -1)
        self.img = canvas
        ok, buf = cv2.imencode(".png", canvas)
        assert ok
        self.img_bytes = buf.tobytes()

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_strict_mode_rejects_missing_weights(self) -> None:
        eng = VisionInferenceEngine(
            registry_path=self.tmp / "registry.json",
            index_dir=self.tmp / "idx",
            demo_mode=False,
        )
        with self.assertRaises(ModelNotReadyError):
            eng.classify(self.img)

    def test_demo_mode_all_four_tasks_and_gallery(self) -> None:
        eng = VisionInferenceEngine(
            registry_path=self.tmp / "registry.json",
            index_dir=self.tmp / "idx",
            demo_mode=True,
        )
        cls_res = eng.classify(self.img, top_k=3)
        self.assertTrue(cls_res["demo_mode"])
        self.assertEqual(len(cls_res["predictions"]), 3)

        det_res = eng.detect(self.img, conf_threshold=0.2)
        self.assertTrue(det_res["demo_mode"])
        self.assertGreaterEqual(det_res["count"], 1)

        seg_res = eng.segment(self.img)
        self.assertTrue(seg_res["demo_mode"])
        self.assertTrue(len(seg_res["mask_png_base64"]) > 50)

        eng.add_to_gallery(self.img, "ref_01", "geometric_scene")
        rec_res = eng.recognize(self.img, top_k=3)
        self.assertEqual(rec_res["embedding_dim"], 384)
        self.assertEqual(rec_res["matches"][0]["id"], "ref_01")
        self.assertAlmostEqual(rec_res["matches"][0]["similarity"], 1.0, places=3)


class TestFastAPIEndpoints(unittest.TestCase):
    def test_http_routes_if_fastapi_available(self) -> None:
        try:
            from fastapi.testclient import TestClient
            from visionforge.api.main import create_app
        except ImportError:
            self.skipTest("fastapi / httpx not installed in this Python environment")

        tmp = Path(tempfile.mkdtemp(prefix="vf_test_api_"))
        try:
            eng = VisionInferenceEngine(
                registry_path=tmp / "registry.json",
                index_dir=tmp / "idx",
                demo_mode=True,
            )
            client = TestClient(create_app(eng))
            self.assertEqual(client.get("/health").status_code, 200)
            self.assertEqual(client.get("/api/v1/models").status_code, 200)

            canvas = np.full((128, 128, 3), 50, dtype=np.uint8)
            cv2.circle(canvas, (64, 64), 30, (255, 200, 0), -1)
            _, buf = cv2.imencode(".png", canvas)
            files = {"file": ("test.png", buf.tobytes(), "image/png")}
            resp = client.post("/api/v1/analyze", files=files)
            self.assertEqual(resp.status_code, 200)
            body = resp.json()
            self.assertTrue(body["demo_mode"])
            self.assertIsNotNone(body["classification"])
            self.assertIsNotNone(body["detection"])
            self.assertIsNotNone(body["segmentation"])
            self.assertIsNotNone(body["visual_recognition"])
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
