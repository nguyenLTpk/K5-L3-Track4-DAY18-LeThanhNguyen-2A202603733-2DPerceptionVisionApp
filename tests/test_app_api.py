"""Kiểm API của app với model thật. Tự bỏ qua nếu chưa có models/final.pt hoặc thiếu thư viện."""
import io
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

try:
    from fastapi.testclient import TestClient
    from PIL import Image

    import app as app_module
    READY = (ROOT / "models" / "final.pt").exists()
except ImportError:
    READY = False


@unittest.skipUnless(READY, "cần models/final.pt và các thư viện trong requirements.txt")
class AppApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app_module.app)

    def test_config_uses_locked_threshold(self):
        cfg = self.client.get("/api/config").json()
        locked = float((ROOT / "models" / "conf.txt").read_text(encoding="utf-8-sig"))
        self.assertAlmostEqual(cfg["default_conf"], locked)
        self.assertTrue(cfg["samples"])

    def test_sample_prediction_counts_match_boxes(self):
        name = self.client.get("/api/config").json()["samples"][0]
        data = self.client.post("/api/predict", data={"sample_name": name}).json()
        self.assertEqual(data["summary"]["total_items"], len(data["boxes"]))
        self.assertTrue(data["image_b64"].startswith("data:image/jpeg;base64,"))

    def test_blank_image_reports_nothing(self):
        buf = io.BytesIO()
        Image.new("RGB", (320, 240), (128, 128, 128)).save(buf, format="PNG")
        data = self.client.post("/api/predict", files={"file": ("blank.png", buf.getvalue())}).json()
        self.assertEqual(data["summary"]["total_items"], 0)
        self.assertFalse(data["summary"]["contaminated"])

    def test_bad_inputs_return_4xx(self):
        self.assertEqual(self.client.post("/api/predict", files={"file": ("a.jpg", b"not an image")}).status_code, 400)
        self.assertEqual(self.client.post("/api/predict", data={"sample_name": "../../README.md"}).status_code, 404)
        self.assertEqual(self.client.post("/api/predict").status_code, 400)
        self.assertEqual(self.client.post("/api/predict-video", files={"file": ("a.mp4", b"not a video")}).status_code, 400)


if __name__ == "__main__":
    unittest.main()
