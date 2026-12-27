"""Kiểm thử tiền xử lý ảnh và định tuyến Flask Web (tự động chạy khi môi trường có đủ thư viện)."""

import importlib.util
import io
import tempfile
import unittest
from pathlib import Path

import numpy as np

HAS_CV2 = importlib.util.find_spec("cv2") is not None
HAS_FLASK = (
    HAS_CV2
    and importlib.util.find_spec("flask") is not None
    and importlib.util.find_spec("pandas") is not None
)


@unittest.skipUnless(HAS_CV2, "Cần cài đặt opencv-python để chạy kiểm thử tiền xử lý ảnh")
class TestImagePreprocessing(unittest.TestCase):
    def test_enhance_and_deskew_image(self) -> None:
        from backend.core.preprocessing import compute_skew, deskew, enhance_plate_image

        blank = np.zeros((80, 200, 3), dtype=np.uint8)
        enhanced = enhance_plate_image(blank)
        self.assertEqual(enhanced.shape, (80, 200, 3))
        self.assertEqual(compute_skew(blank), 0.0)
        rotated = deskew(blank, change_contrast=True)
        self.assertEqual(rotated.shape, (80, 200, 3))


class _DummyRecognizer:
    """Bộ nhận diện giả lập phục vụ kiểm thử nhanh các endpoint Flask Web."""

    model_general = None

    def detect_plates(self, frame: np.ndarray, conf_threshold: float = 0.6) -> list[dict]:
        h, w = frame.shape[:2]
        return [
            {
                "xmin": 10,
                "ymin": 10,
                "xmax": min(w, 180),
                "ymax": min(h, 90),
                "confidence": 0.95,
            }
        ]

    def read_plate_text(
        self,
        crop_img: np.ndarray,
        conf_threshold: float = 0.5,
        preprocess: bool = False,
        aspect_threshold: float = 0.45,
    ) -> tuple[str, float]:
        return "63E-00006", 0.92


@unittest.skipUnless(HAS_FLASK, "Cần cài đặt flask, opencv-python và pandas để kiểm thử Web routes")
class TestWebAppRoutes(unittest.TestCase):
    def test_core_routes_and_image_detection_api(self) -> None:
        import cv2

        from backend.web.app import create_app

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            upload_dir = tmp_path / "uploads"
            history_csv = tmp_path / "history.csv"
            exempt_csv = tmp_path / "exempt.csv"
            exempt_csv.write_text("bien_so,ghi_chu\n29A12345,Xe công vụ\n", encoding="utf-8")

            app = create_app(
                recognizer=_DummyRecognizer(),  # type: ignore[arg-type]
                upload_dir=upload_dir,
                exempt_csv=exempt_csv,
                history_csv=history_csv,
            )
            client = app.test_client()

            for route in ("/", "/realtime", "/history", "/stats", "/upload_image", "/upload_video"):
                resp = client.get(route)
                self.assertEqual(resp.status_code, 200, f"Lỗi GET {route}")

            # Kiểm tra API phát hiện ảnh
            sample_img = np.full((120, 240, 3), 200, dtype=np.uint8)
            ok, encoded = cv2.imencode(".jpg", sample_img)
            self.assertTrue(ok)
            api_resp = client.post(
                "/api/detect_image",
                data={"file": (io.BytesIO(encoded.tobytes()), "test_plate.jpg")},
                content_type="multipart/form-data",
            )
            self.assertEqual(api_resp.status_code, 200)
            payload = api_resp.get_json()
            self.assertTrue(payload["success"])
            self.assertEqual(payload["plate"], "63E-00006")

            # Kiểm tra chặn path traversal ở /video/<filename>
            bad_video = client.get("/video/..%2Fconfig.py")
            self.assertIn(bad_video.status_code, (400, 404))


if __name__ == "__main__":
    unittest.main()
