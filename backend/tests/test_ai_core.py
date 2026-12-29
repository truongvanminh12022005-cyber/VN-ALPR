"""Kiểm thử đơn vị cho các cải tiến AI/CORE: lọc mờ, padding ROI, deskew và Character NMS."""

import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from backend.core.plate_utils import character_level_nms, sort_plate_characters

HAS_CV2 = importlib.util.find_spec("cv2") is not None
HAS_OCR_DEPS = (
    HAS_CV2
    and importlib.util.find_spec("torch") is not None
    and importlib.util.find_spec("ultralytics") is not None
)


class TestCharacterLevelNMS(unittest.TestCase):
    def test_two_boxes_same_center_keeps_higher_conf(self) -> None:
        detections = [
            {"char": "A", "cx": 115.0, "cy": 70.0, "conf": 0.78, "bbox": [100, 50, 130, 90]},
            {"char": "A", "cx": 115.0, "cy": 70.0, "conf": 0.93, "bbox": [100, 50, 130, 90]},
            {"char": "B", "cx": 155.0, "cy": 70.0, "conf": 0.88, "bbox": [140, 50, 170, 90]},
        ]
        result = character_level_nms(detections, center_tolerance=2.0)
        self.assertEqual(len(result), 2)
        self.assertEqual(result[0]["char"], "A")
        self.assertAlmostEqual(result[0]["conf"], 0.93)
        self.assertEqual(result[0]["bbox"], [100, 50, 130, 90])
        self.assertEqual(result[1]["char"], "B")

    def test_multiple_boxes_same_center_keeps_highest_conf(self) -> None:
        detections = [
            {"char": "5", "cx": 50.0, "cy": 30.0, "conf": 0.65},
            {"char": "5", "cx": 50.0, "cy": 30.0, "conf": 0.95},
            {"char": "5", "cx": 50.0, "cy": 30.0, "conf": 0.85},
        ]
        result = character_level_nms(detections, center_tolerance=1.0)
        self.assertEqual(len(result), 1)
        self.assertAlmostEqual(result[0]["conf"], 0.95)

    def test_distinct_centers_keeps_all(self) -> None:
        detections = [
            {"char": "5", "cx": 20.0, "cy": 40.0, "conf": 0.90},
            {"char": "1", "cx": 50.0, "cy": 40.0, "conf": 0.85},
            {"char": "G", "cx": 80.0, "cy": 40.0, "conf": 0.92},
        ]
        result = character_level_nms(detections, center_tolerance=2.0)
        self.assertEqual(len(result), 3)
        self.assertEqual({item["char"] for item in result}, {"5", "1", "G"})

    def test_different_labels_same_center_keeps_winner_fields(self) -> None:
        detections = [
            {"char": "8", "cx": 100.0, "cy": 50.0, "conf": 0.72, "bbox": [85, 30, 115, 70]},
            {"char": "B", "cx": 100.0, "cy": 50.0, "conf": 0.91, "bbox": [92, 42, 108, 58]},
        ]
        # Kiểm chứng NMS theo tâm chứ không phải IoU (hai hộp khác kích thước nhưng cùng tâm)
        result = character_level_nms(detections, center_tolerance=0.0)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0], detections[1])

    def test_tolerance_and_invalid_values(self) -> None:
        detections = [
            {"char": "A", "cx": 100.0, "cy": 50.0, "conf": 0.90},
            {"char": "A", "cx": 100.6, "cy": 50.5, "conf": 0.75},
            {"char": "1", "cx": 108.0, "cy": 50.0, "conf": 0.80},
        ]
        result = character_level_nms(detections, center_tolerance=1.5)
        self.assertEqual(len(result), 2)
        self.assertEqual([item["char"] for item in result], ["A", "1"])

        with self.assertRaises(ValueError):
            character_level_nms(detections, center_tolerance=-0.1)
        with self.assertRaises(ValueError):
            character_level_nms(detections, center_tolerance=float("nan"))
        with self.assertRaises(ValueError):
            character_level_nms(detections, center_tolerance=True)  # type: ignore[arg-type]

    def test_sort_plate_characters_applies_nms_after_valid_filter(self) -> None:
        chars = [
            {"char": "5", "cx": 20.0, "cy": 25.0, "conf": 0.90},
            {"char": "1", "cx": 50.0, "cy": 25.0, "conf": 0.80},
            {"char": "1", "cx": 50.2, "cy": 25.1, "conf": 0.94},
            {"char": "O", "cx": 80.0, "cy": 25.0, "conf": 0.99},  # Không hợp lệ -> lọc trước NMS
            {"char": "0", "cx": 80.0, "cy": 25.0, "conf": 0.86},
        ]
        plate, avg_conf = sort_plate_characters(chars, height=50, width=200)
        self.assertEqual(plate, "510")
        self.assertAlmostEqual(avg_conf, (0.90 + 0.94 + 0.86) / 3.0, places=4)

    def test_sort_plate_characters_preserves_special_vn_with_nms(self) -> None:
        chars = [
            {"char": "5", "cx": 10.0, "cy": 25.0, "conf": 0.90},
            {"char": "1", "cx": 30.0, "cy": 25.0, "conf": 0.90},
            {"char": "R", "cx": 50.0, "cy": 25.0, "conf": 0.80},
            {"char": "R", "cx": 50.3, "cy": 25.0, "conf": 0.95},
            {"char": "M", "cx": 70.0, "cy": 25.0, "conf": 0.92},
        ]
        plate, avg_conf = sort_plate_characters(
            chars, height=50, width=200, allow_special_vn=True
        )
        self.assertEqual(plate, "51RM")
        self.assertAlmostEqual(avg_conf, (0.90 + 0.90 + 0.95 + 0.92) / 4.0, places=4)


@unittest.skipUnless(HAS_CV2, "Cần cài đặt opencv-python để kiểm thử lọc mờ")
class TestBlurDetection(unittest.TestCase):
    @staticmethod
    def _make_sharp_checkerboard() -> tuple[np.ndarray, np.ndarray]:
        grid = np.indices((160, 160)).sum(axis=0) // 8
        gray = ((grid % 2) * 255).astype(np.uint8)
        bgr = np.stack([gray, gray, gray], axis=-1)
        return gray, bgr

    def test_sharp_image_returns_false(self) -> None:
        from backend.core.preprocessing import is_blurry_frame

        gray, bgr = self._make_sharp_checkerboard()
        self.assertFalse(is_blurry_frame(bgr, threshold=100.0))
        self.assertFalse(is_blurry_frame(gray, threshold=100.0))

    def test_blurry_image_and_equal_threshold_boundary(self) -> None:
        import cv2

        from backend.core.preprocessing import is_blurry_frame

        _, sharp_bgr = self._make_sharp_checkerboard()
        blurred = cv2.GaussianBlur(sharp_bgr, (25, 25), 0)
        uniform = np.full((120, 120, 3), 128, dtype=np.uint8)

        self.assertTrue(is_blurry_frame(blurred, threshold=100.0))
        self.assertTrue(is_blurry_frame(uniform, threshold=100.0))
        self.assertFalse(is_blurry_frame(uniform, threshold=0.0))

    def test_invalid_inputs_raise_value_error(self) -> None:
        from backend.core.preprocessing import is_blurry_frame

        invalid_frames = [
            None,
            np.array([], dtype=np.uint8),
            "not-an-image",
            np.zeros((100,), dtype=np.uint8),
            np.zeros((10, 10, 2), dtype=np.uint8),
            np.zeros((2, 10, 10, 3), dtype=np.uint8),
            np.zeros((10, 10), dtype=object),
        ]
        for frame in invalid_frames:
            with self.assertRaises(ValueError):
                is_blurry_frame(frame, threshold=100.0)  # type: ignore[arg-type]

        valid_frame = np.zeros((20, 20), dtype=np.uint8)
        for bad_threshold in (float("nan"), float("inf"), -1.0, True):
            with self.assertRaises(ValueError):
                is_blurry_frame(valid_frame, threshold=bad_threshold)  # type: ignore[arg-type]


@unittest.skipUnless(HAS_CV2, "Cần cài đặt opencv-python để kiểm thử padding ROI")
class TestROIPadding(unittest.TestCase):
    def test_center_roi_expands_by_configured_ratio(self) -> None:
        from backend.core.preprocessing import crop_plate_roi, pad_bbox

        frame = np.arange(300 * 400 * 3, dtype=np.uint8).reshape((300, 400, 3))
        original = frame.copy()

        self.assertEqual(
            pad_bbox(100, 80, 200, 140, 400, 300, padding_ratio=0.05),
            (95, 77, 205, 143),
        )
        crop_5 = crop_plate_roi(frame, 100, 80, 200, 140, padding_ratio=0.05)
        crop_10 = crop_plate_roi(frame, 100, 80, 200, 140, padding_ratio=0.10)
        self.assertEqual(crop_5.shape, (66, 110, 3))
        self.assertEqual(crop_10.shape, (72, 120, 3))

        crop_5[:] = 0
        self.assertTrue(np.array_equal(frame, original))

    def test_edge_clamping(self) -> None:
        from backend.core.preprocessing import crop_plate_roi, pad_bbox

        frame = np.zeros((200, 300, 3), dtype=np.uint8)
        self.assertEqual(pad_bbox(0, 0, 80, 40, 300, 200, padding_ratio=0.10), (0, 0, 88, 44))
        self.assertEqual(
            pad_bbox(220, 160, 300, 200, 300, 200, padding_ratio=0.10),
            (212, 156, 300, 200),
        )
        self.assertEqual(
            crop_plate_roi(frame, 220, 160, 300, 200, padding_ratio=0.10).shape,
            (44, 88, 3),
        )

    def test_small_roi_and_invalid_inputs(self) -> None:
        from backend.core.preprocessing import crop_plate_roi, pad_bbox

        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        px1, py1, px2, py2 = pad_bbox(40, 40, 50, 50, 100, 100, padding_ratio=0.05)
        self.assertEqual((px1, py1, px2, py2), (39, 39, 51, 51))

        for args in (
            (50, 40, 50, 60, 100, 100, 0.05),
            (10, 10, 30, 30, 100, 100, -0.05),
            (float("nan"), 10, 30, 30, 100, 100, 0.05),
            (10, 10, float("inf"), 30, 100, 100, 0.05),
            (True, 10, 30, 30, 100, 100, 0.05),
        ):
            with self.assertRaises(ValueError):
                pad_bbox(*args)  # type: ignore[arg-type]

        with self.assertRaises(ValueError):
            crop_plate_roi(frame, 120, 10, 150, 40, padding_ratio=0.05)
        with self.assertRaises(ValueError):
            crop_plate_roi(np.array([], dtype=np.uint8), 0, 0, 10, 10)


@unittest.skipUnless(HAS_CV2, "Cần cài đặt opencv-python để kiểm thử lọc mờ trong luồng web")
class TestPipelineBlurFiltering(unittest.TestCase):
    def test_realtime_and_video_skip_blurry_frames(self) -> None:
        import cv2

        from backend.web.services import process_realtime_frame, process_video_file

        class _CountingRecognizer:
            model_general = None

            def __init__(self) -> None:
                self.calls = 0

            def detect_plates(self, frame: np.ndarray, conf_threshold: float = 0.6) -> list[dict]:
                self.calls += 1
                return []

        rec = _CountingRecognizer()
        blurry = np.full((120, 240, 3), 128, dtype=np.uint8)
        status: dict = {"plate": "---"}
        out_frame = process_realtime_frame(rec, blurry, status, {})  # type: ignore[arg-type]
        self.assertEqual(out_frame.shape, blurry.shape)
        self.assertEqual(rec.calls, 0)
        self.assertEqual(status["plate"], "---")

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            video_path = tmp_path / "blurry.avi"
            writer = cv2.VideoWriter(
                str(video_path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (240, 120)
            )
            for _ in range(10):
                writer.write(blurry)
            writer.release()

            plates, _msg, proc_name, _meta = process_video_file(
                rec,  # type: ignore[arg-type]
                video_path=video_path,
                upload_dir=tmp_path / "uploads",
            )
            self.assertIsNotNone(proc_name)
            self.assertEqual(plates, [])
            self.assertEqual(rec.calls, 0)


class _FakeXYXY:
    def __init__(self, coords: list[float]) -> None:
        self._coords = coords

    def tolist(self) -> list[float]:
        return list(self._coords)


class _FakeBox:
    def __init__(self, cls_id: int, conf: float, coords: list[float]) -> None:
        self.cls = [cls_id]
        self.conf = [conf]
        self.xyxy = [_FakeXYXY(coords)]


class _FakeResult:
    def __init__(self, boxes: list[_FakeBox]) -> None:
        self.boxes = boxes


class _FakeOCRModel:
    def __init__(self, names: dict[int, str], boxes: list[_FakeBox], events: list[str]) -> None:
        self.names = names
        self._boxes = boxes
        self._events = events
        self.last_input = None

    def __call__(self, img, verbose: bool = False, conf: float = 0.5):
        self._events.append("ocr")
        self.last_input = img
        return [_FakeResult(self._boxes)]


@unittest.skipUnless(HAS_OCR_DEPS, "Cần opencv, numpy, torch và ultralytics để test deskew")
class TestDeskewOption(unittest.TestCase):
    def _build_recognizer(self, events: list[str]):
        from backend.core.recognizer import PlateRecognizer

        recognizer = PlateRecognizer.__new__(PlateRecognizer)
        boxes = [
            _FakeBox(0, 0.78, [10, 10, 30, 40]),
            _FakeBox(0, 0.93, [10, 10, 30, 40]),  # Trùng tâm với hộp 0.78 -> giữ 0.93
            _FakeBox(1, 0.88, [45, 10, 65, 40]),
        ]
        recognizer.model_ocr = _FakeOCRModel({0: "A", 1: "5"}, boxes, events)
        return recognizer

    def test_use_deskew_false_and_default_skip_deskew(self) -> None:
        events: list[str] = []
        recognizer = self._build_recognizer(events)
        crop = np.zeros((50, 160, 3), dtype=np.uint8)

        with patch("backend.core.recognizer.deskew") as mock_deskew:
            plate_false, avg_conf = recognizer.read_plate_text(
                crop, conf_threshold=0.5, use_deskew=False
            )
            plate_default, _ = recognizer.read_plate_text(crop, conf_threshold=0.5)

        mock_deskew.assert_not_called()
        self.assertEqual(events, ["ocr", "ocr"])
        self.assertEqual(plate_false, "A5")
        self.assertEqual(plate_default, "A5")
        self.assertAlmostEqual(avg_conf, (0.93 + 0.88) / 2.0, places=4)

    def test_use_deskew_true_runs_deskew_then_enhance_then_ocr(self) -> None:
        events: list[str] = []
        recognizer = self._build_recognizer(events)
        crop = np.zeros((50, 160, 3), dtype=np.uint8)
        deskewed = np.ones((50, 160, 3), dtype=np.uint8)

        def fake_deskew(img):
            events.append("deskew")
            return deskewed

        def fake_enhance(img):
            events.append("enhance")
            return img

        with (
            patch("backend.core.recognizer.deskew", side_effect=fake_deskew) as mock_deskew,
            patch("backend.core.recognizer.enhance_plate_image", side_effect=fake_enhance),
        ):
            plate, _ = recognizer.read_plate_text(
                crop,
                conf_threshold=0.5,
                preprocess=True,
                use_deskew=True,
                apply_vn_rules=True,
            )

        mock_deskew.assert_called_once_with(crop)
        self.assertEqual(events, ["deskew", "enhance", "ocr"])
        self.assertIs(recognizer.model_ocr.last_input, deskewed)
        self.assertEqual(plate, "A5")

    def test_compute_skew_real_lines_and_center_threshold_edge_case(self) -> None:
        import cv2

        from backend.core.preprocessing import compute_skew, deskew

        canvas = np.zeros((100, 220, 3), dtype=np.uint8)
        cv2.line(canvas, (15, 25), (205, 55), (255, 255, 255), 3)
        cv2.line(canvas, (15, 65), (205, 95), (255, 255, 255), 3)
        angle = compute_skew(canvas)
        self.assertGreater(abs(angle), 1.0)
        self.assertLessEqual(abs(angle), 30.0)
        self.assertEqual(deskew(canvas).shape, canvas.shape)

        top_only = np.zeros((100, 220, 3), dtype=np.uint8)
        cv2.line(top_only, (10, 2), (210, 6), (255, 255, 255), 2)
        self.assertEqual(compute_skew(top_only, center_threshold=1), 0.0)


if __name__ == "__main__":
    unittest.main()
