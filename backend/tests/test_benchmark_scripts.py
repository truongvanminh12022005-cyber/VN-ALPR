"""Kiểm thử script đánh giá ALPR và script chuẩn bị ảnh benchmark (không cần nạp mô hình)."""

import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from backend.config import SAMPLES_DIR
from scripts.evaluate_alpr import (
    COLUMNS,
    check_quotas,
    compute_ap50,
    evaluate,
    format_table,
    load_ground_truth,
    match_detections,
    summarize,
    summarize_groups,
)
from scripts.prepare_benchmark import difference_hash, find_duplicate, pixelate_heads

HEADER = ",".join(COLUMNS)


def _plate(text: str, predicted: str | None, filename: str = "a.jpg", **extra) -> dict:
    return {
        "filename": filename,
        "text": text,
        "predicted": predicted or "",
        "detected": predicted is not None,
        "vehicle_type": "oto",
        "lines": "1",
        "lighting": "ngay",
        "tags": ["thuong"],
        **extra,
    }


class FakeRecognizer:
    """Trả về một khung cố định ở nửa trái ảnh 100x100 với chuỗi đọc sẵn."""

    def detect_plates(self, frame, conf_threshold):
        return [{"xmin": 0, "ymin": 0, "xmax": 50, "ymax": 20, "confidence": 0.9}]

    def read_plate_text(self, crop, conf_threshold):
        return "51G-4B660", 0.9


class TestEvaluateAlpr(unittest.TestCase):
    def _dataset(self, rows: list[str], labels: dict[str, str] | None = None) -> Path:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        (root / "images").mkdir()
        (root / "labels").mkdir()
        for name in ("a.jpg", "b.jpg"):
            cv2.imencode(".jpg", np.zeros((100, 100, 3), np.uint8))[1].tofile(
                root / "images" / name
            )
        (root / "ground_truth.csv").write_text("\n".join([HEADER, *rows]), encoding="utf-8")
        for name, content in (labels or {}).items():
            (root / "labels" / name).write_text(content, encoding="utf-8")
        return root

    def test_sample_ground_truth_is_valid(self) -> None:
        plates, errors, warnings = load_ground_truth(SAMPLES_DIR)
        self.assertEqual((errors, warnings), ([], []))
        self.assertTrue(all(plate["box"] for plate in plates))

    def test_boxes_are_assigned_left_to_right(self) -> None:
        root = self._dataset(
            ["a.jpg,51G-486.60,oto,2,ngay,thuong", "a.jpg,59-P1 547.02,xemay,2,ngay,nghieng|mo"],
            {"a.txt": "0 0.8 0.5 0.2 0.2\n0 0.2 0.5 0.2 0.2\n"},
        )
        plates, errors, _ = load_ground_truth(root)
        self.assertEqual(errors, [])
        self.assertEqual([plate["text"] for plate in plates], ["51G48660", "59P154702"])
        self.assertLess(plates[0]["box"][0], plates[1]["box"][0])
        self.assertEqual(plates[1]["tags"], ["nghieng", "mo"])

    def test_invalid_labels_are_reported(self) -> None:
        root = self._dataset(
            [
                "a.jpg,51G48660,xe hoi,1,ngay,thuong",
                "missing.jpg,51G48661,oto,1,ngay,thuong",
                "a.jpg,29MĐ12345,xemay,2,ngay,thuong",
                "b.jpg,51G48662,oto,1,ngay,thuong|mo",
                "b.jpg,51G48663,oto,1,ngay",
            ],
            {"b.txt": "0 0.5 0.5 0.1 0.1\n0 0.7 0.5 0.1 0.1\n"},
        )
        _, errors, _ = load_ground_truth(root)
        text = "\n".join(errors)
        for expected in ("xe hoi", "missing.jpg", "29MĐ12345", "'thuong' không", "đúng 6 cột"):
            self.assertIn(expected, text)
        self.assertIn("có 2 khung nhưng CSV có 1 biển", text)

    def test_warns_on_missing_boxes_and_repeated_vehicle(self) -> None:
        rows = [f"{name},51G48660,oto,1,ngay,thuong" for name in ("a.jpg", "b.jpg")]
        _, errors, warnings = load_ground_truth(self._dataset(rows))
        self.assertEqual(errors, [])
        self.assertEqual(len(warnings), 2)

    def test_matching_requires_iou_and_is_one_to_one(self) -> None:
        plates = [{"text": "A", "box": (0, 0, 10, 10)}, {"text": "B", "box": (1, 0, 11, 10)}]
        near = {"text": "B", "box": (1, 0, 11, 10)}
        far = {"text": "A", "box": (50, 50, 60, 60)}
        self.assertEqual(match_detections(plates, [near, far]), {1: 0})

    def test_matching_without_boxes_uses_closest_text(self) -> None:
        plates = [{"text": "51G48660", "box": None}, {"text": "59P154702", "box": None}]
        detections = [{"text": "59P154702", "box": None}, {"text": "51G4B660", "box": None}]
        self.assertEqual(match_detections(plates, detections), {0: 1, 1: 0})

    def test_summary_counts_missed_plate_as_fully_wrong(self) -> None:
        plates = [
            _plate("51G48660", "51G48660"),
            _plate("51G48661", "51G4B661"),
            _plate("51G48662", None, filename="b.jpg"),
        ]
        result = summarize(plates, {"a.jpg": 0.1, "b.jpg": 0.3})
        self.assertAlmostEqual(result["recall"], 2 / 3)
        self.assertAlmostEqual(result["cer_ocr"], 1 / 16)
        self.assertAlmostEqual(result["cer_e2e"], 9 / 24)
        self.assertAlmostEqual(result["exact"], 1 / 3)
        self.assertAlmostEqual(result["fps"], 2 / 0.4)
        self.assertIsNone(summarize(plates[2:], {"b.jpg": 0.3})["cer_ocr"])

    def test_groups_count_multi_tag_plate_in_each_tag(self) -> None:
        plates = [_plate("51G48660", "51G48660", tags=["nghieng", "mo"]), _plate("51G48661", None)]
        groups = dict(summarize_groups(plates, {"a.jpg": 0.1}))
        self.assertEqual(groups["difficulty=nghieng"]["recall"], 1.0)
        self.assertEqual(groups["difficulty=mo"]["recall"], 1.0)
        self.assertEqual(groups["difficulty=thuong"]["recall"], 0.0)
        self.assertNotIn("lighting=dem", groups)

    def test_evaluate_runs_pipeline_and_records_time(self) -> None:
        root = self._dataset(
            ["a.jpg,51G-486.60,oto,1,ngay,thuong", "b.jpg,51G-486.61,oto,1,dem,mo"],
            {"a.txt": "0 0.25 0.1 0.5 0.2", "b.txt": "0 0.8 0.8 0.2 0.2"},
        )
        plates, errors, _ = load_ground_truth(root)
        self.assertEqual(errors, [])
        detections_by_image: dict[str, list[dict]] = {}
        seconds = evaluate(
            FakeRecognizer(),
            plates,
            0.6,
            0.5,
            detections_out=detections_by_image,
        )
        self.assertEqual(set(seconds), {"a.jpg", "b.jpg"})
        self.assertEqual([plate["predicted"] for plate in plates], ["51G4B660", ""])

        # Ảnh a khớp 1 TP, ảnh b dự đoán lệch vị trí (1 FP) -> Precision = 0.5, Recall = 0.5
        stats = summarize(plates, seconds, detections_by_image=detections_by_image)
        self.assertAlmostEqual(stats["precision"], 0.5)
        self.assertAlmostEqual(stats["recall"], 0.5)
        self.assertIsNotNone(stats["map50"])
        self.assertGreater(stats["map50"], 0.0)
        table = format_table(summarize_groups(plates, seconds, detections_by_image))
        self.assertIn("Precision", table)
        self.assertIn("mAP@0.5", table)

    def test_compute_ap50_and_quota_check(self) -> None:
        self.assertIsNone(compute_ap50(0, []))
        self.assertEqual(compute_ap50(2, []), 0.0)
        self.assertAlmostEqual(compute_ap50(2, [(0.95, True), (0.85, True)]), 1.0)
        # TP ở conf cao nhất (0.9 -> P=1.0, R=0.5), FP ở 0.8 (P=0.5, R=0.5), TP ở 0.7 (P=2/3, R=1.0)
        ap = compute_ap50(2, [(0.9, True), (0.8, False), (0.7, True)])
        self.assertAlmostEqual(ap, 0.5 * 1.0 + 0.5 * (2 / 3), places=4)

        sample_plates, errors, _ = load_ground_truth(SAMPLES_DIR)
        self.assertEqual(errors, [])
        quotas = check_quotas(sample_plates)
        self.assertTrue(len(quotas) >= 8)
        self.assertTrue(any(not item["met"] for item in quotas))


class TestPrepareBenchmark(unittest.TestCase):
    def setUp(self) -> None:
        paths = sorted(SAMPLES_DIR.glob("*.jpg"))
        self.images = [cv2.imread(str(path)) for path in paths]

    def test_near_duplicate_is_found_and_other_scene_is_not(self) -> None:
        first, second = self.images[:2]
        known = {"first": difference_hash(first)}
        brighter = cv2.convertScaleAbs(cv2.resize(first, None, fx=0.5, fy=0.5), beta=15)
        self.assertEqual(find_duplicate(difference_hash(brighter), known, 5), "first")
        self.assertIsNone(find_duplicate(difference_hash(second), known, 5))

    def _changed_rows(self, person: tuple[int, int, int, int]) -> tuple[int, int]:
        image = self.images[0].copy()
        pixelate_heads(image, [person])
        rows, cols = np.nonzero((image != self.images[0]).any(axis=2))
        self.assertGreaterEqual(cols.min(), person[0])
        self.assertLess(cols.max(), person[2])
        return int(rows.min()), int(rows.max())

    def test_pixelate_full_body_only_changes_head(self) -> None:
        first, last = self._changed_rows((100, 100, 250, 400))
        self.assertGreaterEqual(first, 100)
        self.assertLess(last, 200)

    def test_pixelate_head_and_shoulders_changes_whole_box(self) -> None:
        _, last = self._changed_rows((100, 100, 400, 400))
        self.assertGreater(last, 390)


if __name__ == "__main__":
    unittest.main()
