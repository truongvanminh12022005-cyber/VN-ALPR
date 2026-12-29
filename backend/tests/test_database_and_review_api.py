"""Kiểm thử tích hợp tầng CSDL SQLite (SQLAlchemy 2.0), API đa biển số và quy trình duyệt."""

from __future__ import annotations

import csv
import importlib.util
import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from backend.core.database import DatabaseManager, resolve_database_url
from backend.core.violation import HISTORY_COLUMNS

HAS_CV2 = importlib.util.find_spec("cv2") is not None
HAS_OPENPYXL = importlib.util.find_spec("openpyxl") is not None
HAS_WEB_STACK = (
    HAS_CV2
    and importlib.util.find_spec("flask") is not None
    and importlib.util.find_spec("pandas") is not None
)


class _MultiPlateDummyRecognizer:
    """Bộ nhận diện giả lập trả về 3 biển số trên cùng 1 khung hình (gồm cả ca tin cậy thấp)."""

    model_general = None

    def detect_plates(self, frame: np.ndarray, conf_threshold: float = 0.6) -> list[dict]:
        h, w = frame.shape[:2]
        return [
            {
                "xmin": 10,
                "ymin": 10,
                "xmax": min(w, 190),
                "ymax": min(h, 70),
                "confidence": 0.96,
            },
            {
                "xmin": 210,
                "ymin": 10,
                "xmax": min(w, 390),
                "ymax": min(h, 70),
                "confidence": 0.91,
            },
            {
                "xmin": 410,
                "ymin": 10,
                "xmax": min(w, 580),
                "ymax": min(h, 70),
                "confidence": 0.78,
            },
        ]

    def read_plate_text(
        self,
        crop_img: np.ndarray,
        conf_threshold: float = 0.5,
        preprocess: bool = False,
        aspect_threshold: float = 0.45,
    ) -> tuple[str, float]:
        # Phân biệt 3 vùng biển dựa theo mức sáng trung bình đã vẽ trong ảnh test
        mean_val = float(crop_img.mean()) if crop_img.size > 0 else 0.0
        if mean_val < 90:
            return "29A-12345", 0.94  # Biển rõ + nằm trong danh sách xe miễn phạt
        if mean_val < 170:
            return "30H-88888", 0.88  # Biển rõ + xe thường
        return "51G-486", 0.48  # Biển mờ / dưới ngưỡng tin cậy -> needs_review = True


def _build_three_zone_image() -> np.ndarray:
    """Tạo ảnh kiểm thử 3 vùng sáng có vân sắc nét (không bị lọc mờ) cho 3 biển số giả lập."""
    img = np.zeros((120, 600, 3), dtype=np.uint8)
    grid = (((np.indices((120, 600)).sum(axis=0) // 4) % 2) * 2 - 1) * 10
    img[:, 0:200] = (50 + grid[:, 0:200])[..., None].astype(np.uint8)
    img[:, 200:400] = (130 + grid[:, 200:400])[..., None].astype(np.uint8)
    img[:, 400:600] = (220 + grid[:, 400:600])[..., None].astype(np.uint8)
    return img


class TestDatabaseLayer(unittest.TestCase):
    def test_database_url_resolution_default_and_env_override(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("DATABASE_URL", None)
            default_url = resolve_database_url()
            self.assertTrue(default_url.startswith("sqlite:///"))

        with mock.patch.dict(
            os.environ,
            {"DATABASE_URL": "postgres://user:pass@localhost:5432/vn_alpr"},
            clear=False,
        ):
            self.assertEqual(
                resolve_database_url(),
                "postgresql://user:pass@localhost:5432/vn_alpr",
            )

    def test_sqlite_tables_seed_exempt_and_export_csv_excel(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            db_url = f"sqlite:///{(tmp_path / 'test_alpr.db').as_posix()}"
            exempt_csv = tmp_path / "xe_mien_phat.csv"
            exempt_csv.write_text(
                "bien_so,ghi_chu\n29A-12345,Xe công vụ miễn phạt\n51F-99999,Xe cứu thương\n",
                encoding="utf-8",
            )

            db = DatabaseManager(db_url)
            try:
                db.init_db()
                inserted_first = db.seed_exempt_from_csv(exempt_csv)
                inserted_second = db.seed_exempt_from_csv(exempt_csv)
                self.assertEqual(inserted_first, 2)
                self.assertEqual(inserted_second, 0)

                exempt_map = db.list_exempt_vehicles()
                self.assertEqual(exempt_map["29A12345"], "Xe công vụ miễn phạt")
                self.assertEqual(exempt_map["51F99999"], "Xe cứu thương")

                db.upsert_exempt_vehicle("30A-000.01", "Xe ưu tiên")
                self.assertEqual(db.list_exempt_vehicles()["30A00001"], "Xe ưu tiên")

                rec_ok = db.add_detection(
                    plate="30H-88888",
                    action="NHẬN DIỆN ẢNH",
                    target="Ô tô - 30H-88888 - Bình thường",
                    note="Ảnh test",
                    confidence=0.91,
                    clarity="Rõ",
                    vehicle_type="Ô tô",
                    source="image",
                    needs_review=False,
                )
                rec_review = db.add_detection(
                    plate="29A-1234",
                    action="CẦN DUYỆT THỦ CÔNG",
                    target="Ô tô - 29A-1234 (Mờ)",
                    note="Độ tin cậy thấp",
                    confidence=0.45,
                    clarity="Mờ",
                    vehicle_type="Ô tô",
                    source="image",
                    needs_review=True,
                )
                self.assertIsNotNone(rec_ok.id)
                self.assertIsNotNone(rec_review.id)

                pending = db.list_review_queue(status="pending")
                self.assertEqual(len(pending), 1)
                self.assertEqual(pending[0].id, rec_review.id)

                # Kiểm tra xuất CSV giữ đúng 5 cột tương thích
                csv_text = db.export_history_to_csv_text()
                rows = list(csv.DictReader(io.StringIO(csv_text)))
                self.assertEqual(list(rows[0].keys()), HISTORY_COLUMNS)
                self.assertEqual(len(rows), 2)
                self.assertEqual(rows[0]["BienSo"], "30H-88888")

                # Kiểm tra duyệt bản ghi -> khớp luôn xe miễn phạt
                approved = db.approve_review_item(
                    record_id=rec_review.id,
                    approved_plate="29A-123.45",
                    note="Người trực xác nhận",
                )
                self.assertIsNotNone(approved)
                assert approved is not None
                self.assertFalse(approved.needs_review)
                self.assertEqual(approved.review_status, "approved")
                self.assertEqual(approved.reviewed_plate, "29A-123.45")
                self.assertEqual(approved.normalized_plate, "29A12345")
                self.assertEqual(approved.action, "ĐÃ DUYỆT THỦ CÔNG")
                self.assertIn("Xe công vụ miễn phạt", approved.target)
                self.assertEqual(db.list_review_queue(status="pending"), [])

                # Kiểm tra validation khi duyệt sai
                with self.assertRaises(ValueError):
                    db.approve_review_item(rec_review.id, "   ")
                self.assertIsNone(db.approve_review_item(999999, "30A-11111"))

                # Kiểm tra xuất Excel `.xlsx` tương thích
                if HAS_OPENPYXL and importlib.util.find_spec("pandas") is not None:
                    import pandas as pd

                    excel_bytes = db.export_history_to_excel_bytes()
                    df = pd.read_excel(io.BytesIO(excel_bytes), sheet_name="LichSu")
                    self.assertEqual(list(df.columns), HISTORY_COLUMNS)
                    self.assertEqual(len(df), 2)
                    self.assertIn("29A-123.45", set(df["BienSo"]))
            finally:
                db.dispose()


@unittest.skipUnless(
    HAS_WEB_STACK,
    "Cần cài đặt flask, opencv-python và pandas để chạy test tích hợp API",
)
class TestMultiPlateAndReviewQueueAPI(unittest.TestCase):
    def test_multi_plate_detect_review_queue_approve_and_exports(self) -> None:
        import cv2

        from backend.web.app import create_app

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            upload_dir = tmp_path / "uploads"
            db_url = f"sqlite:///{(tmp_path / 'integration.db').as_posix()}"
            exempt_csv = tmp_path / "exempt.csv"
            history_csv = tmp_path / "history.csv"
            exempt_csv.write_text(
                "bien_so,ghi_chu\n29A-12345,Xe công vụ miễn phạt\n",
                encoding="utf-8",
            )
            history_csv.write_text(",".join(HISTORY_COLUMNS) + "\n", encoding="utf-8")

            app = create_app(
                recognizer=_MultiPlateDummyRecognizer(),  # type: ignore[arg-type]
                upload_dir=upload_dir,
                exempt_csv=exempt_csv,
                history_csv=history_csv,
                database_url=db_url,
            )
            client = app.test_client()

            # 1. Gọi API nhận diện ảnh có 3 biển số (2 rõ + 1 mờ cần duyệt)
            img = _build_three_zone_image()
            ok, encoded = cv2.imencode(".jpg", img)
            self.assertTrue(ok)
            resp = client.post(
                "/api/detect_image",
                data={"file": (io.BytesIO(encoded.tobytes()), "multi_cars.jpg")},
                content_type="multipart/form-data",
            )
            self.assertEqual(resp.status_code, 200)
            payload = resp.get_json()
            self.assertTrue(payload["success"])
            self.assertEqual(payload["plate"], "29A-12345")
            self.assertEqual(payload["total_plates"], 3)
            self.assertEqual(len(payload["plates"]), 3)
            self.assertTrue(payload["needs_review"])
            self.assertEqual(payload["review_count"], 1)

            plate_flags = [p["needs_review"] for p in payload["plates"]]
            self.assertEqual(plate_flags, [False, False, True])
            self.assertEqual(payload["plates"][0]["exempt_note"], "Xe công vụ miễn phạt")
            self.assertEqual(payload["plates"][1]["plate"], "30H-88888")
            self.assertEqual(payload["plates"][2]["raw_plate"], "51G-486")
            self.assertTrue(all(p["crop_url"] for p in payload["plates"]))

            # 2. Kiểm tra hàng đợi duyệt thủ công GET /api/review_queue
            queue_resp = client.get("/api/review_queue")
            self.assertEqual(queue_resp.status_code, 200)
            queue_data = queue_resp.get_json()
            self.assertTrue(queue_data["success"])
            self.assertEqual(queue_data["count"], 1)
            pending_item = queue_data["items"][0]
            self.assertTrue(pending_item["needs_review"])
            self.assertEqual(pending_item["review_status"], "pending")
            self.assertEqual(pending_item["plate_number"], "51G-486")
            self.assertIsNotNone(pending_item["crop_url"])

            record_id = pending_item["id"]

            # 3. Kiểm tra lỗi validation & 404 của API approve
            bad_req = client.post(f"/api/review_queue/{record_id}/approve", json={"plate": ""})
            self.assertEqual(bad_req.status_code, 400)

            not_found = client.post(
                "/api/review_queue/99999/approve",
                json={"plate": "51G-486.60"},
            )
            self.assertEqual(not_found.status_code, 404)

            # 4. Duyệt hợp lệ POST /api/review_queue/<id>/approve
            approve_resp = client.post(
                f"/api/review_queue/{record_id}/approve",
                json={"plate": "51G-486.60", "note": "Đã xác nhận biển chuẩn"},
            )
            self.assertEqual(approve_resp.status_code, 200)
            approve_data = approve_resp.get_json()
            self.assertTrue(approve_data["success"])
            self.assertFalse(approve_data["item"]["needs_review"])
            self.assertEqual(approve_data["item"]["review_status"], "approved")
            self.assertEqual(approve_data["item"]["reviewed_plate"], "51G-486.60")
            self.assertEqual(approve_data["item"]["normalized_plate"], "51G48660")

            # 5. Hàng đợi pending phải rỗng, status=approved phải có bản ghi vừa duyệt
            pending_after = client.get("/api/review_queue").get_json()
            self.assertEqual(pending_after["count"], 0)

            approved_list = client.get("/api/review_queue?status=approved").get_json()
            self.assertEqual(approved_list["count"], 1)
            self.assertEqual(approved_list["items"][0]["reviewed_plate"], "51G-486.60")

            # 6. Kiểm tra từ chối (reject) trên một bản ghi mờ mới
            extra_rec = app.extensions["db"].add_detection(
                plate="Không rõ",
                action="CẦN DUYỆT THỦ CÔNG",
                target="Xe máy - Không rõ (Mờ)",
                note="Phát hiện nhiễu",
                confidence=0.22,
                clarity="Mờ",
                vehicle_type="Xe máy",
                source="image",
                needs_review=True,
            )
            reject_404 = client.post("/api/review_queue/999999/reject", json={"reason": "test"})
            self.assertEqual(reject_404.status_code, 404)

            reject_resp = client.post(
                f"/api/review_queue/{extra_rec.id}/reject",
                json={"reason": "Không phải biển số"},
            )
            self.assertEqual(reject_resp.status_code, 200)
            reject_data = reject_resp.get_json()
            self.assertTrue(reject_data["success"])
            self.assertFalse(reject_data["item"]["needs_review"])
            self.assertEqual(reject_data["item"]["review_status"], "rejected")

            rejected_list = client.get("/api/review_queue?status=rejected").get_json()
            self.assertEqual(rejected_list["count"], 1)
            self.assertEqual(rejected_list["items"][0]["id"], extra_rec.id)

            # 7. Kiểm tra lịch sử, thống kê và xuất CSV/Excel từ CSDL SQLite
            history_resp = client.get("/api/get_history")
            self.assertEqual(history_resp.status_code, 200)
            history_items = history_resp.get_json()
            self.assertEqual(len(history_items), 4)
            self.assertIn("51G-486.60", {item["BienSo"] for item in history_items})

            csv_resp = client.get("/export_csv")
            self.assertEqual(csv_resp.status_code, 200)
            csv_body = csv_resp.data.decode("utf-8-sig")
            self.assertIn("51G-486.60", csv_body)
            self.assertIn("30H-88888", csv_body)

            if HAS_OPENPYXL:
                excel_resp = client.get("/export_excel")
                self.assertEqual(excel_resp.status_code, 200)
                self.assertGreater(len(excel_resp.data), 0)

            app.extensions["db"].dispose()

    def test_video_multiframe_voting_and_unreadable_review_enqueue(self) -> None:
        import cv2

        from backend.web.services import process_video_file

        class _VideoDummyRecognizer:
            model_general = None

            def __init__(self) -> None:
                self.calls = 0

            def detect_plates(self, frame: np.ndarray, conf_threshold: float = 0.6) -> list[dict]:
                self.calls += 1
                shift = self.calls * 4
                return [
                    {
                        "xmin": 20 + shift,
                        "ymin": 20,
                        "xmax": 180 + shift,
                        "ymax": 80,
                        "confidence": 0.92,
                    },
                    {
                        "xmin": 360,
                        "ymin": 20,
                        "xmax": 460,
                        "ymax": 80,
                        "confidence": 0.85,
                    },
                ]

            def read_plate_text(
                self,
                crop_img: np.ndarray,
                conf_threshold: float = 0.5,
                preprocess: bool = False,
                aspect_threshold: float = 0.45,
            ) -> tuple[str, float]:
                if float(crop_img.mean()) < 120:
                    # Khung 1 sai 1 ký tự (B->8), khung sau rõ nét -> hậu xử lý + voting chốt chuẩn
                    if self.calls == 1:
                        return "51G-4B660", 0.78
                    return "51G-486.60", 0.95
                return "", 0.0  # Biển thứ 2 hoàn toàn không đọc được -> đưa vào hàng đợi duyệt

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            upload_dir = tmp_path / "uploads"
            video_path = tmp_path / "sample.avi"
            writer = cv2.VideoWriter(
                str(video_path),
                cv2.VideoWriter_fourcc(*"MJPG"),
                10.0,
                (520, 120),
            )
            frame = np.zeros((120, 520, 3), dtype=np.uint8)
            grid = (((np.indices((120, 520)).sum(axis=0) // 4) % 2) * 2 - 1) * 10
            frame[:, 0:300] = (60 + grid[:, 0:300])[..., None].astype(np.uint8)
            frame[:, 300:520] = (220 + grid[:, 300:520])[..., None].astype(np.uint8)
            for _ in range(15):
                writer.write(frame)
            writer.release()

            db = DatabaseManager(f"sqlite:///{(tmp_path / 'video.db').as_posix()}")
            try:
                db.init_db()
                plates, _msg, proc_name, meta_name = process_video_file(
                    recognizer=_VideoDummyRecognizer(),  # type: ignore[arg-type]
                    video_path=video_path,
                    upload_dir=upload_dir,
                    db=db,
                )
                self.assertIsNotNone(proc_name)
                self.assertIsNotNone(meta_name)
                self.assertEqual(len(plates), 2)

                by_clean = {item["clean"]: item for item in plates}
                self.assertIn("51G48660", by_clean)
                self.assertFalse(by_clean["51G48660"]["needs_review"])
                self.assertGreaterEqual(by_clean["51G48660"]["frames_seen"], 2)

                # Biển mờ không đọc được vẫn phải được đưa vào hàng đợi duyệt thủ công
                self.assertIn("", by_clean)
                self.assertTrue(by_clean[""]["needs_review"])
                pending = db.list_review_queue(status="pending")
                self.assertEqual(len(pending), 1)
                self.assertEqual(pending[0].source, "video")
                self.assertTrue(pending[0].needs_review)
            finally:
                db.dispose()

    def test_realtime_frame_multi_plate_and_review_enqueue(self) -> None:
        from backend.web.services import process_realtime_frame

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            upload_dir = tmp_path / "uploads"
            db = DatabaseManager(f"sqlite:///{(tmp_path / 'realtime.db').as_posix()}")
            try:
                db.init_db()
                db.upsert_exempt_vehicle("29A-12345", "Xe công vụ")
                exempt_db = db.list_exempt_vehicles()

                current_status: dict = {}
                frame = _build_three_zone_image()
                processed = process_realtime_frame(
                    recognizer=_MultiPlateDummyRecognizer(),  # type: ignore[arg-type]
                    frame=frame,
                    current_status=current_status,
                    exempt_db=exempt_db,
                    db=db,
                    upload_dir=upload_dir,
                    review_cooldown_sec=0.0,
                )

                self.assertEqual(processed.shape, frame.shape)
                self.assertEqual(current_status["total_plates"], 3)
                self.assertEqual(len(current_status["plates"]), 3)
                self.assertTrue(current_status["needs_review"])
                self.assertEqual(current_status["plate"], "29A-12345")

                pending = db.list_review_queue(status="pending")
                self.assertEqual(len(pending), 1)
                self.assertEqual(pending[0].source, "realtime")
                self.assertTrue(pending[0].needs_review)
                self.assertEqual(pending[0].plate_number, "51G-486")
                self.assertIsNotNone(pending[0].crop_filename)
                assert pending[0].crop_filename is not None
                self.assertTrue((upload_dir / pending[0].crop_filename).is_file())
            finally:
                db.dispose()


if __name__ == "__main__":
    unittest.main()
