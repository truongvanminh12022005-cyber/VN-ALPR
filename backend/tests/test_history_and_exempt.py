"""Kiểm thử tra cứu xe miễn phạt, lưu lịch sử CSV và tính toán thống kê."""

import tempfile
import unittest
from pathlib import Path

from backend.config import EXEMPT_VEHICLES_CSV
from backend.core.violation import (
    append_history_record,
    compute_history_stats,
    find_exempt_note,
    load_exempt_vehicles,
    read_history_records,
)


class TestHistoryAndExemptVehicles(unittest.TestCase):
    def test_load_and_match_exempt_vehicles(self) -> None:
        exempt_db = load_exempt_vehicles(EXEMPT_VEHICLES_CSV)
        self.assertIn("29A12345", exempt_db)
        self.assertIn("Miễn phạt", find_exempt_note("29A-123.45", exempt_db) or "")
        self.assertIsNone(find_exempt_note("51G-486.60", exempt_db))

    def test_history_read_write_and_empty_file_safety(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            csv_path = Path(tmp_dir) / "lich_su_test.csv"
            # File chưa tồn tại
            self.assertEqual(read_history_records(csv_path), [])

            # File rỗng 0 byte
            csv_path.write_text("", encoding="utf-8")
            self.assertEqual(read_history_records(csv_path), [])

            # Ghi 2 bản ghi (1 hợp lệ, 1 vi phạm)
            append_history_record(
                plate="63E-00006",
                action="NHẬN DIỆN THỦ CÔNG",
                target="Ô tô - Không vi phạm",
                note="Ảnh mẫu",
                csv_path=csv_path,
            )
            append_history_record(
                plate="66FL-5458",
                action="PHÁT HIỆN VI PHẠM",
                target="Xe máy - 66FL-5458 - Vi phạm: Đi sai đèn tín hiệu (đèn đỏ)",
                note="Ảnh: sample_red_light.jpg",
                csv_path=csv_path,
            )

            records = read_history_records(csv_path)
            self.assertEqual(len(records), 2)
            self.assertEqual(records[0]["BienSo"], "63E-00006")
            self.assertEqual(records[1]["BienSo"], "66FL-5458")

            stats = compute_history_stats(records)
            self.assertEqual(stats["total"], 2)
            self.assertEqual(stats["unique"], 2)
            self.assertEqual(stats["resident"], 1)  # Không vi phạm -> Xe hợp lệ
            self.assertEqual(stats["guest"], 1)  # Vi phạm -> Xe vi phạm


if __name__ == "__main__":
    unittest.main()
