"""Kiểm thử các hàm xử lý chuỗi, sắp xếp ký tự và phân loại biển số Việt Nam."""

import unittest

from backend.core.plate_utils import (
    classify_vehicle_by_plate_box,
    find_canonical_plate,
    is_valid_plate_char,
    levenshtein_distance,
    normalize_plate,
    sort_plate_characters,
)


class TestPlateUtils(unittest.TestCase):
    def test_valid_vietnamese_plate_characters(self) -> None:
        for valid_ch in ("0", "9", "A", "G", "K", "V", "Z"):
            self.assertTrue(is_valid_plate_char(valid_ch))
        for invalid_ch in ("I", "O", "Q", "-", ".", "", " "):
            self.assertFalse(is_valid_plate_char(invalid_ch))

    def test_normalize_plate(self) -> None:
        self.assertEqual(normalize_plate("51G-486.60"), "51G48660")
        self.assertEqual(normalize_plate(" 59-p1 547.02 "), "59P154702")
        self.assertEqual(normalize_plate(""), "")

    def test_sort_two_line_plate_characters(self) -> None:
        chars = [
            {"char": "G", "cx": 90, "cy": 25, "conf": 0.90},
            {"char": "5", "cx": 30, "cy": 24, "conf": 0.95},
            {"char": "1", "cx": 60, "cy": 26, "conf": 0.92},
            {"char": "6", "cx": 115, "cy": 85, "conf": 0.88},
            {"char": "4", "cx": 25, "cy": 84, "conf": 0.91},
            {"char": "8", "cx": 55, "cy": 86, "conf": 0.89},
            {"char": "6", "cx": 85, "cy": 85, "conf": 0.93},
            {"char": "0", "cx": 145, "cy": 84, "conf": 0.94},
            {"char": "O", "cx": 160, "cy": 84, "conf": 0.70},  # Ký tự O không hợp lệ -> bị lọc
        ]
        plate, avg_conf = sort_plate_characters(chars, height=120, width=180)
        self.assertEqual(plate, "51G-48660")
        self.assertAlmostEqual(avg_conf, 0.915, places=3)

    def test_sort_one_line_plate_characters(self) -> None:
        chars = [
            {"char": "A", "cx": 70, "cy": 20, "conf": 0.85},
            {"char": "5", "cx": 10, "cy": 21, "conf": 0.95},
            {"char": "1", "cx": 40, "cy": 19, "conf": 0.90},
            {"char": "9", "cx": 110, "cy": 20, "conf": 0.80},
        ]
        plate, avg_conf = sort_plate_characters(chars, height=50, width=240)
        self.assertEqual(plate, "51A9")
        self.assertAlmostEqual(avg_conf, 0.875, places=3)

    def test_classify_vehicle_by_plate_box(self) -> None:
        self.assertEqual(classify_vehicle_by_plate_box(0, 0, 80, 120), "Xe máy")
        self.assertEqual(classify_vehicle_by_plate_box(0, 0, 200, 100), "Ô tô")
        self.assertEqual(classify_vehicle_by_plate_box(0, 0, 350, 90), "Xe bus")

    def test_levenshtein_and_canonical_deduplication(self) -> None:
        self.assertEqual(levenshtein_distance("51G48660", "51G4B660"), 1)
        canonical: list[str] = []
        first = find_canonical_plate("51G48660", canonical)
        second = find_canonical_plate("51G4B660", canonical)
        third = find_canonical_plate("63E00006", canonical)
        self.assertEqual(first, "51G48660")
        self.assertEqual(second, "51G48660")
        self.assertEqual(third, "63E00006")
        self.assertEqual(len(canonical), 2)


if __name__ == "__main__":
    unittest.main()
