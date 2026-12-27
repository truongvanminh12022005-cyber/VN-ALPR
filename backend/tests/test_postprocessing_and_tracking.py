"""Kiểm thử hậu xử lý luật biển số VN cấu hình động và theo dõi/bỏ phiếu đa khung hình."""

from __future__ import annotations

import unittest

from backend.core.plate_rules import (
    format_vn_plate,
    load_plate_rules,
    postprocess_plate,
    repair_vn_plate,
    validate_vn_plate,
)
from backend.core.tracker import (
    MultiFramePlateTracker,
    compute_bbox_iou,
    vote_plate_readings,
)


class TestVietnamesePlateRules(unittest.TestCase):
    def test_rules_config_loads_and_covers_all_standard_formats(self) -> None:
        rules = load_plate_rules()
        self.assertIn("51", rules["province_codes"])
        self.assertIn("80", rules["province_codes"])
        self.assertNotIn("13", rules["province_codes"])

        valid_samples = [
            ("51G-486.60", "oto_5"),
            ("63E-000.06", "oto_5"),
            ("29A-1234", "oto_4"),
            ("59-P1 547.02", "xemay_alnum_5"),
            ("29-AA 123.45", "xemay_2letter_5"),
            ("66-FL 5458", "xemay_2letter_4"),
            ("29-B1 1234", "xemay_alnum_4"),
            ("51RM-123.45", "special_5"),
            ("29MĐ-123.45", "special_5"),
            ("30CD-1234", "special_4"),
            ("80-546-QT-01", "ngoai_giao_oto"),
            ("80-546-NG-001", "ngoai_giao_xemay"),
            ("TM-1234", "quan_doi"),
        ]
        for plate_text, expected_fmt in valid_samples:
            is_valid, fmt_name = validate_vn_plate(plate_text)
            self.assertTrue(is_valid, f"Biển hợp lệ bị từ chối: {plate_text}")
            self.assertEqual(fmt_name, expected_fmt, f"Sai nhóm định dạng cho {plate_text}")

        # Mã tỉnh không tồn tại (13) hoặc chuỗi quá ngắn phải bị từ chối
        self.assertEqual(validate_vn_plate("13A-123.45"), (False, None))
        self.assertEqual(validate_vn_plate("51G-486"), (False, None))

    def test_position_based_confusion_repair_and_formatting(self) -> None:
        cases = [
            ("51G-4B660", "51G48660", "51G-486.60", 1),
            ("B1G-48660", "81G48660", "81G-486.60", 1),
            ("518-48660", "51B48660", "51B-486.60", 1),
            ("59-P1 547O2", "59P154702", "59-P1 547.02", 1),
            ("51RM-123S5", "51RM12355", "51RM-123.55", 1),
            ("80-546-QT-0B", "80546QT08", "80-546-QT-08", 1),
            ("29MĐ-123I5", "29MD12315", "29MD-123.15", 1),
        ]
        for raw, expected_clean, expected_fmt, expected_edits in cases:
            repaired, is_valid, _fmt, edits = repair_vn_plate(raw)
            self.assertTrue(is_valid, f"Không sửa được biển {raw}")
            self.assertEqual(repaired, expected_clean)
            self.assertEqual(edits, expected_edits)
            self.assertEqual(postprocess_plate(raw)["formatted"], expected_fmt)

        # Chuỗi thiếu ký tự hoặc sai quá max_edits không được bịa thành biển hợp lệ
        bad = postprocess_plate("51G-486")
        self.assertFalse(bad["is_valid"])
        self.assertEqual(bad["clean"], "51G486")
        self.assertEqual(format_vn_plate("51G48660", format_name="oto_5"), "51G-486.60")


class TestMultiFrameTrackingAndVoting(unittest.TestCase):
    def test_weighted_majority_voting_and_char_level_consensus(self) -> None:
        # 1) Bỏ phiếu có trọng số: bản ghi tin cậy cao + hợp lệ thắng bản nhiễu tin cậy thấp
        observations = [
            {"plate": "51G-4866", "confidence": 0.45, "frame": 1},
            {"plate": "51G-4B660", "confidence": 0.72, "frame": 2},
            {"plate": "51G-486.60", "confidence": 0.94, "frame": 3},
        ]
        voted = vote_plate_readings(observations)
        self.assertTrue(voted["is_valid"])
        self.assertEqual(voted["clean"], "51G48660")
        self.assertEqual(voted["plate"], "51G-486.60")
        self.assertEqual(voted["best_observation"]["frame"], 3)

        # 2) Khôi phục theo từng vị trí ký tự khi mỗi frame đơn lẻ sai ở 1 vị trí khác nhau
        noisy_frames = [
            {"plate": "51G-486.61", "confidence": 0.80, "frame": 1},
            {"plate": "51G-496.60", "confidence": 0.81, "frame": 2},
            {"plate": "51G-486.50", "confidence": 0.82, "frame": 3},
            {"plate": "51G-486.60", "confidence": 0.79, "frame": 4},
        ]
        consensus = vote_plate_readings(noisy_frames)
        self.assertEqual(consensus["clean"], "51G48660")
        self.assertEqual(consensus["plate"], "51G-486.60")

        # 3) Trường hợp mọi frame đều rỗng chữ (biển mờ hoàn toàn) vẫn giữ best_observation
        empty_obs = [
            {"plate": "", "confidence": 0.0, "plate_confidence": 0.65, "frame": 1},
            {"plate": "", "confidence": 0.0, "plate_confidence": 0.82, "frame": 2},
        ]
        empty_voted = vote_plate_readings(empty_obs)
        self.assertEqual(empty_voted["clean"], "")
        self.assertEqual(empty_voted["best_observation"]["frame"], 2)

    def test_bytetrack_two_stage_association_and_multi_vehicle_tracking(self) -> None:
        self.assertAlmostEqual(compute_bbox_iou((0, 0, 100, 50), (0, 0, 100, 50)), 1.0)
        self.assertEqual(compute_bbox_iou((0, 0, 10, 10), (50, 50, 60, 60)), 0.0)

        tracker = MultiFramePlateTracker(
            iou_threshold=0.30,
            max_age=10,
            high_conf=0.60,
            low_conf=0.35,
            min_votes=2,
        )

        # Frame 1: 2 xe rõ (tin cậy cao) + 1 nhiễu tin cậy thấp (không tạo track mới)
        res_f1 = tracker.update(
            1,
            [
                {
                    "bbox": [10, 10, 110, 60],
                    "plate": "51G-4B660",
                    "confidence": 0.75,
                    "plate_confidence": 0.90,
                },
                {
                    "bbox": [300, 10, 400, 60],
                    "plate": "59-P1 547.02",
                    "confidence": 0.91,
                    "plate_confidence": 0.88,
                },
                {
                    "bbox": [500, 200, 550, 230],
                    "plate": "XX",
                    "confidence": 0.20,
                    "plate_confidence": 0.40,
                },
            ],
        )
        self.assertEqual(len(res_f1), 2)
        track_car = res_f1[0]["track_id"]
        track_moto = res_f1[1]["track_id"]
        self.assertNotEqual(track_car, track_moto)

        # Frame 2: Xe 1 tụt plate_confidence còn 0.42 (tầng 2 ByteTrack vẫn giữ track_id)
        res_f2 = tracker.update(
            2,
            [
                {
                    "bbox": [16, 12, 116, 62],
                    "plate": "51G-486.60",
                    "confidence": 0.93,
                    "plate_confidence": 0.42,
                },
                {
                    "bbox": [306, 12, 406, 62],
                    "plate": "59-P1 547.02",
                    "confidence": 0.95,
                    "plate_confidence": 0.92,
                },
            ],
        )
        self.assertEqual(len(res_f2), 2)
        self.assertEqual(res_f2[0]["track_id"], track_car)
        self.assertEqual(res_f2[1]["track_id"], track_moto)
        self.assertTrue(res_f2[0]["is_stable"])
        self.assertEqual(res_f2[0]["voted_clean"], "51G48660")

        summaries = tracker.finalize_tracks()
        self.assertEqual(len(summaries), 2)
        self.assertEqual([item["clean"] for item in summaries], ["51G48660", "59P154702"])
        self.assertEqual([item["frames_seen"] for item in summaries], [2, 2])


if __name__ == "__main__":
    unittest.main()
