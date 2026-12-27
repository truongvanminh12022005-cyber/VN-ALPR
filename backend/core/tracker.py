"""Theo dõi biển số đa khung hình (ByteTrack-style 2 tầng) và bỏ phiếu đa số có trọng số.

Hoạt động thuần Python/NumPy không phụ thuộc thư viện ngoài nặng, gồm hai thành phần:
1. `vote_plate_readings`: gộp các kết quả OCR theo trọng số độ tin cậy (cả mức toàn chuỗi lẫn
   mức từng vị trí ký tự), kết hợp hậu xử lý theo luật biển số VN (`plate_rules`).
2. `MultiFramePlateTracker`: ghép `track_id` ổn định qua các frame bằng IoU 2 tầng (khung tin
   cậy cao trước, khung tin cậy thấp sau) kèm dự đoán vận tốc tuyến tính đơn giản.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

from backend.config import VIDEO_CONFIG
from backend.core.plate_rules import load_plate_rules, postprocess_plate

Box = tuple[float, float, float, float]


def compute_bbox_iou(box_a: Box, box_b: Box) -> float:
    """Tính IoU giữa hai bounding box `(xmin, ymin, xmax, ymax)`."""
    inter_x1 = max(box_a[0], box_b[0])
    inter_y1 = max(box_a[1], box_b[1])
    inter_x2 = min(box_a[2], box_b[2])
    inter_y2 = min(box_a[3], box_b[3])
    inter_w = inter_x2 - inter_x1
    inter_h = inter_y2 - inter_y1
    if inter_w <= 0.0 or inter_h <= 0.0:
        return 0.0
    inter_area = inter_w * inter_h
    area_a = max(0.0, (box_a[2] - box_a[0]) * (box_a[3] - box_a[1]))
    area_b = max(0.0, (box_b[2] - box_b[0]) * (box_b[3] - box_b[1]))
    union = area_a + area_b - inter_area
    return inter_area / union if union > 0.0 else 0.0


def vote_plate_readings(
    observations: list[dict[str, Any]],
    rules: dict[str, Any] | None = None,
    valid_bonus: float = 1.35,
) -> dict[str, Any]:
    """Bỏ phiếu đa số có trọng số tin cậy từ danh sách kết quả OCR của cùng một `track_id`.

    Kết hợp bỏ phiếu theo chuỗi hoàn chỉnh và bỏ phiếu theo từng vị trí ký tự để khôi phục
    chính xác chuỗi biển số ngay cả khi từng khung hình đơn lẻ đều bị nhầm 1 ký tự khác nhau.
    """
    active_rules = rules or load_plate_rules()
    if not observations:
        return {
            "plate": "",
            "clean": "",
            "formatted": "",
            "confidence": 0.0,
            "is_valid": False,
            "format_name": None,
            "vote_count": 0,
            "support_ratio": 0.0,
            "best_observation": None,
        }

    prepared: list[dict[str, Any]] = []
    for obs in observations:
        raw_text = str(obs.get("plate") or obs.get("text") or "").strip()
        conf = max(0.0, float(obs.get("confidence", obs.get("avg_conf", 0.0))))
        if not raw_text:
            continue
        post = postprocess_plate(raw_text, rules=active_rules)
        if not post["clean"]:
            continue
        prepared.append({"obs": obs, "conf": conf, "post": post})

    if not prepared:
        best_empty = max(
            observations,
            key=lambda item: float(item.get("plate_confidence", item.get("confidence", 0.0))),
        )
        return {
            "plate": "",
            "clean": "",
            "formatted": "",
            "confidence": 0.0,
            "is_valid": False,
            "format_name": None,
            "vote_count": len(observations),
            "support_ratio": 0.0,
            "best_observation": best_empty,
        }

    # 1. Bỏ phiếu mức toàn chuỗi (ưu tiên bản ghi có độ tin cậy cao và khớp luật VN)
    string_scores: dict[str, float] = defaultdict(float)
    string_counts: dict[str, int] = defaultdict(int)
    length_scores: dict[int, float] = defaultdict(float)
    total_weight = 0.0

    for item in prepared:
        clean = item["post"]["clean"]
        weight = max(item["conf"], 0.05) * (valid_bonus if item["post"]["is_valid"] else 1.0)
        string_scores[clean] += weight
        string_counts[clean] += 1
        length_scores[len(clean)] += weight
        total_weight += weight

    whole_winner = max(
        string_scores,
        key=lambda candidate: (string_scores[candidate], string_counts[candidate]),
    )
    whole_post = postprocess_plate(whole_winner, rules=active_rules)

    # 2. Bỏ phiếu theo từng vị trí ký tự trên nhóm có độ dài chiếm ưu thế
    dominant_len = max(length_scores, key=lambda length: length_scores[length])
    same_len_items = [item for item in prepared if len(item["post"]["clean"]) == dominant_len]
    char_consensus_chars: list[str] = []
    for pos in range(dominant_len):
        slot_weights: dict[str, float] = defaultdict(float)
        for item in same_len_items:
            ch = item["post"]["clean"][pos]
            weight = max(item["conf"], 0.05) * (valid_bonus if item["post"]["is_valid"] else 1.0)
            slot_weights[ch] += weight
        char_consensus_chars.append(max(slot_weights, key=lambda ch: slot_weights[ch]))

    char_consensus_raw = "".join(char_consensus_chars)
    char_post = postprocess_plate(char_consensus_raw, rules=active_rules)

    # Chọn ứng viên thắng: ưu tiên chuỗi hợp lệ luật VN; nếu cùng hợp lệ chọn bản có điểm cao hơn
    chosen_post = whole_post
    if char_post["clean"] != whole_post["clean"]:
        if char_post["is_valid"] and not whole_post["is_valid"]:
            chosen_post = char_post
        elif char_post["is_valid"] == whole_post["is_valid"]:
            if (
                len(same_len_items) >= 3
                and string_scores.get(whole_winner, 0.0) < 0.5 * total_weight
            ):
                chosen_post = char_post

    winner_clean = chosen_post["clean"]
    matching_items = [item for item in prepared if item["post"]["clean"] == winner_clean]
    if matching_items:
        best_item = max(matching_items, key=lambda item: item["conf"])
        consensus_conf = sum(item["conf"] for item in matching_items) / len(matching_items)
        support_ratio = sum(
            max(item["conf"], 0.05) * (valid_bonus if item["post"]["is_valid"] else 1.0)
            for item in matching_items
        ) / max(total_weight, 1e-9)
    else:
        best_item = max(same_len_items, key=lambda item: item["conf"])
        consensus_conf = sum(item["conf"] for item in same_len_items) / len(same_len_items)
        support_ratio = length_scores[dominant_len] / max(total_weight, 1e-9)

    # Dùng format hiển thị chuẩn VN nếu hợp lệ, nếu không giữ chuỗi thô của bản ghi tốt nhất
    if chosen_post["is_valid"]:
        best_raw_hint = str(best_item["obs"].get("plate") or best_item["obs"].get("text") or "")
        re_checked = postprocess_plate(
            best_raw_hint if best_item["post"]["clean"] == winner_clean else winner_clean,
            rules=active_rules,
        )
        display_text = (
            re_checked["formatted"] if re_checked["is_valid"] else chosen_post["formatted"]
        )
    else:
        display_text = str(
            best_item["obs"].get("plate") or best_item["obs"].get("text") or winner_clean
        )

    return {
        "plate": display_text,
        "clean": winner_clean,
        "formatted": chosen_post["formatted"] if chosen_post["is_valid"] else display_text,
        "confidence": round(float(consensus_conf), 4),
        "is_valid": bool(chosen_post["is_valid"]),
        "format_name": chosen_post["format_name"],
        "vote_count": len(prepared),
        "support_ratio": round(float(support_ratio), 4),
        "best_observation": best_item["obs"],
    }


@dataclass
class PlateTrack:
    """Trạng thái theo dõi một biển số xuyên suốt nhiều khung hình liên tiếp."""

    track_id: int
    bbox: Box
    first_frame: int
    last_frame: int
    velocity: tuple[float, float] = (0.0, 0.0)
    observations: list[dict[str, Any]] = field(default_factory=list)

    def predict_bbox(self, current_frame: int) -> Box:
        """Dự đoán vị trí bbox ở `current_frame` theo vận tốc trung bình có giảm chấn."""
        dt = max(1, min(5, current_frame - self.last_frame))
        dx = self.velocity[0] * dt * 0.5
        dy = self.velocity[1] * dt * 0.5
        return (self.bbox[0] + dx, self.bbox[1] + dy, self.bbox[2] + dx, self.bbox[3] + dy)

    def add_observation(self, frame_idx: int, bbox: Box, observation: dict[str, Any]) -> None:
        dt = max(1, frame_idx - self.last_frame)
        old_cx = (self.bbox[0] + self.bbox[2]) / 2.0
        old_cy = (self.bbox[1] + self.bbox[3]) / 2.0
        new_cx = (bbox[0] + bbox[2]) / 2.0
        new_cy = (bbox[1] + bbox[3]) / 2.0
        vx = (new_cx - old_cx) / dt
        vy = (new_cy - old_cy) / dt
        self.velocity = (0.6 * self.velocity[0] + 0.4 * vx, 0.6 * self.velocity[1] + 0.4 * vy)
        self.bbox = bbox
        self.last_frame = frame_idx
        self.observations.append({**observation, "frame": frame_idx, "bbox": list(bbox)})


class MultiFramePlateTracker:
    """Bộ theo dõi đối tượng 2 tầng (ByteTrack-style) kèm bỏ phiếu OCR đa khung hình."""

    def __init__(
        self,
        iou_threshold: float = VIDEO_CONFIG["tracker_iou_threshold"],
        max_age: int = VIDEO_CONFIG["tracker_max_age"],
        high_conf: float = VIDEO_CONFIG["tracker_high_conf"],
        low_conf: float = VIDEO_CONFIG["tracker_low_conf"],
        min_votes: int = VIDEO_CONFIG["tracker_min_votes"],
        rules: dict[str, Any] | None = None,
    ) -> None:
        self.iou_threshold = float(iou_threshold)
        self.max_age = int(max_age)
        self.high_conf = float(high_conf)
        self.low_conf = float(low_conf)
        self.min_votes = max(1, int(min_votes))
        self.rules = rules or load_plate_rules()

        self._next_id = 1
        self._active_tracks: list[PlateTrack] = []
        self._closed_tracks: list[PlateTrack] = []

    @staticmethod
    def _extract_box(det: dict[str, Any]) -> Box:
        if "bbox" in det and len(det["bbox"]) == 4:
            x1, y1, x2, y2 = det["bbox"]
            return (float(x1), float(y1), float(x2), float(y2))
        return (
            float(det["xmin"]),
            float(det["ymin"]),
            float(det["xmax"]),
            float(det["ymax"]),
        )

    def _associate(
        self,
        tracks: list[PlateTrack],
        det_indices: list[int],
        det_boxes: dict[int, Box],
        frame_idx: int,
    ) -> tuple[dict[int, PlateTrack], list[PlateTrack], list[int]]:
        """Ghép 1-1 ưu tiên IoU cao nhất giữa tập track và tập detection."""
        pairs: list[tuple[float, int, int]] = []
        for t_idx, track in enumerate(tracks):
            pred_box = track.predict_bbox(frame_idx)
            for det_idx in det_indices:
                iou = compute_bbox_iou(pred_box, det_boxes[det_idx])
                if iou >= self.iou_threshold:
                    pairs.append((iou, t_idx, det_idx))

        matched_det_to_track: dict[int, PlateTrack] = {}
        matched_t_indices: set[int] = set()
        for _, t_idx, det_idx in sorted(pairs, key=lambda item: item[0], reverse=True):
            if t_idx in matched_t_indices or det_idx in matched_det_to_track:
                continue
            matched_t_indices.add(t_idx)
            matched_det_to_track[det_idx] = tracks[t_idx]

        unmatched_tracks = [
            track for t_idx, track in enumerate(tracks) if t_idx not in matched_t_indices
        ]
        unmatched_dets = [det_idx for det_idx in det_indices if det_idx not in matched_det_to_track]
        return matched_det_to_track, unmatched_tracks, unmatched_dets

    def update(self, frame_idx: int, detections: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Cập nhật tracker cho `frame_idx` và trả về kết quả bỏ phiếu cho từng detection."""
        # Đóng các track đã mất dấu quá `max_age` frame
        still_active: list[PlateTrack] = []
        for track in self._active_tracks:
            if (frame_idx - track.last_frame) > self.max_age:
                self._closed_tracks.append(track)
            else:
                still_active.append(track)
        self._active_tracks = still_active

        if not detections:
            return []

        det_boxes = {idx: self._extract_box(det) for idx, det in enumerate(detections)}
        high_indices: list[int] = []
        low_indices: list[int] = []
        for idx, det in enumerate(detections):
            score = float(det.get("plate_confidence", det.get("confidence", 1.0)))
            if score >= self.high_conf:
                high_indices.append(idx)
            elif score >= self.low_conf:
                low_indices.append(idx)

        # Tầng 1: ghép detection tin cậy cao với toàn bộ track đang hoạt động
        matched_high, remaining_tracks, unmatched_high = self._associate(
            self._active_tracks,
            high_indices,
            det_boxes,
            frame_idx,
        )

        # Tầng 2 (ByteTrack): tận dụng detection tin cậy thấp để duy trì track khi xe bị mờ thoáng
        matched_low, _, _ = self._associate(
            remaining_tracks,
            low_indices,
            det_boxes,
            frame_idx,
        )

        det_to_track: dict[int, PlateTrack] = {**matched_high, **matched_low}
        for det_idx, track in det_to_track.items():
            track.add_observation(frame_idx, det_boxes[det_idx], detections[det_idx])

        # Khởi tạo track mới từ các detection tin cậy cao chưa ghép được
        for det_idx in unmatched_high:
            track = PlateTrack(
                track_id=self._next_id,
                bbox=det_boxes[det_idx],
                first_frame=frame_idx,
                last_frame=frame_idx,
            )
            self._next_id += 1
            track.observations.append(
                {**detections[det_idx], "frame": frame_idx, "bbox": list(det_boxes[det_idx])}
            )
            self._active_tracks.append(track)
            det_to_track[det_idx] = track

        enriched: list[dict[str, Any]] = []
        for det_idx, det in enumerate(detections):
            track = det_to_track.get(det_idx)
            if track is None:
                continue
            voted = vote_plate_readings(track.observations, rules=self.rules)
            enriched.append(
                {
                    **det,
                    "track_id": track.track_id,
                    "voted_plate": voted["plate"],
                    "voted_clean": voted["clean"],
                    "voted_confidence": voted["confidence"],
                    "is_valid_vn": voted["is_valid"],
                    "format_name": voted["format_name"],
                    "vote_count": voted["vote_count"],
                    "support_ratio": voted["support_ratio"],
                    "is_stable": voted["vote_count"] >= self.min_votes,
                }
            )
        return enriched

    def finalize_tracks(self) -> list[dict[str, Any]]:
        """Tổng hợp kết quả cuối cùng (đã bỏ phiếu đa khung hình) cho mọi track đã ghi nhận."""
        all_tracks = sorted(
            [*self._closed_tracks, *self._active_tracks],
            key=lambda track: (track.first_frame, track.track_id),
        )
        summaries: list[dict[str, Any]] = []
        for track in all_tracks:
            voted = vote_plate_readings(track.observations, rules=self.rules)
            summaries.append(
                {
                    "track_id": track.track_id,
                    "first_frame": track.first_frame,
                    "last_frame": track.last_frame,
                    "frames_seen": len(track.observations),
                    **voted,
                }
            )
        return summaries
