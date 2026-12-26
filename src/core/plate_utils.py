"""Các hàm thuần xử lý chuỗi ký tự, sắp xếp dòng và phân loại biển số xe Việt Nam."""

import math
import re

from src.config import DETECTION_CONFIG, VALID_PLATE_CHARS


def is_valid_plate_char(char: str) -> bool:
    """Kiểm tra nhãn ký tự có thuộc tập ký tự biển số Việt Nam hợp lệ hay không."""
    cleaned = (char or "").strip().upper()
    return bool(cleaned) and all(ch in VALID_PLATE_CHARS for ch in cleaned)


def normalize_plate(plate_text: str) -> str:
    """Chuẩn hóa chuỗi biển số về dạng chữ in hoa chỉ gồm A-Z và 0-9."""
    if not plate_text:
        return ""
    return re.sub(r"[^A-Z0-9]", "", plate_text.upper())


def character_level_nms(
    detections: list[dict],
    center_tolerance: float = DETECTION_CONFIG["char_nms_center_tolerance"],
) -> list[dict]:
    """Loại bỏ các detection ký tự trùng tâm `(cx, cy)`, chỉ giữ lại `conf` cao nhất.

    Nhận danh sách dict theo định dạng dự án (`char`, `cx`, `cy`, `conf`) và giữ nguyên mọi
    khóa bổ sung (ví dụ `bbox`) của detection được chọn. Không sử dụng IoU.
    """
    if isinstance(center_tolerance, bool) or not isinstance(center_tolerance, (int, float)):
        raise ValueError("center_tolerance phải là số thực hữu hạn >= 0.")
    if not math.isfinite(center_tolerance) or center_tolerance < 0:
        raise ValueError("center_tolerance phải lớn hơn hoặc bằng 0.")
    if not detections:
        return []

    kept: list[dict] = []
    # Duyệt giảm dần theo confidence để luôn giữ detection tốt nhất và tránh nối chuỗi sai
    for det in sorted(detections, key=lambda item: float(item["conf"]), reverse=True):
        cx = float(det["cx"])
        cy = float(det["cy"])
        is_duplicate = any(
            math.hypot(cx - float(existing["cx"]), cy - float(existing["cy"])) <= center_tolerance
            for existing in kept
        )
        if not is_duplicate:
            kept.append(det)
    return kept


def sort_plate_characters(
    chars: list[dict],
    height: int,
    width: int,
    aspect_threshold: float = DETECTION_CONFIG["two_line_aspect_threshold"],
    filter_valid_vn: bool = True,
    center_tolerance: float = DETECTION_CONFIG["char_nms_center_tolerance"],
) -> tuple[str, float]:
    """Sắp xếp danh sách ký tự OCR thành chuỗi biển số 1 dòng hoặc 2 dòng.

    Mỗi phần tử trong `chars` có dạng: `{'char': str, 'cx': float, 'cy': float, 'conf': float}`.
    Áp dụng Character-level NMS theo tâm `(cx, cy)` trước khi tính độ tin cậy và ghép chuỗi.
    Trả về `(chuoi_bien_so, do_tin_cay_trung_binh)`.
    """
    valid_chars = [
        item
        for item in chars
        if not filter_valid_vn or is_valid_plate_char(str(item.get("char", "")))
    ]
    if not valid_chars:
        return "", 0.0

    # Khử trùng lặp sau khi lọc ký tự VN hợp lệ để nhãn lỗi (vd 'O') không át ký tự đúng (vd '0')
    valid_chars = character_level_nms(valid_chars, center_tolerance=center_tolerance)
    avg_conf = sum(float(item["conf"]) for item in valid_chars) / len(valid_chars)
    is_two_line = width > 0 and (height / width) > aspect_threshold

    if is_two_line and len(valid_chars) > 1:
        avg_cy = sum(float(item["cy"]) for item in valid_chars) / len(valid_chars)
        top_row = sorted(
            (item for item in valid_chars if float(item["cy"]) < avg_cy),
            key=lambda item: float(item["cx"]),
        )
        bottom_row = sorted(
            (item for item in valid_chars if float(item["cy"]) >= avg_cy),
            key=lambda item: float(item["cx"]),
        )
        top_text = "".join(str(item["char"]).upper() for item in top_row)
        bottom_text = "".join(str(item["char"]).upper() for item in bottom_row)
        if top_text and bottom_text:
            return f"{top_text}-{bottom_text}", avg_conf
        return top_text or bottom_text, avg_conf

    ordered = sorted(valid_chars, key=lambda item: float(item["cx"]))
    return "".join(str(item["char"]).upper() for item in ordered), avg_conf


def classify_vehicle_by_plate_box(xmin: int, ymin: int, xmax: int, ymax: int) -> str:
    """Ước lượng loại phương tiện dựa trên kích thước và tỷ lệ khung biển số."""
    plate_width = max(0, xmax - xmin)
    plate_height = max(0, ymax - ymin)
    aspect = (plate_height / plate_width) if plate_width > 0 else 0.0

    if aspect > 1.2:
        return "Xe máy"
    if plate_width > 300:
        return "Xe bus"
    if plate_width > 150:
        return "Ô tô"
    return "Xe máy"


def levenshtein_distance(first: str, second: str) -> int:
    """Tính khoảng cách chỉnh sửa Levenshtein giữa hai chuỗi biển số."""
    if first == second:
        return 0
    if not first:
        return len(second)
    if not second:
        return len(first)

    prev_row = list(range(len(second) + 1))
    for i, char_a in enumerate(first, start=1):
        curr_row = [i]
        for j, char_b in enumerate(second, start=1):
            insert_cost = curr_row[j - 1] + 1
            delete_cost = prev_row[j] + 1
            replace_cost = prev_row[j - 1] + (0 if char_a == char_b else 1)
            curr_row.append(min(insert_cost, delete_cost, replace_cost))
        prev_row = curr_row
    return prev_row[-1]


def find_canonical_plate(normalized_plate: str, canonical_list: list[str]) -> str:
    """Gom nhóm các kết quả OCR gần giống nhau qua nhiều frame về một mã biển số chuẩn."""
    if not normalized_plate:
        return ""
    for candidate in canonical_list:
        dist = levenshtein_distance(normalized_plate, candidate)
        if dist <= 1 or (dist <= 2 and len(normalized_plate) >= 6):
            return candidate
    canonical_list.append(normalized_plate)
    return normalized_plate
