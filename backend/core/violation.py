"""Phát hiện hành vi vi phạm giao thông, tra cứu xe miễn phạt và lưu trữ lịch sử CSV."""

import csv
import datetime
import difflib
import logging
import threading
from pathlib import Path

import numpy as np

try:
    import cv2
except ImportError:  # pragma: no cover - cho phép chạy kiểm thử CSV khi chưa cài OpenCV
    cv2 = None  # type: ignore[assignment]

from backend.config import EXEMPT_VEHICLES_CSV, VIOLATION_HISTORY_CSV
from backend.core.plate_utils import normalize_plate

logger = logging.getLogger(__name__)

HISTORY_COLUMNS = ["ThoiGian", "BienSo", "HanhDong", "DoiTuong", "GhiChu"]
_CSV_LOCK = threading.Lock()


def load_exempt_vehicles(csv_path: Path = EXEMPT_VEHICLES_CSV) -> dict[str, str]:
    """Đọc danh sách biển số xe ưu tiên/miễn phạt từ file CSV (`bien_so -> ghi_chu`)."""
    exempt_db: dict[str, str] = {}
    if not csv_path.is_file():
        return exempt_db

    try:
        with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                clean_plate = normalize_plate(row.get("bien_so", ""))
                if clean_plate:
                    exempt_db[clean_plate] = (row.get("ghi_chu") or "Xe miễn phạt").strip()
    except OSError as exc:
        logger.warning("Không thể đọc danh sách xe miễn phạt %s: %s", csv_path, exc)
    return exempt_db


def find_exempt_note(
    plate_text: str,
    exempt_db: dict[str, str],
    match_threshold: float = 0.85,
) -> str | None:
    """Kiểm tra biển số có nằm trong danh sách miễn phạt không (hỗ trợ khớp xấp xỉ)."""
    clean_plate = normalize_plate(plate_text)
    if not clean_plate or not exempt_db:
        return None
    if clean_plate in exempt_db:
        return exempt_db[clean_plate]

    for db_plate, note in exempt_db.items():
        if difflib.SequenceMatcher(None, clean_plate, db_plate).ratio() >= match_threshold:
            return note
    return None


def detect_violations(
    model_general,
    frame: np.ndarray,
    plate_box: tuple[int, int, int, int],
) -> list[str]:
    """Phát hiện các dấu hiệu vi phạm giao thông dựa trên ngữ cảnh vật thể quanh biển số."""
    if model_general is None or frame is None or frame.size == 0:
        return []

    violations: list[str] = []
    try:
        results = model_general(frame)
        df = results.pandas().xyxy[0]

        px1, py1, px2, py2 = plate_box
        plate_center_x = (px1 + px2) / 2.0

        # 1. Kiểm tra đèn tín hiệu đỏ gần vị trí xe
        traffic_lights = df[df["name"] == "traffic light"]
        for _, tl in traffic_lights.iterrows():
            tl_x1, tl_y1, tl_x2, tl_y2 = tl["xmin"], tl["ymin"], tl["xmax"], tl["ymax"]
            if abs(tl_x1 - px1) < 200 and abs(tl_y1 - py1) < 200:
                tl_crop = frame[max(0, int(tl_y1)) : int(tl_y2), max(0, int(tl_x1)) : int(tl_x2)]
                if tl_crop.size > 0:
                    b_val, g_val, r_val = cv2.mean(tl_crop)[:3]
                    if r_val > g_val + 30 and r_val > b_val + 30:
                        violations.append("Đi sai đèn tín hiệu (đèn đỏ)")
                        break

        # 2. Kiểm tra đè vạch dừng (gần người đi bộ / biển STOP)
        crosswalks = df[df["name"].isin(["person", "stop sign"])]
        for _, cw in crosswalks.iterrows():
            cw_x1, cw_y1, cw_x2, cw_y2 = cw["xmin"], cw["ymin"], cw["xmax"], cw["ymax"]
            if py1 < cw_y2 and py2 > cw_y1 and abs(plate_center_x - (cw_x1 + cw_x2) / 2.0) < 100:
                violations.append("Đè vạch dừng")
                break

        # 3. Kiểm tra đỗ sai quy định (gần đồng hồ đỗ xe)
        parking_meters = df[df["name"] == "parking meter"]
        for _, pm in parking_meters.iterrows():
            if abs(pm["xmin"] - px1) < 150 and abs(pm["ymin"] - py1) < 150:
                violations.append("Đậu sai nơi quy định")
                break

        # 4. Kiểm tra lấn/đè làn giữa khung hình
        frame_width = frame.shape[1]
        if (px2 - px1) > 200 and (frame_width * 0.4 < plate_center_x < frame_width * 0.6):
            violations.append("Đè làn đường")

    except Exception as exc:
        logger.warning("Lỗi khi phân tích vi phạm giao thông: %s", exc)

    return violations


def append_history_record(
    plate: str,
    action: str,
    target: str,
    note: str,
    csv_path: Path = VIOLATION_HISTORY_CSV,
) -> None:
    """Ghi nối một bản ghi nhận diện/vi phạm vào file CSV lịch sử một cách an toàn luồng."""
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    with _CSV_LOCK:
        need_header = not csv_path.is_file() or csv_path.stat().st_size == 0
        with csv_path.open("a", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            if need_header:
                writer.writerow(HISTORY_COLUMNS)
            writer.writerow([timestamp, plate, action, target, note])


def read_history_records(csv_path: Path = VIOLATION_HISTORY_CSV) -> list[dict[str, str]]:
    """Đọc toàn bộ lịch sử từ file CSV; trả về danh sách rỗng nếu file chưa có hoặc rỗng."""
    if not csv_path.is_file() or csv_path.stat().st_size == 0:
        return []

    records: list[dict[str, str]] = []
    with _CSV_LOCK:
        with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                if not row:
                    continue
                records.append({col: (row.get(col) or "").strip() for col in HISTORY_COLUMNS})
    return records


def compute_history_stats(records: list[dict[str, str]]) -> dict[str, int]:
    """Tổng hợp số liệu thống kê cho trang `/stats`."""
    total = len(records)
    unique_plates = len({rec["BienSo"] for rec in records if rec.get("BienSo")})
    valid_count = 0
    violation_count = 0

    for rec in records:
        combined = f"{rec.get('HanhDong', '')} {rec.get('DoiTuong', '')}".upper()
        if "MIỄN" in combined or "KHÔNG VI PHẠM" in combined or "BÌNH THƯỜNG" in combined:
            valid_count += 1
        elif "VI PHẠM" in combined:
            violation_count += 1

    return {
        "total": total,
        "unique": unique_plates,
        "resident": valid_count,
        "guest": violation_count,
    }
