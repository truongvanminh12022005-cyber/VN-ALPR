"""Cấu hình tập trung đường dẫn và tham số cho toàn bộ hệ thống."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODELS_DIR = PROJECT_ROOT / "models"
VENDOR_YOLOV5_DIR = PROJECT_ROOT / "vendor" / "yolov5"
DATA_DIR = PROJECT_ROOT / "data"
SAMPLES_DIR = DATA_DIR / "samples"
LOGS_DIR = PROJECT_ROOT / "logs"

WEB_DIR = PROJECT_ROOT / "src" / "web"
TEMPLATES_DIR = WEB_DIR / "templates"
STATIC_DIR = WEB_DIR / "static"
UPLOAD_DIR = STATIC_DIR / "uploads"

LP_DETECTOR_MODEL = MODELS_DIR / "lp_detector.pt"
OCR_MODEL = MODELS_DIR / "ocr_characters.pt"
GENERAL_DETECTOR_MODEL = MODELS_DIR / "yolov5s.pt"

EXEMPT_VEHICLES_CSV = DATA_DIR / "xe_mien_phat.csv"
VIOLATION_HISTORY_CSV = DATA_DIR / "lich_su_vi_pham.csv"
VN_PLATE_RULES_JSON = DATA_DIR / "vn_plate_rules.json"
DEFAULT_DB_PATH = DATA_DIR / "vn_alpr.db"
DEFAULT_DATABASE_URL = f"sqlite:///{DEFAULT_DB_PATH.as_posix()}"

# Bảng ký tự biển số Việt Nam hợp lệ (dân sự chuẩn: bỏ I, J, O, Q, R, W)
VALID_PLATE_CHARS = "0123456789ABCDEFGHKLMNPSTUVXYZ"
# Bảng mở rộng theo ngữ cảnh cho biển đặc thù RM (rơ-moóc) và QT (tổ chức quốc tế)
SPECIAL_PLATE_CHARS = "0123456789ABCDEFGHKLMNPQRSTUVXYZ"

ALLOWED_UPLOAD_EXTENSIONS = {"png", "jpg", "jpeg", "mp4", "avi", "mov"}
MAX_VIDEO_FILE_SIZE_BYTES = 500 * 1024 * 1024  # 500 MB

DETECTION_CONFIG = {
    "desktop_plate_conf": 0.50,
    "web_plate_conf": 0.60,
    "desktop_ocr_conf": 0.60,
    "web_ocr_conf": 0.50,
    "clarity_threshold": 0.70,
    "review_conf_threshold": 0.70,
    "two_line_aspect_threshold": 0.45,
}

VIDEO_CONFIG = {
    "frame_skip": 5,
    "plate_confidence_threshold": 0.60,
    "ocr_confidence_threshold": 0.50,
    "clarity_threshold": 0.70,
    "default_fps": 30,
    "tracker_iou_threshold": 0.30,
    "tracker_max_age": 15,
    "tracker_min_votes": 2,
    "tracker_high_conf": 0.60,
    "tracker_low_conf": 0.35,
}
