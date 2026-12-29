"""Cấu hình tập trung đường dẫn và tham số cho toàn bộ hệ thống."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = PROJECT_ROOT / "backend"
FRONTEND_DIR = PROJECT_ROOT / "frontend"

MODELS_DIR = BACKEND_DIR / "models"
VENDOR_YOLOV5_DIR = BACKEND_DIR / "vendor" / "yolov5"
DATA_DIR = PROJECT_ROOT / "data"
OUTPUTS_DIR = DATA_DIR / "outputs"
SAMPLES_DIR = DATA_DIR / "samples"
LOGS_DIR = OUTPUTS_DIR / "logs"

WEB_DIR = BACKEND_DIR / "web"
TEMPLATES_DIR = FRONTEND_DIR / "templates"
STATIC_DIR = FRONTEND_DIR / "static"
UPLOAD_DIR = STATIC_DIR / "uploads"

LP_DETECTOR_MODEL = MODELS_DIR / "lp_detector.pt"
OCR_MODEL = MODELS_DIR / "ocr_characters.pt"
GENERAL_DETECTOR_MODEL = MODELS_DIR / "yolov5s.pt"

EXEMPT_VEHICLES_CSV = DATA_DIR / "xe_mien_phat.csv"
VIOLATION_HISTORY_CSV = DATA_DIR / "lich_su_vi_pham.csv"
VN_PLATE_RULES_JSON = DATA_DIR / "vn_plate_rules.json"
DEFAULT_DB_PATH = OUTPUTS_DIR / "vn_alpr.db"
DEFAULT_DATABASE_URL = f"sqlite:///{DEFAULT_DB_PATH.as_posix()}"

# Bảng ký tự biển số Việt Nam hợp lệ (dân sự chuẩn: bỏ I, J, O, Q, R, W)
VALID_PLATE_CHARS = "0123456789ABCDEFGHKLMNPSTUVXYZ"
# Bảng mở rộng theo ngữ cảnh cho biển đặc thù RM (rơ-moóc) và QT (tổ chức quốc tế)
SPECIAL_PLATE_CHARS = "0123456789ABCDEFGHKLMNPQRSTUVXYZ"

ALLOWED_UPLOAD_EXTENSIONS = {"png", "jpg", "jpeg", "mp4", "avi", "mov"}
MAX_VIDEO_FILE_SIZE_BYTES = 500 * 1024 * 1024  # 500 MB

DETECTION_CONFIG = {
    "web_plate_conf": 0.60,
    "web_ocr_conf": 0.50,
    "clarity_threshold": 0.70,
    "review_conf_threshold": 0.70,
    "two_line_aspect_threshold": 0.45,
    # Ảnh mẫu sắc nét: lap_var 983-1578; mờ k=9: 14-25 -> mặc định 100.0 (tùy chỉnh theo camera)
    "blur_laplacian_threshold": 100.0,
    # Padding mỗi phía ROI biển số (5%, khuyến nghị 0.05-0.10)
    "roi_padding_ratio": 0.05,
    # OCR lặp thực tế: ~0.14 px; ký tự liền kề >= 8.1 px (biển xa ~70 px) -> mặc định 2.0 px
    "char_nms_center_tolerance": 2.0,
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
