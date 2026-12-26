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

# Bảng ký tự biển số Việt Nam hợp lệ (không dùng I, O, Q theo quy chuẩn)
VALID_PLATE_CHARS = "0123456789ABCDEFGHKLMNPSTUVXYZ"

ALLOWED_UPLOAD_EXTENSIONS = {"png", "jpg", "jpeg", "mp4", "avi", "mov"}
MAX_VIDEO_FILE_SIZE_BYTES = 500 * 1024 * 1024  # 500 MB

DETECTION_CONFIG = {
    "desktop_plate_conf": 0.50,
    "web_plate_conf": 0.60,
    "desktop_ocr_conf": 0.60,
    "web_ocr_conf": 0.50,
    "clarity_threshold": 0.70,
    "two_line_aspect_threshold": 0.45,
    # Ảnh mẫu sắc nét: lap_var ~983-1578; mờ k=9: ~14-25 -> mặc định 100.0 (điều chỉnh theo camera)
    "blur_laplacian_threshold": 100.0,
    # Tỷ lệ padding mỗi phía của ROI biển số (mặc định 5%, khuyến nghị 0.05-0.10)
    "roi_padding_ratio": 0.05,
    # Ký tự liền kề trên ảnh mẫu cách nhau >= 25.6 px; mặc định 2.0 px chỉ gộp tâm trùng/nhiễu nhỏ
    "char_nms_center_tolerance": 2.0,
}

VIDEO_CONFIG = {
    "frame_skip": 5,
    "plate_confidence_threshold": 0.60,
    "ocr_confidence_threshold": 0.50,
    "clarity_threshold": 0.70,
    "default_fps": 30,
}
