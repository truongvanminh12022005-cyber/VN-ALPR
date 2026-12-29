"""Tiền xử lý ảnh biển số: tăng tương phản, làm sắc nét và hiệu chỉnh góc nghiêng."""

import math

import cv2
import numpy as np

from backend.config import DETECTION_CONFIG

_SHARPEN_KERNEL = np.array(
    [
        [-1, -1, -1],
        [-1, 9, -1],
        [-1, -1, -1],
    ],
    dtype=np.float32,
)


def is_blurry_frame(
    frame: np.ndarray,
    threshold: float = DETECTION_CONFIG["blur_laplacian_threshold"],
) -> bool:
    """Đánh giá khung hình có bị mờ hay không bằng phương sai Laplacian.

    Trả về `True` nếu phương sai Laplacian < `threshold` (ảnh mờ), ngược lại `False`.
    # shortcut: ngưỡng Laplacian tĩnh nhạy với độ phân giải/nhiễu, hiệu chỉnh khi đổi camera.
    """
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
        raise ValueError("Ngưỡng đánh giá độ mờ phải là số thực hữu hạn >= 0.")
    if not math.isfinite(threshold) or threshold < 0:
        raise ValueError("Ngưỡng đánh giá độ mờ phải là số thực hữu hạn >= 0.")
    if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
        raise ValueError("Khung hình đầu vào không hợp lệ (None, rỗng hoặc sai kiểu).")
    if frame.ndim not in (2, 3):
        raise ValueError("Khung hình đầu vào phải có 2 chiều (grayscale) hoặc 3 chiều (ảnh màu).")
    if frame.ndim == 3 and frame.shape[2] not in (1, 3, 4):
        raise ValueError("Ảnh màu đầu vào phải có 1, 3 (BGR) hoặc 4 (BGRA) kênh.")
    if frame.dtype.kind not in ("u", "i", "f"):
        raise ValueError("Kiểu dữ liệu pixel của khung hình không hợp lệ.")

    if frame.ndim == 2:
        gray = frame
    elif frame.shape[2] == 1:
        gray = frame[:, :, 0]
    else:
        color_code = cv2.COLOR_BGRA2GRAY if frame.shape[2] == 4 else cv2.COLOR_BGR2GRAY
        src = (
            frame
            if frame.dtype in (np.uint8, np.uint16, np.float32)
            else frame.astype(np.float32)
        )
        gray = cv2.cvtColor(src, color_code)

    if gray.dtype not in (np.uint8, np.uint16, np.int16, np.float32, np.float64):
        gray = gray.astype(np.float64)

    laplacian_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    return laplacian_var < threshold


def pad_bbox(
    x1: int | float,
    y1: int | float,
    x2: int | float,
    y2: int | float,
    img_width: int,
    img_height: int,
    padding_ratio: float = DETECTION_CONFIG["roi_padding_ratio"],
) -> tuple[int, int, int, int]:
    """Mở rộng bounding box theo tỷ lệ padding mỗi phía và giới hạn trong biên ảnh."""
    if img_width <= 0 or img_height <= 0:
        raise ValueError("Kích thước ảnh phải lớn hơn 0.")
    if isinstance(padding_ratio, bool) or not isinstance(padding_ratio, (int, float)):
        raise ValueError("padding_ratio phải là số thực hữu hạn trong khoảng [0.0, 0.5].")
    if not math.isfinite(padding_ratio) or not (0.0 <= padding_ratio <= 0.5):
        raise ValueError("padding_ratio phải nằm trong khoảng [0.0, 0.5].")
    for coord in (x1, y1, x2, y2):
        if isinstance(coord, bool) or not isinstance(coord, (int, float)) or not math.isfinite(
            coord
        ):
            raise ValueError("Tọa độ bounding box phải là số thực hữu hạn.")
    if x2 <= x1 or y2 <= y1:
        raise ValueError("Bounding box không hợp lệ (cần x2 > x1 và y2 > y1).")

    # Dùng floor/ceil để tránh làm tròn về 0 với ROI nhỏ khi nhân tỷ lệ padding
    pad_x = (x2 - x1) * padding_ratio
    pad_y = (y2 - y1) * padding_ratio
    px1 = min(img_width, max(0, math.floor(x1 - pad_x)))
    py1 = min(img_height, max(0, math.floor(y1 - pad_y)))
    px2 = min(img_width, max(0, math.ceil(x2 + pad_x)))
    py2 = min(img_height, max(0, math.ceil(y2 + pad_y)))
    return px1, py1, px2, py2


def crop_plate_roi(
    frame: np.ndarray,
    x1: int | float,
    y1: int | float,
    x2: int | float,
    y2: int | float,
    padding_ratio: float = DETECTION_CONFIG["roi_padding_ratio"],
) -> np.ndarray:
    """Cắt vùng ROI biển số có thêm lề padding an toàn và trả về bản sao không sửa ảnh gốc."""
    if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
        raise ValueError("Khung hình đầu vào không hợp lệ (None, rỗng hoặc sai kiểu).")
    if frame.ndim not in (2, 3):
        raise ValueError("Khung hình đầu vào phải có 2 hoặc 3 chiều.")

    img_height, img_width = frame.shape[:2]
    px1, py1, px2, py2 = pad_bbox(x1, y1, x2, y2, img_width, img_height, padding_ratio)
    if px2 <= px1 or py2 <= py1:
        raise ValueError("Vùng ROI sau khi giới hạn biên ảnh bị rỗng.")
    return frame[py1:py2, px1:px2].copy()


def enhance_plate_image(img: np.ndarray) -> np.ndarray:
    """Tăng độ tương phản cục bộ (CLAHE) và làm sắc nét ảnh biển số trước khi OCR."""
    if img is None or img.size == 0:
        return img

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    sharpened = cv2.filter2D(enhanced, -1, _SHARPEN_KERNEL)
    return cv2.cvtColor(sharpened, cv2.COLOR_GRAY2BGR)


def enhance_contrast_lab(img: np.ndarray) -> np.ndarray:
    """Tăng độ tương phản trên kênh độ sáng L của không gian màu LAB."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    enhanced_l = clahe.apply(l_channel)
    merged = cv2.merge((enhanced_l, a_channel, b_channel))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def rotate_image(image: np.ndarray, angle: float) -> np.ndarray:
    """Xoay ảnh quanh tâm theo góc `angle` (đơn vị: độ)."""
    height, width = image.shape[:2]
    image_center = (width / 2.0, height / 2.0)
    rot_mat = cv2.getRotationMatrix2D(image_center, angle, 1.0)
    return cv2.warpAffine(image, rot_mat, (width, height), flags=cv2.INTER_LINEAR)


def compute_skew(src_img: np.ndarray, center_threshold: int = 0) -> float:
    """Ước lượng góc nghiêng (độ) của biển số dựa trên biến đổi Hough."""
    if src_img is None or src_img.size == 0 or src_img.ndim not in (2, 3):
        raise ValueError("Ảnh đầu vào phải là mảng 2 kênh (grayscale) hoặc 3 kênh (BGR).")

    height, width = src_img.shape[:2]
    blurred = cv2.medianBlur(src_img, 3)
    edges = cv2.Canny(
        blurred,
        threshold1=30,
        threshold2=100,
        apertureSize=3,
        L2gradient=True,
    )
    lines = cv2.HoughLinesP(
        edges,
        1,
        math.pi / 180,
        30,
        minLineLength=width / 1.5,
        maxLineGap=height / 3.0,
    )
    if lines is None or len(lines) == 0:
        return 0.0

    # Chuẩn hóa về (N, 4) để tương thích cả OpenCV 4.x (N, 1, 4) và OpenCV 5.x (N, 4)
    segments = np.asarray(lines).reshape(-1, 4)
    min_line_y = float("inf")
    best_segment = None
    for seg in segments:
        center_y = (seg[1] + seg[3]) / 2.0
        if center_threshold == 1 and center_y < 7:
            continue
        if center_y < min_line_y:
            min_line_y = center_y
            best_segment = seg

    if best_segment is None:
        return 0.0
    x1, y1, x2, y2 = best_segment
    angle_deg = math.degrees(math.atan2(y2 - y1, x2 - x1))
    return angle_deg if abs(angle_deg) <= 30.0 else 0.0


def deskew(
    src_img: np.ndarray,
    change_contrast: bool = False,
    center_threshold: int = 0,
) -> np.ndarray:
    """Xoay chỉnh lại ảnh biển số bị nghiêng."""
    target = enhance_contrast_lab(src_img) if change_contrast else src_img
    angle = compute_skew(target, center_threshold=center_threshold)
    return rotate_image(src_img, angle)
