"""Tiền xử lý ảnh biển số: tăng tương phản, làm sắc nét và hiệu chỉnh góc nghiêng."""

import math

import cv2
import numpy as np

_SHARPEN_KERNEL = np.array(
    [
        [-1, -1, -1],
        [-1, 9, -1],
        [-1, -1, -1],
    ],
    dtype=np.float32,
)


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
    if src_img is None or src_img.ndim not in (2, 3):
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

    min_line_y = float("inf")
    min_line_pos = 0
    for idx, line in enumerate(lines):
        for _x1, y1, _x2, y2 in line:
            center_y = (y1 + y2) / 2.0
            if center_threshold == 1 and center_y < 7:
                continue
            if center_y < min_line_y:
                min_line_y = center_y
                min_line_pos = idx

    angle_sum_deg = 0.0
    valid_count = 0
    for x1, y1, x2, y2 in lines[min_line_pos]:
        angle_deg = math.degrees(math.atan2(y2 - y1, x2 - x1))
        if abs(angle_deg) <= 30.0:
            angle_sum_deg += angle_deg
            valid_count += 1

    if valid_count == 0:
        return 0.0
    return angle_sum_deg / valid_count


def deskew(
    src_img: np.ndarray,
    change_contrast: bool = False,
    center_threshold: int = 0,
) -> np.ndarray:
    """Xoay chỉnh lại ảnh biển số bị nghiêng."""
    target = enhance_contrast_lab(src_img) if change_contrast else src_img
    angle = compute_skew(target, center_threshold=center_threshold)
    return rotate_image(src_img, angle)
