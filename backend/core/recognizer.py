"""Nạp mô hình AI (YOLOv5 phát hiện biển số & YOLOv8 OCR) và thực hiện suy luận."""

import contextlib
import logging
import os
import pathlib
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

# Tắt tự động pip install của Ultralytics trước khi import YOLO để chạy ổn định khi offline
os.environ.setdefault("YOLO_AUTOINSTALL", "False")
os.environ.setdefault("YOLOv5_AUTOINSTALL", "False")

from ultralytics import YOLO  # noqa: E402

from backend.config import (
    DETECTION_CONFIG,
    GENERAL_DETECTOR_MODEL,
    LP_DETECTOR_MODEL,
    OCR_MODEL,
    VENDOR_YOLOV5_DIR,
)
from backend.core.plate_rules import postprocess_plate
from backend.core.plate_utils import sort_plate_characters
from backend.core.preprocessing import deskew, enhance_plate_image

logger = logging.getLogger(__name__)


@contextlib.contextmanager
def _windows_pathlib_compat():
    """Tương thích ngược khi nạp trọng số .pt huấn luyện trên Linux sang Windows."""
    if os.name != "nt":
        yield
        return
    original_posix = pathlib.PosixPath
    pathlib.PosixPath = pathlib.WindowsPath
    try:
        yield
    finally:
        pathlib.PosixPath = original_posix


def load_local_yolov5(weights_path: Path):
    """Nạp mô hình YOLOv5 từ thư mục `vendor/yolov5` nội bộ (hoạt động hoàn toàn offline)."""
    if not weights_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy file mô hình YOLOv5: {weights_path}")
    if not VENDOR_YOLOV5_DIR.is_dir():
        raise FileNotFoundError(f"Không tìm thấy thư mục YOLOv5 nội bộ: {VENDOR_YOLOV5_DIR}")

    os.environ.setdefault("YOLO_AUTOINSTALL", "False")
    os.environ.setdefault("YOLOv5_AUTOINSTALL", "False")
    if os.name == "nt" and "YOLOV5_CONFIG_DIR" not in os.environ:
        try:
            (Path.home() / "AppData" / "Roaming" / "Ultralytics").mkdir(parents=True, exist_ok=True)
        except OSError:
            fallback_cfg = Path(tempfile.gettempdir()) / "Ultralytics"
            fallback_cfg.mkdir(parents=True, exist_ok=True)
            os.environ["YOLOV5_CONFIG_DIR"] = str(fallback_cfg)
    yolov5_str = str(VENDOR_YOLOV5_DIR)
    if yolov5_str not in sys.path:
        sys.path.insert(0, yolov5_str)

    with _windows_pathlib_compat():
        return torch.hub.load(
            yolov5_str,
            "custom",
            path=str(weights_path),
            source="local",
        )


class PlateRecognizer:
    """Bộ nhận diện biển số kết hợp phát hiện vùng biển số (YOLOv5) và đọc ký tự (YOLOv8)."""

    def __init__(
        self,
        detect_weights: Path = LP_DETECTOR_MODEL,
        ocr_weights: Path = OCR_MODEL,
        general_weights: Path = GENERAL_DETECTOR_MODEL,
        load_general_model: bool = False,
    ) -> None:
        if not ocr_weights.is_file():
            raise FileNotFoundError(f"Không tìm thấy file mô hình OCR: {ocr_weights}")

        self.model_detect = load_local_yolov5(detect_weights)
        with _windows_pathlib_compat():
            self.model_ocr = YOLO(str(ocr_weights))
        self.model_general = (
            load_local_yolov5(general_weights) if load_general_model else None
        )

    def detect_plates(
        self,
        frame: np.ndarray,
        conf_threshold: float = DETECTION_CONFIG["web_plate_conf"],
    ) -> list[dict]:
        """Phát hiện các vùng biển số trong ảnh, sắp xếp giảm dần theo độ tin cậy."""
        if frame is None or frame.size == 0:
            return []

        frame_h, frame_w = frame.shape[:2]
        results = self.model_detect(frame)

        plates: list[dict] = []
        if hasattr(results, "pandas"):
            df = results.pandas().xyxy[0]
            valid = df[df["confidence"] > conf_threshold].sort_values(
                by="confidence", ascending=False
            )
            for _, row in valid.iterrows():
                xmin = max(0, int(row["xmin"]))
                ymin = max(0, int(row["ymin"]))
                xmax = min(frame_w, int(row["xmax"]))
                ymax = min(frame_h, int(row["ymax"]))
                if xmax > xmin and ymax > ymin:
                    plates.append(
                        {
                            "xmin": xmin,
                            "ymin": ymin,
                            "xmax": xmax,
                            "ymax": ymax,
                            "confidence": float(row["confidence"]),
                        }
                    )
        else:
            for res in results:
                for box in res.boxes:
                    conf = float(box.conf[0])
                    if conf <= conf_threshold:
                        continue
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    xmin, ymin = max(0, int(x1)), max(0, int(y1))
                    xmax, ymax = min(frame_w, int(x2)), min(frame_h, int(y2))
                    if xmax > xmin and ymax > ymin:
                        plates.append(
                            {
                                "xmin": xmin,
                                "ymin": ymin,
                                "xmax": xmax,
                                "ymax": ymax,
                                "confidence": conf,
                            }
                        )
            plates.sort(key=lambda item: item["confidence"], reverse=True)

        return plates

    def read_plate_text(
        self,
        crop_img: np.ndarray,
        conf_threshold: float = DETECTION_CONFIG["web_ocr_conf"],
        preprocess: bool = False,
        aspect_threshold: float = DETECTION_CONFIG["two_line_aspect_threshold"],
        apply_vn_rules: bool = True,
        use_deskew: bool = False,
    ) -> tuple[str, float]:
        """Nhận dạng, sắp xếp và hậu xử lý chuỗi ký tự theo luật biển số VN từ ảnh cắt biển."""
        if crop_img is None or crop_img.size == 0:
            return "", 0.0

        ocr_input = deskew(crop_img) if use_deskew else crop_img
        if preprocess:
            ocr_input = enhance_plate_image(ocr_input)
        results = self.model_ocr(ocr_input, verbose=False, conf=conf_threshold)

        chars: list[dict] = []
        for result in results:
            for box in result.boxes:
                conf = float(box.conf[0])
                if conf < conf_threshold:
                    continue
                cls_id = int(box.cls[0])
                char_str = str(self.model_ocr.names[cls_id])
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                chars.append(
                    {
                        "char": char_str,
                        "cx": (x1 + x2) / 2.0,
                        "cy": (y1 + y2) / 2.0,
                        "conf": conf,
                    }
                )

        height, width = ocr_input.shape[:2]
        raw_text, avg_conf = sort_plate_characters(
            chars,
            height=height,
            width=width,
            aspect_threshold=aspect_threshold,
            filter_valid_vn=True,
            allow_special_vn=apply_vn_rules,
        )
        if not raw_text or not apply_vn_rules:
            return raw_text, avg_conf

        post = postprocess_plate(raw_text)
        return (post["formatted"] if post["is_valid"] else raw_text), avg_conf
