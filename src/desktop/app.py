"""Ứng dụng Desktop Tkinter nhận diện biển số xe Việt Nam theo thời gian thực."""

import logging
import tkinter as tk
from tkinter import messagebox

import cv2
import numpy as np
from PIL import Image, ImageTk

from src.config import DETECTION_CONFIG
from src.core.preprocessing import crop_plate_roi
from src.core.recognizer import PlateRecognizer

logger = logging.getLogger(__name__)


class SimpleLPRApp:
    """Cửa sổ Tkinter hiển thị luồng camera và nhận diện biển số khi bấm phím SPACE."""

    def __init__(self, root: tk.Tk, recognizer: PlateRecognizer | None = None) -> None:
        self.root = root
        self.root.title("VN-ALPR - NHẬN DIỆN BIỂN SỐ XE VIỆT NAM")
        self.root.geometry("900x600")
        self.root.configure(bg="white")

        self.recognizer: PlateRecognizer | None = recognizer
        self.cap: cv2.VideoCapture | None = None
        self.current_frame: np.ndarray | None = None

        if self.recognizer is None:
            self._load_models()

        self._build_ui()
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)
        self._init_camera()

    def _load_models(self) -> None:
        """Tải mô hình phát hiện biển số và mô hình OCR."""
        print("⏳ Đang tải model...")
        try:
            self.recognizer = PlateRecognizer(load_general_model=False)
            print("✅ Model đã sẵn sàng!")
        except Exception as exc:
            logger.exception("Không thể tải mô hình AI")
            messagebox.showerror("Lỗi", f"Không thể tải mô hình AI!\n{exc}")

    def _build_ui(self) -> None:
        """Khởi tạo bố cục giao diện người dùng."""
        title_label = tk.Label(
            self.root,
            text="VN-ALPR — NHẬN DIỆN BIỂN SỐ XE VIỆT NAM",
            font=("Arial", 18, "bold"),
            bg="white",
            fg="black",
        )
        title_label.pack(pady=(20, 10))

        camera_frame = tk.Frame(self.root, bg="white", relief="ridge", bd=2)
        camera_frame.pack(pady=10, padx=20, fill=tk.BOTH, expand=True)
        self.lbl_video = tk.Label(
            camera_frame,
            bg="white",
            text="Đang tải camera...",
            font=("Arial", 12),
        )
        self.lbl_video.pack(fill=tk.BOTH, expand=True)

        result_frame = tk.Frame(
            self.root,
            bg="lightgray",
            relief="ridge",
            bd=2,
            padx=10,
            pady=10,
        )
        result_frame.pack(fill=tk.X, padx=20, pady=10)

        tk.Label(
            result_frame,
            text="BIỂN SỐ ĐỌC ĐƯỢC:",
            font=("Arial", 14, "bold"),
            bg="lightgray",
            fg="black",
        ).pack(anchor="w")
        self.lbl_result = tk.Label(
            result_frame,
            text="---",
            font=("Arial", 28, "bold"),
            bg="lightgray",
            fg="blue",
        )
        self.lbl_result.pack(pady=(5, 10))

        crop_frame = tk.Frame(result_frame, bg="white", relief="sunken", bd=1)
        crop_frame.pack(fill=tk.X, pady=5)
        self.lbl_crop = tk.Label(crop_frame, bg="white", text="Chưa có ảnh biển số")
        self.lbl_crop.pack(pady=5)

        instruction_label = tk.Label(
            self.root,
            text="💡 Bấm phím SPACE để chụp và đọc biển số",
            font=("Arial", 11),
            bg="white",
            fg="gray",
        )
        instruction_label.pack(side=tk.BOTTOM, pady=(10, 20))

    def _init_camera(self) -> None:
        """Mở kết nối webcam mặc định và bắt đầu vòng lặp cập nhật khung hình."""
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            print("⚠️ Không tìm thấy camera.")
            self.lbl_video.configure(text="Không tìm thấy thiết bị camera", font=("Arial", 12))
            return

        self.root.bind("<space>", self.trigger_detection)
        self.update_camera()

    def update_camera(self) -> None:
        """Đọc khung hình từ webcam và cập nhật lên giao diện Tkinter."""
        if self.cap is not None and self.cap.isOpened():
            ret, frame = self.cap.read()
            if ret:
                self.current_frame = frame
                frame_resized = cv2.resize(frame, (640, 360))
                rgb_img = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2RGB)
                img_tk = ImageTk.PhotoImage(image=Image.fromarray(rgb_img))
                self.lbl_video.imgtk = img_tk
                self.lbl_video.configure(image=img_tk, text="")

        self.root.after(15, self.update_camera)

    def trigger_detection(self, _event=None) -> None:
        """Thực hiện phát hiện và đọc biển số trên khung hình hiện tại khi nhấn SPACE."""
        if self.recognizer is None or self.current_frame is None:
            return

        frame = self.current_frame.copy()
        plates = self.recognizer.detect_plates(
            frame,
            conf_threshold=DETECTION_CONFIG["desktop_plate_conf"],
        )
        if not plates:
            self.lbl_result.configure(text="Không tìm thấy!", fg="#e74c3c")
            self.lbl_crop.configure(image="", text="Chưa có ảnh biển số")
            print("⚠️ Không thấy biển số nào.")
            return

        top_plate = plates[0]
        crop_img = crop_plate_roi(
            frame,
            top_plate["xmin"],
            top_plate["ymin"],
            top_plate["xmax"],
            top_plate["ymax"],
            padding_ratio=DETECTION_CONFIG["roi_padding_ratio"],
        )
        plate_text, _ = self.recognizer.read_plate_text(
            crop_img,
            conf_threshold=DETECTION_CONFIG["desktop_ocr_conf"],
            preprocess=True,
        )
        display_text = plate_text if plate_text else "Không đọc được"
        text_color = "#2ecc71" if plate_text else "#e74c3c"
        self.lbl_result.configure(text=display_text, fg=text_color)

        crop_h, crop_w = crop_img.shape[:2]
        if crop_h > 0 and crop_w > 0:
            crop_rgb = cv2.cvtColor(crop_img, cv2.COLOR_BGR2RGB)
            target_w = max(1, int(crop_w * (80.0 / crop_h)))
            crop_resized = cv2.resize(crop_rgb, (target_w, 80))
            img_crop_tk = ImageTk.PhotoImage(image=Image.fromarray(crop_resized))
            self.lbl_crop.configure(image=img_crop_tk, text="")
            self.lbl_crop.image = img_crop_tk

        print(f"✅ Đọc được: {display_text}")

    def on_close(self) -> None:
        """Giải phóng thiết bị camera trước khi đóng cửa sổ."""
        if self.cap is not None and self.cap.isOpened():
            self.cap.release()
        self.root.destroy()


def run_desktop_app() -> None:
    """Khởi chạy ứng dụng Desktop Tkinter."""
    root = tk.Tk()
    SimpleLPRApp(root)
    root.mainloop()


if __name__ == "__main__":
    run_desktop_app()
