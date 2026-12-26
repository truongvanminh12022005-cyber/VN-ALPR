"""Dịch vụ xử lý ảnh tĩnh, khung hình thời gian thực và video cho ứng dụng Web."""

import datetime
import json
import logging
from pathlib import Path

import cv2
import numpy as np

from src.config import DETECTION_CONFIG, EXEMPT_VEHICLES_CSV, VIDEO_CONFIG, VIOLATION_HISTORY_CSV
from src.core.plate_utils import (
    classify_vehicle_by_plate_box,
    find_canonical_plate,
    normalize_plate,
)
from src.core.preprocessing import crop_plate_roi, is_blurry_frame
from src.core.recognizer import PlateRecognizer
from src.core.violation import (
    append_history_record,
    detect_violations,
    find_exempt_note,
    load_exempt_vehicles,
)

logger = logging.getLogger(__name__)

_COLOR_BGR = {
    "success": (0, 255, 0),
    "warning": (0, 255, 255),
    "danger": (0, 0, 255),
}


def evaluate_plate_detection(
    recognizer: PlateRecognizer,
    frame: np.ndarray,
    plate_box: dict,
    exempt_db: dict[str, str],
    ocr_conf_threshold: float,
    clarity_threshold: float,
) -> dict:
    """Đọc OCR, phân loại xe, kiểm tra miễn phạt/vi phạm cho một vùng biển số đã phát hiện."""
    xmin, ymin = plate_box["xmin"], plate_box["ymin"]
    xmax, ymax = plate_box["xmax"], plate_box["ymax"]

    vehicle_type = classify_vehicle_by_plate_box(xmin, ymin, xmax, ymax)
    crop = crop_plate_roi(
        frame,
        xmin,
        ymin,
        xmax,
        ymax,
        padding_ratio=DETECTION_CONFIG["roi_padding_ratio"],
    )

    plate_text, avg_conf = recognizer.read_plate_text(
        crop,
        conf_threshold=ocr_conf_threshold,
    )
    clean_plate = normalize_plate(plate_text)

    exempt_note = find_exempt_note(clean_plate, exempt_db) if clean_plate else None
    violations = (
        []
        if exempt_note
        else detect_violations(recognizer.model_general, frame, (xmin, ymin, xmax, ymax))
    )

    is_clear = bool(plate_text) and avg_conf >= clarity_threshold
    clarity = "Rõ" if is_clear else "Mờ"

    if not is_clear:
        color_key = "danger"
        status = "Hình ảnh mờ"
        label = plate_text if plate_text else "Không rõ"
        info_text = f"{vehicle_type} - {label} (Mờ)"
    elif exempt_note:
        color_key = "success"
        status = f"Miễn phạt ({exempt_note})"
        info_text = f"{vehicle_type} - {plate_text} - {exempt_note}"
    elif violations:
        color_key = "warning"
        status = f"Vi phạm: {', '.join(violations)}"
        info_text = f"{vehicle_type} - {plate_text} - {status}"
    else:
        color_key = "success"
        status = "Không vi phạm"
        info_text = f"{vehicle_type} - {plate_text} - Bình thường"

    return {
        "xmin": xmin,
        "ymin": ymin,
        "xmax": xmax,
        "ymax": ymax,
        "crop": crop,
        "plate": plate_text,
        "clean": clean_plate,
        "avg_conf": avg_conf,
        "clarity": clarity,
        "vehicle_type": vehicle_type,
        "exempt_note": exempt_note,
        "violations": violations,
        "color": color_key,
        "bgr_color": _COLOR_BGR[color_key],
        "status": status,
        "info_text": info_text,
    }


def analyze_image_file(
    recognizer: PlateRecognizer,
    image_path: Path,
    upload_dir: Path,
    exempt_csv: Path = EXEMPT_VEHICLES_CSV,
    history_csv: Path = VIOLATION_HISTORY_CSV,
) -> dict:
    """Phân tích một file ảnh tĩnh, lưu ảnh kết quả & ảnh cắt biển số vào `upload_dir`."""
    frame = cv2.imread(str(image_path))
    if frame is None:
        return {"ok": False, "error": "Không thể đọc file ảnh."}

    plates = recognizer.detect_plates(
        frame,
        conf_threshold=DETECTION_CONFIG["web_plate_conf"],
    )
    if not plates:
        return {
            "ok": True,
            "detected": False,
            "plate": "",
            "clarity": "Mờ",
            "vehicle_type": "Không xác định",
            "status": "Không nhận diện",
            "color": "danger",
            "violations": [],
            "info_text": "Hình ảnh mờ hoặc không thể nhận diện biển số",
            "result_filename": image_path.name,
            "crop_filename": None,
        }

    exempt_db = load_exempt_vehicles(exempt_csv)
    eval_res = evaluate_plate_detection(
        recognizer=recognizer,
        frame=frame,
        plate_box=plates[0],
        exempt_db=exempt_db,
        ocr_conf_threshold=DETECTION_CONFIG["web_ocr_conf"],
        clarity_threshold=DETECTION_CONFIG["clarity_threshold"],
    )

    upload_dir.mkdir(parents=True, exist_ok=True)
    stem = image_path.stem
    crop_filename = f"crop_{stem}.jpg"
    cv2.imwrite(str(upload_dir / crop_filename), eval_res["crop"])

    annotated = frame.copy()
    cv2.rectangle(
        annotated,
        (eval_res["xmin"], eval_res["ymin"]),
        (eval_res["xmax"], eval_res["ymax"]),
        eval_res["bgr_color"],
        3,
    )
    result_filename = f"result_{image_path.name}"
    cv2.imwrite(str(upload_dir / result_filename), annotated)

    if eval_res["violations"] and eval_res["clean"]:
        append_history_record(
            plate=eval_res["plate"],
            action="PHÁT HIỆN VI PHẠM",
            target=eval_res["info_text"],
            note=f"Ảnh: {image_path.name}",
            csv_path=history_csv,
        )

    return {
        "ok": True,
        "detected": True,
        "plate": eval_res["plate"] if eval_res["clarity"] == "Rõ" else "",
        "raw_plate": eval_res["plate"],
        "clarity": eval_res["clarity"],
        "vehicle_type": eval_res["vehicle_type"],
        "status": eval_res["status"],
        "color": eval_res["color"],
        "violations": eval_res["violations"],
        "info_text": eval_res["info_text"],
        "result_filename": result_filename,
        "crop_filename": crop_filename,
    }


def process_realtime_frame(
    recognizer: PlateRecognizer,
    frame: np.ndarray,
    current_status: dict,
    exempt_db: dict[str, str],
) -> np.ndarray:
    """Xử lý một khung hình camera trực tiếp và cập nhật trạng thái hiện tại."""
    try:
        if is_blurry_frame(frame, threshold=DETECTION_CONFIG["blur_laplacian_threshold"]):
            logger.debug("Bỏ qua frame realtime bị mờ.")
            return frame

        plates = recognizer.detect_plates(
            frame,
            conf_threshold=DETECTION_CONFIG["web_plate_conf"],
        )
        if not plates:
            return frame

        eval_res = evaluate_plate_detection(
            recognizer=recognizer,
            frame=frame,
            plate_box=plates[0],
            exempt_db=exempt_db,
            ocr_conf_threshold=DETECTION_CONFIG["web_ocr_conf"],
            clarity_threshold=DETECTION_CONFIG["clarity_threshold"],
        )

        cv2.rectangle(
            frame,
            (eval_res["xmin"], eval_res["ymin"]),
            (eval_res["xmax"], eval_res["ymax"]),
            eval_res["bgr_color"],
            2,
        )
        if eval_res["plate"]:
            cv2.putText(
                frame,
                eval_res["plate"],
                (eval_res["xmin"], max(20, eval_res["ymin"] - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                eval_res["bgr_color"],
                2,
            )

        current_status["plate"] = eval_res["plate"] if eval_res["plate"] else "Không rõ"
        current_status["status"] = eval_res["status"] if eval_res["plate"] else "Không rõ"
        current_status["color"] = eval_res["color"]
        current_status["timestamp"] = datetime.datetime.now().strftime("%H:%M:%S")
    except Exception as exc:
        logger.warning("Lỗi xử lý frame realtime: %s", exc)

    return frame


def process_video_file(
    recognizer: PlateRecognizer,
    video_path: Path,
    upload_dir: Path,
    exempt_csv: Path = EXEMPT_VEHICLES_CSV,
    history_csv: Path = VIOLATION_HISTORY_CSV,
) -> tuple[list[dict], str, str | None, str | None]:
    """Xử lý file video, khử trùng lặp biển số qua các frame và xuất video kèm metadata."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        logger.error("Không thể mở video: %s", video_path)
        return [], "Không thể mở video", None, None

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = float(VIDEO_CONFIG["default_fps"])

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_count_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if width <= 0 or height <= 0:
        width, height = 1280, 720

    upload_dir.mkdir(parents=True, exist_ok=True)
    ts_suffix = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    video_stem = video_path.stem
    processed_video_name = f"processed_{video_stem}_{ts_suffix}.avi"
    processed_video_path = upload_dir / processed_video_name

    out = cv2.VideoWriter(
        str(processed_video_path),
        cv2.VideoWriter_fourcc(*"MJPG"),
        fps,
        (width, height),
    )
    if not out.isOpened():
        logger.warning("Codec MJPG không khả dụng, chuyển sang XVID.")
        out = cv2.VideoWriter(
            str(processed_video_path),
            cv2.VideoWriter_fourcc(*"XVID"),
            fps,
            (width, height),
        )
    if not out.isOpened():
        cap.release()
        return [], "Không thể khởi tạo bộ ghi video đầu ra", None, None

    exempt_db = load_exempt_vehicles(exempt_csv)
    plates_found: list[dict] = []
    seen_canonical: set[str] = set()
    canonical_list: list[str] = []
    detections_per_frame: dict[int, list[dict]] = {}

    frame_count = 0
    processed_frames = 0
    frame_skip = max(1, int(VIDEO_CONFIG["frame_skip"]))

    try:
        logger.info(
            "Bắt đầu xử lý video %s: %.1fs, %.1f FPS, %d frames",
            video_path.name,
            frame_count_total / fps if fps > 0 else 0.0,
            fps,
            frame_count_total,
        )

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_count += 1
            if frame_skip > 1 and frame_count % frame_skip != 0:
                out.write(frame)
                continue

            try:
                if is_blurry_frame(frame, threshold=DETECTION_CONFIG["blur_laplacian_threshold"]):
                    logger.debug("Bỏ qua frame video %d do bị mờ.", frame_count)
                    out.write(frame)
                    continue

                plates = recognizer.detect_plates(
                    frame,
                    conf_threshold=VIDEO_CONFIG["plate_confidence_threshold"],
                )
                if plates:
                    eval_res = evaluate_plate_detection(
                        recognizer=recognizer,
                        frame=frame,
                        plate_box=plates[0],
                        exempt_db=exempt_db,
                        ocr_conf_threshold=VIDEO_CONFIG["ocr_confidence_threshold"],
                        clarity_threshold=VIDEO_CONFIG["clarity_threshold"],
                    )
                    text = eval_res["plate"]
                    if text and eval_res["clean"]:
                        canonical_id = find_canonical_plate(eval_res["clean"], canonical_list)

                        cv2.rectangle(
                            frame,
                            (eval_res["xmin"], eval_res["ymin"]),
                            (eval_res["xmax"], eval_res["ymax"]),
                            eval_res["bgr_color"],
                            2,
                        )
                        cv2.putText(
                            frame,
                            text,
                            (eval_res["xmin"], max(20, eval_res["ymin"] - 10)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7,
                            eval_res["bgr_color"],
                            2,
                        )

                        if canonical_id not in seen_canonical:
                            seen_canonical.add(canonical_id)
                            crop_name = f"crop_{video_stem}_{canonical_id}_{frame_count}.jpg"
                            crop_saved = cv2.imwrite(str(upload_dir / crop_name), eval_res["crop"])

                            action_label = (
                                "PHÁT HIỆN VI PHẠM VIDEO"
                                if eval_res["violations"]
                                else "NHẬN DIỆN VIDEO"
                            )
                            append_history_record(
                                plate=eval_res["clean"],
                                action=action_label,
                                target=eval_res["info_text"],
                                note=(
                                    f"Video: {video_path.name}, Frame: {frame_count}, "
                                    f"Độ rõ: {eval_res['clarity']}"
                                ),
                                csv_path=history_csv,
                            )

                            plates_found.append(
                                {
                                    "plate": text,
                                    "clean": eval_res["clean"],
                                    "clean_id": canonical_id,
                                    "info": eval_res["info_text"],
                                    "color": eval_res["color"],
                                    "frame": frame_count,
                                    "timestamp": round(frame_count / fps, 2),
                                    "clarity": eval_res["clarity"],
                                    "crop_filename": crop_name if crop_saved else None,
                                    "vehicle_type": eval_res["vehicle_type"],
                                }
                            )

                        detections_per_frame.setdefault(frame_count, []).append(
                            {
                                "xmin": eval_res["xmin"],
                                "ymin": eval_res["ymin"],
                                "xmax": eval_res["xmax"],
                                "ymax": eval_res["ymax"],
                                "plate": text,
                                "clean": eval_res["clean"],
                                "clean_id": canonical_id,
                                "color": eval_res["color"],
                                "clarity": eval_res["clarity"],
                                "vehicle_type": eval_res["vehicle_type"],
                                "time": round(frame_count / fps, 3),
                            }
                        )
            except Exception as frame_err:
                logger.warning("Lỗi xử lý frame %d: %s", frame_count, frame_err)

            out.write(frame)
            processed_frames += 1

    finally:
        cap.release()
        out.release()

    metadata_name: str | None = f"metadata_{video_stem}_{ts_suffix}.json"
    try:
        metadata = {
            "fps": fps,
            "width": width,
            "height": height,
            "frames": {str(k): v for k, v in detections_per_frame.items()},
        }
        (upload_dir / metadata_name).write_text(
            json.dumps(metadata, ensure_ascii=False),
            encoding="utf-8",
        )
    except OSError as meta_err:
        logger.warning("Không thể lưu file metadata video: %s", meta_err)
        metadata_name = None

    logger.info(
        "Hoàn tất video %s: phát hiện %d biển số trên %d frames xử lý.",
        video_path.name,
        len(plates_found),
        processed_frames,
    )
    return (
        plates_found,
        f"Tìm thấy {len(plates_found)} biển số trong video",
        processed_video_name,
        metadata_name,
    )
