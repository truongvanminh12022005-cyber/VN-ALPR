"""Dịch vụ xử lý ảnh tĩnh, khung hình thời gian thực và video cho ứng dụng Web."""

import datetime
import json
import logging
import time
from pathlib import Path

import cv2
import numpy as np

from src.config import DETECTION_CONFIG, EXEMPT_VEHICLES_CSV, VIDEO_CONFIG, VIOLATION_HISTORY_CSV
from src.core.database import DatabaseManager
from src.core.plate_utils import (
    classify_vehicle_by_plate_box,
    find_canonical_plate,
    normalize_plate,
)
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
_REALTIME_REVIEW_COOLDOWN: dict[tuple[int, str], float] = {}


def _resolve_detection_action(eval_res: dict, default_action: str) -> str:
    """Xác định nhãn hành động chuẩn hóa cho bản ghi lưu trữ từ kết quả đánh giá biển số."""
    if eval_res["needs_review"]:
        return "CẦN DUYỆT THỦ CÔNG"
    if eval_res["violations"]:
        return "PHÁT HIỆN VI PHẠM"
    if eval_res["exempt_note"]:
        return "XE MIỄN PHẠT"
    return default_action


def evaluate_plate_detection(
    recognizer: PlateRecognizer,
    frame: np.ndarray,
    plate_box: dict,
    exempt_db: dict[str, str],
    ocr_conf_threshold: float,
    clarity_threshold: float,
    review_conf_threshold: float | None = None,
) -> dict:
    """Đọc OCR, phân loại xe, kiểm tra miễn phạt/vi phạm và gắn cờ duyệt cho một biển số."""
    xmin, ymin = plate_box["xmin"], plate_box["ymin"]
    xmax, ymax = plate_box["xmax"], plate_box["ymax"]
    plate_conf = float(plate_box.get("confidence", 0.0))

    vehicle_type = classify_vehicle_by_plate_box(xmin, ymin, xmax, ymax)
    crop = frame[ymin:ymax, xmin:xmax].copy()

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

    effective_review_threshold = (
        clarity_threshold if review_conf_threshold is None else float(review_conf_threshold)
    )
    is_clear = bool(plate_text) and avg_conf >= clarity_threshold
    needs_review = (not bool(plate_text)) or (avg_conf < effective_review_threshold)
    clarity = "Rõ" if is_clear else "Mờ"

    if needs_review or not is_clear:
        color_key = "danger"
        status = "Cần duyệt thủ công (độ tin cậy thấp)"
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
        "bbox": [xmin, ymin, xmax, ymax],
        "crop": crop,
        "plate": plate_text,
        "clean": clean_plate,
        "avg_conf": float(avg_conf),
        "confidence": float(avg_conf),
        "plate_confidence": plate_conf,
        "clarity": clarity,
        "vehicle_type": vehicle_type,
        "exempt_note": exempt_note,
        "violations": violations,
        "needs_review": needs_review,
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
    db: DatabaseManager | None = None,
) -> dict:
    """Phân tích toàn bộ biển số trong file ảnh tĩnh, lưu ảnh kết quả & từng ảnh cắt."""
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
            "raw_plate": "",
            "clarity": "Mờ",
            "vehicle_type": "Không xác định",
            "status": "Không nhận diện",
            "color": "danger",
            "violations": [],
            "info_text": "Hình ảnh mờ hoặc không thể nhận diện biển số",
            "result_filename": image_path.name,
            "crop_filename": None,
            "plates": [],
            "total_plates": 0,
            "needs_review": False,
            "review_count": 0,
        }

    exempt_db = db.list_exempt_vehicles() if db is not None else load_exempt_vehicles(exempt_csv)
    review_threshold = DETECTION_CONFIG.get(
        "review_conf_threshold",
        DETECTION_CONFIG["clarity_threshold"],
    )

    upload_dir.mkdir(parents=True, exist_ok=True)
    stem = image_path.stem
    annotated = frame.copy()
    plate_results: list[dict] = []

    for idx, plate_box in enumerate(plates):
        eval_res = evaluate_plate_detection(
            recognizer=recognizer,
            frame=frame,
            plate_box=plate_box,
            exempt_db=exempt_db,
            ocr_conf_threshold=DETECTION_CONFIG["web_ocr_conf"],
            clarity_threshold=DETECTION_CONFIG["clarity_threshold"],
            review_conf_threshold=review_threshold,
        )

        crop_filename = f"crop_{stem}.jpg" if idx == 0 else f"crop_{stem}_{idx + 1}.jpg"
        cv2.imwrite(str(upload_dir / crop_filename), eval_res["crop"])

        cv2.rectangle(
            annotated,
            (eval_res["xmin"], eval_res["ymin"]),
            (eval_res["xmax"], eval_res["ymax"]),
            eval_res["bgr_color"],
            3,
        )
        overlay_label = eval_res["plate"] or ("CAN DUYET" if eval_res["needs_review"] else "")
        if overlay_label:
            cv2.putText(
                annotated,
                overlay_label,
                (eval_res["xmin"], max(20, eval_res["ymin"] - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                eval_res["bgr_color"],
                2,
            )

        history_id: int | None = None
        if db is not None:
            record = db.add_detection(
                plate=eval_res["plate"] or "Không rõ",
                action=_resolve_detection_action(eval_res, "NHẬN DIỆN ẢNH"),
                target=eval_res["info_text"],
                note=f"Ảnh: {image_path.name}",
                confidence=eval_res["avg_conf"],
                clarity=eval_res["clarity"],
                vehicle_type=eval_res["vehicle_type"],
                source="image",
                crop_filename=crop_filename,
                needs_review=eval_res["needs_review"],
            )
            history_id = record.id
        elif eval_res["violations"] and eval_res["clean"]:
            append_history_record(
                plate=eval_res["plate"],
                action="PHÁT HIỆN VI PHẠM",
                target=eval_res["info_text"],
                note=f"Ảnh: {image_path.name}",
                csv_path=history_csv,
            )

        plate_results.append(
            {
                "plate": eval_res["plate"] if eval_res["clarity"] == "Rõ" else "",
                "raw_plate": eval_res["plate"],
                "clean": eval_res["clean"],
                "confidence": round(eval_res["avg_conf"], 4),
                "plate_confidence": round(eval_res["plate_confidence"], 4),
                "clarity": eval_res["clarity"],
                "vehicle_type": eval_res["vehicle_type"],
                "exempt_note": eval_res["exempt_note"],
                "status": eval_res["status"],
                "color": eval_res["color"],
                "violations": eval_res["violations"],
                "info_text": eval_res["info_text"],
                "needs_review": eval_res["needs_review"],
                "bbox": eval_res["bbox"],
                "crop_filename": crop_filename,
                "history_id": history_id,
            }
        )

    result_filename = f"result_{image_path.name}"
    cv2.imwrite(str(upload_dir / result_filename), annotated)

    primary = plate_results[0]
    review_count = sum(1 for item in plate_results if item["needs_review"])

    return {
        "ok": True,
        "detected": True,
        "plate": primary["plate"],
        "raw_plate": primary["raw_plate"],
        "clarity": primary["clarity"],
        "vehicle_type": primary["vehicle_type"],
        "status": primary["status"],
        "color": primary["color"],
        "violations": primary["violations"],
        "info_text": primary["info_text"],
        "result_filename": result_filename,
        "crop_filename": primary["crop_filename"],
        "plates": plate_results,
        "total_plates": len(plate_results),
        "needs_review": review_count > 0,
        "review_count": review_count,
    }


def _should_enqueue_realtime_review(
    state_key: int,
    plate_signature: str,
    cooldown_sec: float,
) -> bool:
    """Kiểm tra cửa sổ cooldown để tránh ghi trùng lặp liên tục cùng 1 biển mờ trên luồng camera."""
    if cooldown_sec <= 0:
        return True
    now = time.monotonic()
    cache_key = (state_key, plate_signature)
    last_ts = _REALTIME_REVIEW_COOLDOWN.get(cache_key)
    if last_ts is not None and (now - last_ts) < cooldown_sec:
        return False
    _REALTIME_REVIEW_COOLDOWN[cache_key] = now
    return True


def process_realtime_frame(
    recognizer: PlateRecognizer,
    frame: np.ndarray,
    current_status: dict,
    exempt_db: dict[str, str],
    db: DatabaseManager | None = None,
    upload_dir: Path | None = None,
    review_cooldown_sec: float = 0.0,
) -> np.ndarray:
    """Xử lý toàn bộ biển số trên một khung hình camera trực tiếp và cập nhật trạng thái."""
    try:
        plates = recognizer.detect_plates(
            frame,
            conf_threshold=DETECTION_CONFIG["web_plate_conf"],
        )
        if not plates:
            return frame

        review_threshold = DETECTION_CONFIG.get(
            "review_conf_threshold",
            DETECTION_CONFIG["clarity_threshold"],
        )
        frame_plates: list[dict] = []
        now_label = datetime.datetime.now().strftime("%H:%M:%S")
        ts_suffix = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")

        for idx, plate_box in enumerate(plates):
            eval_res = evaluate_plate_detection(
                recognizer=recognizer,
                frame=frame,
                plate_box=plate_box,
                exempt_db=exempt_db,
                ocr_conf_threshold=DETECTION_CONFIG["web_ocr_conf"],
                clarity_threshold=DETECTION_CONFIG["clarity_threshold"],
                review_conf_threshold=review_threshold,
            )

            cv2.rectangle(
                frame,
                (eval_res["xmin"], eval_res["ymin"]),
                (eval_res["xmax"], eval_res["ymax"]),
                eval_res["bgr_color"],
                2,
            )
            label_text = eval_res["plate"] or ("CAN DUYET" if eval_res["needs_review"] else "")
            if label_text:
                cv2.putText(
                    frame,
                    label_text,
                    (eval_res["xmin"], max(20, eval_res["ymin"] - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    eval_res["bgr_color"],
                    2,
                )

            history_id: int | None = None
            crop_filename: str | None = None
            if db is not None and eval_res["needs_review"]:
                sig = eval_res["clean"] or f"box_{idx}_{eval_res['xmin'] // 20}"
                if _should_enqueue_realtime_review(id(current_status), sig, review_cooldown_sec):
                    if upload_dir is not None and eval_res["crop"].size > 0:
                        upload_dir.mkdir(parents=True, exist_ok=True)
                        crop_filename = f"realtime_review_{ts_suffix}_{idx + 1}.jpg"
                        cv2.imwrite(str(upload_dir / crop_filename), eval_res["crop"])
                    record = db.add_detection(
                        plate=eval_res["plate"] or "Không rõ",
                        action="CẦN DUYỆT THỦ CÔNG",
                        target=eval_res["info_text"],
                        note="Phát hiện realtime dưới ngưỡng tin cậy",
                        confidence=eval_res["avg_conf"],
                        clarity=eval_res["clarity"],
                        vehicle_type=eval_res["vehicle_type"],
                        source="realtime",
                        crop_filename=crop_filename,
                        needs_review=True,
                    )
                    history_id = record.id

            frame_plates.append(
                {
                    "plate": eval_res["plate"] if eval_res["plate"] else "Không rõ",
                    "clean": eval_res["clean"],
                    "confidence": round(eval_res["avg_conf"], 4),
                    "clarity": eval_res["clarity"],
                    "vehicle_type": eval_res["vehicle_type"],
                    "status": eval_res["status"],
                    "color": eval_res["color"],
                    "violations": eval_res["violations"],
                    "needs_review": eval_res["needs_review"],
                    "bbox": eval_res["bbox"],
                    "crop_filename": crop_filename,
                    "history_id": history_id,
                }
            )

        primary = frame_plates[0]
        current_status["plate"] = primary["plate"]
        current_status["status"] = primary["status"]
        current_status["color"] = primary["color"]
        current_status["timestamp"] = now_label
        current_status["plates"] = frame_plates
        current_status["total_plates"] = len(frame_plates)
        current_status["needs_review"] = any(item["needs_review"] for item in frame_plates)
    except Exception as exc:
        logger.warning("Lỗi xử lý frame realtime: %s", exc)

    return frame


def process_video_file(
    recognizer: PlateRecognizer,
    video_path: Path,
    upload_dir: Path,
    exempt_csv: Path = EXEMPT_VEHICLES_CSV,
    history_csv: Path = VIOLATION_HISTORY_CSV,
    db: DatabaseManager | None = None,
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

    exempt_db = db.list_exempt_vehicles() if db is not None else load_exempt_vehicles(exempt_csv)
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
                plates = recognizer.detect_plates(
                    frame,
                    conf_threshold=VIDEO_CONFIG["plate_confidence_threshold"],
                )
                for plate_box in plates:
                    eval_res = evaluate_plate_detection(
                        recognizer=recognizer,
                        frame=frame,
                        plate_box=plate_box,
                        exempt_db=exempt_db,
                        ocr_conf_threshold=VIDEO_CONFIG["ocr_confidence_threshold"],
                        clarity_threshold=VIDEO_CONFIG["clarity_threshold"],
                    )
                    text = eval_res["plate"]
                    if not (text and eval_res["clean"]):
                        continue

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
                            "CẦN DUYỆT THỦ CÔNG"
                            if eval_res["needs_review"]
                            else (
                                "PHÁT HIỆN VI PHẠM VIDEO"
                                if eval_res["violations"]
                                else "NHẬN DIỆN VIDEO"
                            )
                        )
                        note_text = (
                            f"Video: {video_path.name}, Frame: {frame_count}, "
                            f"Độ rõ: {eval_res['clarity']}"
                        )
                        if db is not None:
                            db.add_detection(
                                plate=eval_res["clean"],
                                action=action_label,
                                target=eval_res["info_text"],
                                note=note_text,
                                confidence=eval_res["avg_conf"],
                                clarity=eval_res["clarity"],
                                vehicle_type=eval_res["vehicle_type"],
                                source="video",
                                crop_filename=crop_name if crop_saved else None,
                                needs_review=eval_res["needs_review"],
                            )
                        else:
                            append_history_record(
                                plate=eval_res["clean"],
                                action=action_label,
                                target=eval_res["info_text"],
                                note=note_text,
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
                                "needs_review": eval_res["needs_review"],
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
                            "needs_review": eval_res["needs_review"],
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
