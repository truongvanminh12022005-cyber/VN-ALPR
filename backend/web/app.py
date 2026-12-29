"""Ứng dụng Flask Web quản lý nhận diện biển số xe và giám sát vi phạm giao thông."""

import datetime
import io
import logging
import os
import warnings
from pathlib import Path

import cv2
from flask import (
    Flask,
    Response,
    jsonify,
    redirect,
    render_template,
    request,
    send_file,
    url_for,
)
from werkzeug.utils import secure_filename

from backend.config import (
    ALLOWED_UPLOAD_EXTENSIONS,
    DETECTION_CONFIG,
    EXEMPT_VEHICLES_CSV,
    LOGS_DIR,
    MAX_VIDEO_FILE_SIZE_BYTES,
    STATIC_DIR,
    TEMPLATES_DIR,
    UPLOAD_DIR,
    VIOLATION_HISTORY_CSV,
)
from backend.core.database import DatabaseManager, DetectionHistory, resolve_database_url
from backend.core.preprocessing import crop_plate_roi
from backend.core.recognizer import PlateRecognizer
from backend.core.tracker import MultiFramePlateTracker
from backend.core.violation import compute_history_stats
from backend.web.services import (
    analyze_image_file,
    process_realtime_frame,
    process_video_file,
)

warnings.filterwarnings("ignore", category=UserWarning, module="werkzeug")


def _configure_logging() -> logging.Logger:
    """Thiết lập ghi log ra console và thư mục `logs/app.log`."""
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    log_file = LOGS_DIR / "app.log"
    root_logger = logging.getLogger()
    if not root_logger.handlers:
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
            handlers=[
                logging.FileHandler(log_file, encoding="utf-8"),
                logging.StreamHandler(),
            ],
        )
    logging.getLogger("werkzeug").setLevel(logging.ERROR)
    return logging.getLogger(__name__)


logger = _configure_logging()


def is_allowed_file(filename: str) -> bool:
    """Kiểm tra phần mở rộng của file tải lên có thuộc danh sách cho phép không."""
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_UPLOAD_EXTENSIONS


def _init_database_manager(
    database_url: str | None,
    exempt_csv: Path,
    history_csv: Path,
) -> DatabaseManager:
    """Khởi tạo `DatabaseManager` và đồng bộ dữ liệu nền từ CSV mẫu (nếu cần)."""
    if database_url:
        resolved_url = resolve_database_url(database_url)
    elif history_csv != VIOLATION_HISTORY_CSV and not os.environ.get("DATABASE_URL"):
        isolated_db = history_csv.with_suffix(".db")
        resolved_url = f"sqlite:///{isolated_db.as_posix()}"
    else:
        resolved_url = resolve_database_url()

    db_manager = DatabaseManager(resolved_url)
    db_manager.init_db()
    db_manager.seed_exempt_from_csv(exempt_csv)
    db_manager.seed_history_from_csv(history_csv, only_if_empty=True)
    return db_manager


def create_app(
    recognizer: PlateRecognizer | None = None,
    upload_dir: Path = UPLOAD_DIR,
    exempt_csv: Path = EXEMPT_VEHICLES_CSV,
    history_csv: Path = VIOLATION_HISTORY_CSV,
    database_url: str | None = None,
    db: DatabaseManager | None = None,
) -> Flask:
    """Khởi tạo Flask app với các route giao diện và API nhận diện biển số."""
    app = Flask(
        __name__,
        template_folder=str(TEMPLATES_DIR),
        static_folder=str(STATIC_DIR),
    )
    app.config["UPLOAD_FOLDER"] = str(upload_dir)
    upload_dir.mkdir(parents=True, exist_ok=True)

    db_manager = db or _init_database_manager(
        database_url=database_url,
        exempt_csv=exempt_csv,
        history_csv=history_csv,
    )
    app.extensions["db"] = db_manager

    state = {
        "recognizer": recognizer,
        "camera": None,
        "is_running": True,
        "tracker": MultiFramePlateTracker(),
        "frame_idx": 0,
        "current_status": {
            "plate": "---",
            "status": "Đang chờ...",
            "color": "secondary",
            "timestamp": "",
            "image_path": "",
            "plates": [],
            "total_plates": 0,
            "needs_review": False,
        },
    }

    def get_recognizer() -> PlateRecognizer:
        if state["recognizer"] is None:
            print("⏳ Đang tải Model...")
            state["recognizer"] = PlateRecognizer(load_general_model=True)
            print("✅ Model AI OK!")
        return state["recognizer"]

    def normalized_status() -> dict:
        snapshot = state["current_status"].copy()
        plate = snapshot.get("plate", "")
        if isinstance(plate, (list, tuple)):
            snapshot["plate"] = plate[0] if plate else ""
        return snapshot

    def serialize_review_item(record: DetectionHistory) -> dict[str, object]:
        payload = record.to_dict()
        crop_file = record.crop_filename
        payload["crop_url"] = (
            url_for("static", filename=f"uploads/{crop_file}") if crop_file else None
        )
        return payload

    def stream_camera_frames():
        rec = get_recognizer()
        exempt_db = db_manager.list_exempt_vehicles()
        if state["camera"] is None:
            state["camera"] = cv2.VideoCapture(0)

        while state["is_running"]:
            cam = state["camera"]
            if cam is None:
                break
            success, frame = cam.read()
            if not success:
                break

            state["frame_idx"] += 1
            processed = process_realtime_frame(
                recognizer=rec,
                frame=frame,
                current_status=state["current_status"],
                exempt_db=exempt_db,
                db=db_manager,
                upload_dir=upload_dir,
                review_cooldown_sec=3.0,
                tracker=state["tracker"],
                frame_idx=state["frame_idx"],
            )
            ok, buffer = cv2.imencode(".jpg", processed)
            if not ok:
                continue
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n"
            )

    @app.route("/")
    def index():
        return render_template("dashboard.html")

    @app.route("/realtime")
    def realtime():
        return render_template("realtime.html")

    @app.route("/video_feed")
    def video_feed():
        return Response(
            stream_camera_frames(),
            mimetype="multipart/x-mixed-replace; boundary=frame",
        )

    @app.route("/start_realtime")
    def start_realtime():
        state["is_running"] = True
        return redirect(url_for("realtime"))

    @app.route("/stop_realtime")
    def stop_realtime():
        state["is_running"] = False
        state["tracker"] = MultiFramePlateTracker()
        state["frame_idx"] = 0
        if state["camera"] is not None:
            state["camera"].release()
            state["camera"] = None
        return redirect(url_for("index"))

    @app.route("/history")
    def history():
        records = db_manager.list_history_records()
        return render_template("history.html", history=records)

    @app.route("/stats")
    def stats():
        records = db_manager.list_history_records()
        summary = compute_history_stats(records)
        return render_template("stats.html", **summary)

    @app.route("/export_excel")
    def export_excel():
        records = db_manager.list_history_records()
        if not records:
            return "Không có dữ liệu để xuất", 404

        excel_bytes = db_manager.export_history_to_excel_bytes()
        return send_file(
            io.BytesIO(excel_bytes),
            mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            as_attachment=True,
            download_name="lich_su_vi_pham.xlsx",
        )

    @app.route("/export_csv")
    def export_csv():
        records = db_manager.list_history_records()
        if not records:
            return "Không có dữ liệu để xuất", 404

        csv_bytes = db_manager.export_history_to_csv_text().encode("utf-8-sig")
        return send_file(
            io.BytesIO(csv_bytes),
            mimetype="text/csv; charset=utf-8",
            as_attachment=True,
            download_name="lich_su_vi_pham.csv",
        )

    @app.route("/upload_image", methods=["GET", "POST"])
    def upload_image():
        if request.method == "GET":
            return render_template("upload_image.html")

        file = request.files.get("file")
        if file is None or not file.filename or not is_allowed_file(file.filename):
            return redirect(request.url)

        filename = secure_filename(file.filename)
        filepath = upload_dir / filename
        file.save(str(filepath))

        try:
            result = analyze_image_file(
                recognizer=get_recognizer(),
                image_path=filepath,
                upload_dir=upload_dir,
                exempt_csv=exempt_csv,
                history_csv=history_csv,
                db=db_manager,
            )
            if not result["ok"]:
                return render_template("upload_result.html", error=result["error"])

            if not result["detected"]:
                return render_template(
                    "upload_result.html",
                    error=result["info_text"],
                )

            crop_url = (
                url_for("static", filename=f"uploads/{result['crop_filename']}")
                if result["crop_filename"]
                else None
            )
            formatted_plates: list[dict] = []
            for item in result.get("plates", []):
                entry = item.copy()
                item_crop = entry.pop("crop_filename", None)
                entry["crop_url"] = (
                    url_for("static", filename=f"uploads/{item_crop}") if item_crop else None
                )
                formatted_plates.append(entry)
            return render_template(
                "upload_result.html",
                plate=result["raw_plate"] or "Không rõ",
                status=result["info_text"],
                color=result["color"],
                clarity=result["clarity"],
                image_url=url_for("static", filename=f"uploads/{result['result_filename']}"),
                crop_url=crop_url,
                plates=formatted_plates,
                total_plates=result.get("total_plates", len(formatted_plates)),
                needs_review=result.get("needs_review", False),
                review_count=result.get("review_count", 0),
            )
        except Exception:
            logger.exception("Lỗi xử lý ảnh tại /upload_image")
            return render_template(
                "upload_result.html",
                error="Đã xảy ra lỗi nội bộ khi xử lý ảnh.",
            )

    @app.route("/upload_video", methods=["GET", "POST"])
    def upload_video():
        if request.method == "GET":
            return render_template("upload_video.html")

        file = request.files.get("file")
        if file is None or not file.filename or not is_allowed_file(file.filename):
            return redirect(request.url)

        filename = secure_filename(file.filename)
        filepath = upload_dir / filename
        file.save(str(filepath))

        plates, message, processed_video_name, metadata_name = process_video_file(
            recognizer=get_recognizer(),
            video_path=filepath,
            upload_dir=upload_dir,
            exempt_csv=exempt_csv,
            history_csv=history_csv,
            db=db_manager,
        )
        for item in plates:
            crop_file = item.pop("crop_filename", None)
            item["crop_url"] = (
                url_for("static", filename=f"uploads/{crop_file}") if crop_file else ""
            )

        processed_video_url = (
            url_for("static", filename=f"uploads/{processed_video_name}")
            if processed_video_name
            else None
        )
        metadata_url = (
            url_for("static", filename=f"uploads/{metadata_name}") if metadata_name else None
        )

        return render_template(
            "upload_video_result.html",
            plates=plates,
            message=message,
            video_url=url_for("static", filename=f"uploads/{filename}"),
            processed_video_url=processed_video_url,
            metadata_url=metadata_url,
        )

    @app.route("/video/<filename>")
    def serve_video(filename: str):
        safe_name = secure_filename(filename)
        if not safe_name or not safe_name.lower().endswith((".mp4", ".avi", ".mov")):
            return "File không hợp lệ", 400

        file_path = upload_dir / safe_name
        if not file_path.is_file():
            return "File không tìm thấy", 404

        if safe_name.lower().endswith(".avi"):
            mimetype = "video/x-msvideo"
        elif safe_name.lower().endswith(".mov"):
            mimetype = "video/quicktime"
        else:
            mimetype = "video/mp4"
        return send_file(str(file_path), mimetype=mimetype)

    @app.route("/api/get_latest")
    def get_latest():
        return jsonify(normalized_status())

    @app.route("/api/status")
    def api_status():
        return jsonify(normalized_status())

    @app.route("/api/get_history")
    def get_history():
        records = db_manager.list_history_records()
        latest_ten = list(reversed(records[-10:]))
        return jsonify(latest_ten)

    @app.route("/api/manual_capture", methods=["POST"])
    def manual_capture():
        plate = state["current_status"].get("plate", "---")
        if plate in ("---", "", "Không rõ"):
            return jsonify({"success": False, "message": "Không có biển số để ghi nhận!"})

        crop_url = None
        crop_name = None
        cam = state["camera"]
        if cam is not None:
            success, frame = cam.read()
            if success:
                try:
                    plates = get_recognizer().detect_plates(
                        frame,
                        conf_threshold=DETECTION_CONFIG["web_plate_conf"],
                    )
                    if plates:
                        top = plates[0]
                        crop = crop_plate_roi(
                            frame,
                            top["xmin"],
                            top["ymin"],
                            top["xmax"],
                            top["ymax"],
                            padding_ratio=DETECTION_CONFIG["roi_padding_ratio"],
                        )
                        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                        safe_plate = secure_filename(str(plate)) or "plate"
                        crop_name = f"manual_{safe_plate}_{ts}.jpg"
                        cv2.imwrite(str(upload_dir / crop_name), crop)
                        crop_url = url_for("static", filename=f"uploads/{crop_name}")
                except Exception as exc:
                    logger.warning("Không thể cắt ảnh biển số thủ công: %s", exc)

        record = db_manager.add_detection(
            plate=str(plate),
            action="GHI NHẬN THỦ CÔNG",
            target="Xe",
            note="Nhấn Space",
            confidence=1.0,
            clarity="Rõ",
            vehicle_type="Xe",
            source="manual",
            crop_filename=crop_name,
            needs_review=False,
        )
        return jsonify(
            {
                "success": True,
                "id": record.id,
                "message": f"Đã ghi nhận biển số {plate}!",
                "crop_url": crop_url,
            }
        )

    @app.route("/api/manual_open", methods=["POST"])
    def manual_open():
        logger.info("Nhận lệnh mở barie thủ công.")
        return jsonify({"success": True, "message": "Đã mở cổng!"})

    @app.route("/api/detect_image", methods=["POST"])
    def api_detect_image():
        try:
            file = request.files.get("file")
            if file is None:
                return jsonify({"success": False, "message": "Không có file được tải"}), 400
            if not file.filename or not is_allowed_file(file.filename):
                return jsonify({"success": False, "message": "File không hợp lệ"}), 400

            filename = secure_filename(file.filename)
            filepath = upload_dir / filename
            file.save(str(filepath))

            result = analyze_image_file(
                recognizer=get_recognizer(),
                image_path=filepath,
                upload_dir=upload_dir,
                exempt_csv=exempt_csv,
                history_csv=history_csv,
                db=db_manager,
            )
            if not result["ok"]:
                return jsonify({"success": False, "message": result["error"]}), 400

            crop_url = (
                url_for("static", filename=f"uploads/{result['crop_filename']}")
                if result["crop_filename"]
                else None
            )
            formatted_plates: list[dict] = []
            for item in result.get("plates", []):
                plate_entry = item.copy()
                item_crop = plate_entry.pop("crop_filename", None)
                plate_entry["crop_url"] = (
                    url_for("static", filename=f"uploads/{item_crop}") if item_crop else None
                )
                formatted_plates.append(plate_entry)

            return jsonify(
                {
                    "success": True,
                    "plate": result["plate"],
                    "clarity": result["clarity"],
                    "vehicle_type": result["vehicle_type"],
                    "status": result["status"],
                    "violations": result["violations"],
                    "info_text": result["info_text"],
                    "image_url": url_for(
                        "static", filename=f"uploads/{result['result_filename']}"
                    ),
                    "crop_url": crop_url,
                    "plates": formatted_plates,
                    "total_plates": result.get("total_plates", len(formatted_plates)),
                    "needs_review": result.get("needs_review", False),
                    "review_count": result.get("review_count", 0),
                }
            )
        except Exception as exc:
            logger.exception("Lỗi API /api/detect_image")
            return jsonify({"success": False, "message": f"Lỗi nội bộ: {exc}"}), 500

    @app.route("/api/process_video", methods=["POST"])
    def api_process_video():
        try:
            file = request.files.get("file")
            if file is None:
                return jsonify({"success": False, "message": "Không có file được tải"}), 400
            if not file.filename or not file.filename.lower().endswith((".mp4", ".avi", ".mov")):
                return (
                    jsonify(
                        {
                            "success": False,
                            "message": "File không hợp lệ. Chỉ chấp nhận MP4, AVI, MOV",
                        }
                    ),
                    400,
                )

            file.seek(0, 2)
            file_size = file.tell()
            file.seek(0)
            if file_size > MAX_VIDEO_FILE_SIZE_BYTES:
                size_mb = file_size // (1024 * 1024)
                return (
                    jsonify(
                        {
                            "success": False,
                            "message": f"File quá lớn ({size_mb}MB). Tối đa 500MB",
                        }
                    ),
                    400,
                )

            filename = secure_filename(file.filename)
            filepath = upload_dir / filename
            file.save(str(filepath))
            if not filepath.is_file():
                return jsonify({"success": False, "message": "Lỗi lưu file vào server"}), 500

            plates, message, processed_video_name, metadata_name = process_video_file(
                recognizer=get_recognizer(),
                video_path=filepath,
                upload_dir=upload_dir,
                exempt_csv=exempt_csv,
                history_csv=history_csv,
                db=db_manager,
            )
            for item in plates:
                crop_file = item.pop("crop_filename", None)
                item["crop_url"] = (
                    url_for("static", filename=f"uploads/{crop_file}") if crop_file else ""
                )

            processed_video_url = (
                url_for("static", filename=f"uploads/{processed_video_name}")
                if processed_video_name
                else None
            )
            metadata_url = (
                url_for("static", filename=f"uploads/{metadata_name}") if metadata_name else None
            )

            return jsonify(
                {
                    "success": True,
                    "message": message,
                    "plates": plates,
                    "video_url": url_for("static", filename=f"uploads/{filename}"),
                    "processed_video_url": processed_video_url,
                    "metadata_url": metadata_url,
                }
            )
        except Exception as exc:
            logger.exception("Lỗi API /api/process_video")
            return jsonify({"success": False, "message": f"Lỗi hệ thống: {exc}"}), 500

    @app.route("/api/save_detection", methods=["POST"])
    def api_save_detection():
        try:
            data = request.get_json(silent=True) or {}
            plate = str(data.get("plate") or "").strip()
            if not plate:
                return jsonify({"success": False, "message": "Không có biển số để lưu"})

            status = str(data.get("status") or "").strip()
            vehicle_type = str(data.get("vehicle_type") or "").strip()
            violations = data.get("violations") or []
            violation_str = ", ".join(str(v) for v in violations)

            record = db_manager.add_detection(
                plate=plate,
                action="NHẬN DIỆN THỦ CÔNG",
                target=f"{vehicle_type} - {status}".strip(" -"),
                note=f"Đã lưu thủ công: {violation_str}".rstrip(": "),
                confidence=1.0,
                clarity="Rõ",
                vehicle_type=vehicle_type or "Không xác định",
                source="manual",
                needs_review=False,
            )
            return jsonify({"success": True, "id": record.id, "message": "Đã lưu kết quả"})
        except Exception as exc:
            logger.exception("Lỗi API /api/save_detection")
            return jsonify({"success": False, "message": str(exc)}), 500

    @app.route("/api/review_queue", methods=["GET"])
    def api_review_queue():
        status_filter = (request.args.get("status") or "pending").strip().lower()
        if status_filter not in {"pending", "approved", "rejected", "all"}:
            return (
                jsonify(
                    {
                        "success": False,
                        "message": "Tham số status chỉ nhận: pending, approved, rejected hoặc all",
                    }
                ),
                400,
            )

        raw_limit = request.args.get("limit", "100")
        try:
            limit = max(1, min(500, int(raw_limit)))
        except ValueError:
            return jsonify({"success": False, "message": "Tham số limit phải là số nguyên"}), 400

        records = db_manager.list_review_queue(status=status_filter, limit=limit)
        items = [serialize_review_item(rec) for rec in records]
        return jsonify(
            {
                "success": True,
                "status": status_filter,
                "count": len(items),
                "items": items,
            }
        )

    @app.route("/api/review_queue/<int:record_id>/approve", methods=["POST"])
    def api_approve_review_item(record_id: int):
        data = request.get_json(silent=True) or {}
        approved_plate = str(
            data.get("plate") or data.get("plate_number") or data.get("corrected_plate") or ""
        ).strip()
        note = data.get("note")
        note_str = str(note).strip() if note is not None else None

        if not approved_plate:
            return (
                jsonify(
                    {
                        "success": False,
                        "message": "Vui lòng cung cấp chuỗi biển số chuẩn (`plate`).",
                    }
                ),
                400,
            )

        try:
            updated = db_manager.approve_review_item(
                record_id=record_id,
                approved_plate=approved_plate,
                note=note_str,
            )
        except ValueError as exc:
            return jsonify({"success": False, "message": str(exc)}), 400

        if updated is None:
            return (
                jsonify(
                    {
                        "success": False,
                        "message": f"Không tìm thấy bản ghi hàng đợi #{record_id}.",
                    }
                ),
                404,
            )

        return jsonify(
            {
                "success": True,
                "message": f"Đã duyệt và cập nhật biển số {updated.reviewed_plate}.",
                "item": serialize_review_item(updated),
            }
        )

    @app.route("/api/review_queue/<int:record_id>/reject", methods=["POST"])
    def api_reject_review_item(record_id: int):
        data = request.get_json(silent=True) or {}
        reason = data.get("reason") or data.get("note")
        reason_str = str(reason).strip() if reason is not None else None

        updated = db_manager.reject_review_item(record_id=record_id, reason=reason_str)
        if updated is None:
            return (
                jsonify(
                    {
                        "success": False,
                        "message": f"Không tìm thấy bản ghi hàng đợi #{record_id}.",
                    }
                ),
                404,
            )

        return jsonify(
            {
                "success": True,
                "message": f"Đã từ chối bản ghi hàng đợi #{record_id}.",
                "item": serialize_review_item(updated),
            }
        )

    return app


def run_web_app(host: str = "127.0.0.1", port: int = 5000, debug: bool = False) -> None:
    """Nạp mô hình AI và khởi chạy Flask Web Server."""
    print("⏳ Đang tải Model...")
    recognizer = PlateRecognizer(load_general_model=True)
    print("✅ Model AI OK!")
    flask_app = create_app(recognizer=recognizer)
    flask_app.run(host=host, port=port, debug=debug)


if __name__ == "__main__":
    run_web_app()
