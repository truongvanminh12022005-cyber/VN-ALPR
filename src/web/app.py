"""Ứng dụng Flask Web quản lý nhận diện biển số xe và giám sát vi phạm giao thông."""

import datetime
import io
import logging
import warnings
from pathlib import Path

import cv2
import pandas as pd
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

from src.config import (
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
from src.core.preprocessing import crop_plate_roi
from src.core.recognizer import PlateRecognizer
from src.core.violation import (
    append_history_record,
    compute_history_stats,
    load_exempt_vehicles,
    read_history_records,
)
from src.web.services import (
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


def create_app(
    recognizer: PlateRecognizer | None = None,
    upload_dir: Path = UPLOAD_DIR,
    exempt_csv: Path = EXEMPT_VEHICLES_CSV,
    history_csv: Path = VIOLATION_HISTORY_CSV,
) -> Flask:
    """Khởi tạo Flask app với các route giao diện và API nhận diện biển số."""
    app = Flask(
        __name__,
        template_folder=str(TEMPLATES_DIR),
        static_folder=str(STATIC_DIR),
    )
    app.config["UPLOAD_FOLDER"] = str(upload_dir)
    upload_dir.mkdir(parents=True, exist_ok=True)

    state = {
        "recognizer": recognizer,
        "camera": None,
        "is_running": True,
        "current_status": {
            "plate": "---",
            "status": "Đang chờ...",
            "color": "secondary",
            "timestamp": "",
            "image_path": "",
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

    def stream_camera_frames():
        rec = get_recognizer()
        exempt_db = load_exempt_vehicles(exempt_csv)
        if state["camera"] is None:
            state["camera"] = cv2.VideoCapture(0)

        while state["is_running"]:
            cam = state["camera"]
            if cam is None:
                break
            success, frame = cam.read()
            if not success:
                break

            processed = process_realtime_frame(
                recognizer=rec,
                frame=frame,
                current_status=state["current_status"],
                exempt_db=exempt_db,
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
        if state["camera"] is not None:
            state["camera"].release()
            state["camera"] = None
        return redirect(url_for("index"))

    @app.route("/history")
    def history():
        records = read_history_records(history_csv)
        return render_template("history.html", history=records)

    @app.route("/stats")
    def stats():
        records = read_history_records(history_csv)
        summary = compute_history_stats(records)
        return render_template("stats.html", **summary)

    @app.route("/export_excel")
    def export_excel():
        records = read_history_records(history_csv)
        if not records:
            return "Không có dữ liệu để xuất", 404

        df = pd.DataFrame(records)
        output = io.BytesIO()
        with pd.ExcelWriter(output, engine="openpyxl") as writer:
            df.to_excel(writer, sheet_name="LichSu", index=False)
        output.seek(0)
        return send_file(
            output,
            mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            as_attachment=True,
            download_name="lich_su_vi_pham.xlsx",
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
            return render_template(
                "upload_result.html",
                plate=result["raw_plate"] or "Không rõ",
                status=result["info_text"],
                color=result["color"],
                clarity=result["clarity"],
                image_url=url_for("static", filename=f"uploads/{result['result_filename']}"),
                crop_url=crop_url,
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
        records = read_history_records(history_csv)
        latest_ten = list(reversed(records[-10:]))
        return jsonify(latest_ten)

    @app.route("/api/manual_capture", methods=["POST"])
    def manual_capture():
        plate = state["current_status"].get("plate", "---")
        if plate in ("---", "", "Không rõ"):
            return jsonify({"success": False, "message": "Không có biển số để ghi nhận!"})

        crop_url = None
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

        append_history_record(
            plate=str(plate),
            action="GHI NHẬN THỦ CÔNG",
            target="Xe",
            note="Nhấn Space",
            csv_path=history_csv,
        )
        return jsonify(
            {
                "success": True,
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
            )
            if not result["ok"]:
                return jsonify({"success": False, "message": result["error"]}), 400

            crop_url = (
                url_for("static", filename=f"uploads/{result['crop_filename']}")
                if result["crop_filename"]
                else None
            )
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
                url_for("static", filename=f"uploads/{metadata_name}")
                if metadata_name
                else None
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

            append_history_record(
                plate=plate,
                action="NHẬN DIỆN THỦ CÔNG",
                target=f"{vehicle_type} - {status}".strip(" -"),
                note=f"Đã lưu thủ công: {violation_str}".rstrip(": "),
                csv_path=history_csv,
            )
            return jsonify({"success": True, "message": "Đã lưu kết quả"})
        except Exception as exc:
            logger.exception("Lỗi API /api/save_detection")
            return jsonify({"success": False, "message": str(exc)}), 500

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
