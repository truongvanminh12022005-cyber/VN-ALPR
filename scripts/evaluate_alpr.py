"""Đánh giá định lượng lõi ALPR trên bộ benchmark có nhãn và xuất bảng chỉ số Baseline.

Chỉ số: Detection Precision, Recall, mAP@0.5, CER, Plate-level Exact Match Accuracy và FPS,
phân tầng theo từng nhóm điều kiện trong `ground_truth.csv`. Xem docs/data_guidelines.md.

    python scripts/evaluate_alpr.py --check-only     # chỉ kiểm tra nhãn & chỉ tiêu phân tầng
    python scripts/evaluate_alpr.py                  # chạy trên data/benchmark/
"""

from __future__ import annotations

import argparse
import csv
import platform
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.config import DATA_DIR, DETECTION_CONFIG  # noqa: E402
from backend.core.plate_utils import levenshtein_distance, normalize_plate  # noqa: E402
from backend.core.preprocessing import crop_plate_roi  # noqa: E402

COLUMNS = ["filename", "plate_text", "vehicle_type", "lines", "lighting", "difficulty"]
ALLOWED_VALUES = {
    "vehicle_type": ("oto", "xemay"),
    "lines": ("1", "2"),
    "lighting": ("ngay", "dem"),
    "difficulty": ("thuong", "nghieng", "mo", "xa", "che", "loa"),
}
PLATE_TEXT_RE = re.compile(r"[A-Z0-9][A-Z0-9 .\-]*")
IOU_THRESHOLD = 0.5
BENCHMARK_QUOTAS = (
    ("vehicle_type", "oto", 70),
    ("vehicle_type", "xemay", 70),
    ("lines", "1", 40),
    ("lines", "2", 80),
    ("lighting", "ngay", 80),
    ("lighting", "dem", 50),
    ("difficulty", "nghieng", 30),
    ("difficulty", "mo", 30),
)

Box = tuple[float, float, float, float]


def check_quotas(plates: list[dict]) -> list[dict]:
    """Đối chiếu số lượng biển thực tế với chỉ tiêu tối thiểu từng tầng của bộ benchmark."""
    summary: list[dict] = []
    for column, value, target in BENCHMARK_QUOTAS:
        count = sum(
            1
            for plate in plates
            if value in (plate["tags"] if column == "difficulty" else (plate[column],))
        )
        summary.append(
            {
                "column": column,
                "value": value,
                "count": count,
                "target": target,
                "met": count >= target,
            }
        )
    return summary


def read_image(path: Path) -> np.ndarray | None:
    """Đọc ảnh BGR; dùng imdecode vì cv2.imread lỗi với đường dẫn có dấu trên Windows."""
    data = np.fromfile(path, dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None


def read_yolo_boxes(path: Path) -> list[Box]:
    """Đọc nhãn YOLO `class xc yc w h` (chuẩn hóa 0-1), trả về khung xyxy từ trái sang phải."""
    boxes: list[Box] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) != 5:
            raise ValueError(f"cần đúng 5 giá trị mỗi dòng, nhận được: '{line}'")
        xc, yc, w, h = (float(value) for value in parts[1:])
        if not (0 <= xc <= 1 and 0 <= yc <= 1 and 0 < w <= 1 and 0 < h <= 1):
            raise ValueError(f"tọa độ phải chuẩn hóa về 0-1: '{line}'")
        boxes.append((xc - w / 2, yc - h / 2, xc + w / 2, yc + h / 2))
    return sorted(boxes, key=lambda box: box[0] + box[2])


def load_ground_truth(data_dir: Path) -> tuple[list[dict], list[str], list[str]]:
    """Đọc và kiểm tra nhãn. Trả về `(danh_sach_bien, loi, canh_bao)`.

    Ảnh nằm ở `images/` (hoặc ngay trong `data_dir`), khung biển ở `labels/<tên ảnh>.txt`.
    Mỗi dòng CSV là một biển; ảnh nhiều biển thì ghi các dòng theo thứ tự trái sang phải.
    """
    csv_path = data_dir / "ground_truth.csv"
    images_dir = data_dir / "images" if (data_dir / "images").is_dir() else data_dir
    if not csv_path.is_file():
        return [], [f"Không tìm thấy file nhãn: {csv_path}"], []

    errors: list[str] = []
    warnings: list[str] = []
    plates: list[dict] = []
    by_image: dict[str, list[dict]] = defaultdict(list)

    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != COLUMNS:
            return [], [f"Header phải là {','.join(COLUMNS)}; đang là {reader.fieldnames}"], []
        for row in reader:
            where = f"Dòng {reader.line_num}"
            if None in row or None in row.values():
                errors.append(f"{where}: phải có đúng {len(COLUMNS)} cột")
                continue
            row = {key: value.strip() for key, value in row.items()}
            if not PLATE_TEXT_RE.fullmatch(row["plate_text"]):
                errors.append(f"{where}: plate_text không hợp lệ '{row['plate_text']}'")
            for column in ("vehicle_type", "lines", "lighting"):
                if row[column] not in ALLOWED_VALUES[column]:
                    errors.append(
                        f"{where}: {column}='{row[column]}' không thuộc {ALLOWED_VALUES[column]}"
                    )
            tags = row["difficulty"].split("|")
            if not set(tags) <= set(ALLOWED_VALUES["difficulty"]) or len(tags) != len(set(tags)):
                errors.append(
                    f"{where}: difficulty='{row['difficulty']}' phải gồm các thẻ "
                    f"{ALLOWED_VALUES['difficulty']}, nối bằng '|'"
                )
            elif "thuong" in tags and len(tags) > 1:
                errors.append(f"{where}: 'thuong' không đi kèm thẻ khó khác")
            if not row["filename"] or not (images_dir / row["filename"]).is_file():
                errors.append(f"{where}: không tìm thấy ảnh '{row['filename']}'")
            plate = {
                **row,
                "path": images_dir / row["filename"],
                "text": normalize_plate(row["plate_text"]),
                "tags": tags,
                "box": None,
            }
            plates.append(plate)
            by_image[row["filename"]].append(plate)

    if not plates and not errors:
        errors.append(f"File nhãn chưa có dòng dữ liệu nào: {csv_path}")

    without_boxes = []
    for filename, image_plates in by_image.items():
        label_path = data_dir / "labels" / f"{Path(filename).stem}.txt"
        if not label_path.is_file():
            without_boxes.append(filename)
            continue
        try:
            boxes = read_yolo_boxes(label_path)
        except ValueError as exc:
            errors.append(f"{label_path.name}: {exc}")
            continue
        if len(boxes) != len(image_plates):
            errors.append(
                f"{label_path.name}: có {len(boxes)} khung nhưng CSV có {len(image_plates)} biển"
            )
            continue
        for plate, box in zip(image_plates, boxes, strict=True):
            plate["box"] = box

    if without_boxes:
        warnings.append(
            f"{len(without_boxes)} ảnh thiếu labels/*.txt; Detection Recall của các ảnh này chỉ "
            f"đếm số biển, không kiểm tra IoU: {', '.join(without_boxes[:5])}"
        )
    images_per_text: dict[str, set[str]] = defaultdict(set)
    for plate in plates:
        images_per_text[plate["text"]].add(plate["filename"])
    for text, filenames in images_per_text.items():
        if len(filenames) > 1:
            warnings.append(f"Biển {text} lặp lại ở {len(filenames)} ảnh: {sorted(filenames)}")
    return plates, errors, warnings


def compute_iou(first: Box, second: Box) -> float:
    """Tính IoU của hai khung xyxy."""
    inter_w = min(first[2], second[2]) - max(first[0], second[0])
    inter_h = min(first[3], second[3]) - max(first[1], second[1])
    if inter_w <= 0 or inter_h <= 0:
        return 0.0
    inter = inter_w * inter_h
    area_first = (first[2] - first[0]) * (first[3] - first[1])
    area_second = (second[2] - second[0]) * (second[3] - second[1])
    return inter / (area_first + area_second - inter)


def match_detections(plates: list[dict], detections: list[dict]) -> dict[int, int]:
    """Ghép 1-1 biển thật với khung phát hiện, trả về `{chi_so_bien: chi_so_khung}`.

    Có khung nhãn: ưu tiên IoU cao nhất, chỉ nhận IoU >= 0,5. Không có khung nhãn: ghép theo
    chuỗi gần giống nhất, nên recall khi đó chỉ là phép đếm.
    """
    pairs: list[tuple[float, int, int]] = []
    for gt_idx, plate in enumerate(plates):
        for det_idx, det in enumerate(detections):
            if plate["box"] is None:
                pairs.append((levenshtein_distance(plate["text"], det["text"]), gt_idx, det_idx))
            else:
                iou = compute_iou(plate["box"], det["box"])
                if iou >= IOU_THRESHOLD:
                    pairs.append((-iou, gt_idx, det_idx))

    matched: dict[int, int] = {}
    for _, gt_idx, det_idx in sorted(pairs):
        if gt_idx not in matched and det_idx not in matched.values():
            matched[gt_idx] = det_idx
    return matched


def compute_ap50(total_gt: int, scored_matches: list[tuple[float, bool]]) -> float | None:
    """Tính Average Precision tại IoU >= 0,5 (mAP@0.5 đơn lớp) bằng nội suy toàn điểm."""
    if total_gt <= 0:
        return None
    if not scored_matches:
        return 0.0

    ordered = sorted(scored_matches, key=lambda item: item[0], reverse=True)
    precisions: list[float] = []
    recalls: list[float] = []
    tp = fp = 0
    for _, is_tp in ordered:
        if is_tp:
            tp += 1
        else:
            fp += 1
        precisions.append(tp / (tp + fp))
        recalls.append(tp / total_gt)

    mpre = [0.0, *precisions, 0.0]
    mrec = [0.0, *recalls, 1.0]
    for idx in range(len(mpre) - 2, -1, -1):
        mpre[idx] = max(mpre[idx], mpre[idx + 1])

    ap = 0.0
    for idx in range(1, len(mrec)):
        if mrec[idx] != mrec[idx - 1]:
            ap += (mrec[idx] - mrec[idx - 1]) * mpre[idx]
    return ap


def recognize(
    recognizer,
    frame: np.ndarray,
    plate_conf: float,
    ocr_conf: float,
    apply_vn_rules: bool = True,
) -> list[dict]:
    """Chạy trọn luồng phát hiện + OCR cho mọi biển; tọa độ trả về chuẩn hóa 0-1."""
    height, width = frame.shape[:2]
    detections = []
    for det in recognizer.detect_plates(frame, conf_threshold=plate_conf):
        crop = crop_plate_roi(
            frame,
            det["xmin"],
            det["ymin"],
            det["xmax"],
            det["ymax"],
            padding_ratio=DETECTION_CONFIG["roi_padding_ratio"],
        )
        try:
            text, _ = recognizer.read_plate_text(
                crop,
                conf_threshold=ocr_conf,
                apply_vn_rules=apply_vn_rules,
            )
        except TypeError:
            text, _ = recognizer.read_plate_text(crop, conf_threshold=ocr_conf)
        detections.append(
            {
                "text": normalize_plate(text),
                "confidence": float(det.get("confidence", 1.0)),
                "box": (
                    det["xmin"] / width,
                    det["ymin"] / height,
                    det["xmax"] / width,
                    det["ymax"] / height,
                ),
            }
        )
    return detections


def evaluate(
    recognizer,
    plates: list[dict],
    plate_conf: float,
    ocr_conf: float,
    detections_out: dict[str, list[dict]] | None = None,
    apply_vn_rules: bool = True,
) -> dict:
    """Điền `detected`/`predicted`/`det_conf` cho từng biển và trả về thời gian xử lý theo ảnh."""
    by_image: dict[str, list[dict]] = defaultdict(list)
    for plate in plates:
        by_image[plate["filename"]].append(plate)

    seconds: dict[str, float] = {}
    for filename, image_plates in by_image.items():
        frame = read_image(image_plates[0]["path"])
        if frame is None:
            raise ValueError(f"Không đọc được ảnh: {filename}")
        if not seconds:  # Lần suy luận đầu chậm bất thường nên chạy nháp, không tính vào FPS
            recognize(recognizer, frame, plate_conf, ocr_conf, apply_vn_rules=apply_vn_rules)
        start = time.perf_counter()
        detections = recognize(
            recognizer,
            frame,
            plate_conf,
            ocr_conf,
            apply_vn_rules=apply_vn_rules,
        )
        seconds[filename] = time.perf_counter() - start

        matched = match_detections(image_plates, detections)
        matched_det_indices = set(matched.values())
        for idx, plate in enumerate(image_plates):
            if idx in matched:
                det = detections[matched[idx]]
                plate["detected"] = True
                plate["predicted"] = det["text"]
                plate["det_conf"] = float(det.get("confidence", 1.0))
            else:
                plate["detected"] = False
                plate["predicted"] = ""
                plate["det_conf"] = None

        if detections_out is not None:
            detections_out[filename] = [
                {
                    "confidence": float(det.get("confidence", 1.0)),
                    "is_fp": det_idx not in matched_det_indices,
                }
                for det_idx, det in enumerate(detections)
            ]
    return seconds


def summarize(
    plates: list[dict],
    seconds: dict[str, float],
    detections_by_image: dict[str, list[dict]] | None = None,
) -> dict:
    """Tính chỉ số cho một nhóm biển (biển bị bỏ sót tính là sai toàn bộ ký tự ở mức e2e)."""
    detected = [plate for plate in plates if plate["detected"]]
    images = {plate["filename"] for plate in plates}

    def cer(group: list[dict]) -> float | None:
        total = sum(len(plate["text"]) for plate in group)
        wrong = sum(levenshtein_distance(plate["text"], plate["predicted"]) for plate in group)
        return wrong / total if total else None

    precision: float | None = None
    ap50: float | None = None
    if detections_by_image is not None:
        scored_matches: list[tuple[float, bool]] = [
            (float(plate.get("det_conf", 1.0)), True) for plate in detected
        ]
        for filename in images:
            for det in detections_by_image.get(filename, ()):
                if det.get("is_fp"):
                    scored_matches.append((float(det.get("confidence", 1.0)), False))
        total_preds = len(scored_matches)
        precision = (len(detected) / total_preds) if total_preds > 0 else None
        ap50 = compute_ap50(len(plates), scored_matches)

    return {
        "images": len(images),
        "plates": len(plates),
        "precision": precision,
        "recall": len(detected) / len(plates),
        "map50": ap50,
        "cer_ocr": cer(detected),
        "cer_e2e": cer(plates),
        "exact": sum(plate["predicted"] == plate["text"] for plate in plates) / len(plates),
        "fps": len(images) / sum(seconds[name] for name in images),
    }


def summarize_groups(
    plates: list[dict],
    seconds: dict[str, float],
    detections_by_image: dict[str, list[dict]] | None = None,
) -> list[tuple[str, dict]]:
    """Tính chỉ số cho toàn bộ và cho từng giá trị điều kiện có trong dữ liệu."""
    results = [("Tất cả", summarize(plates, seconds, detections_by_image=detections_by_image))]
    for column, values in ALLOWED_VALUES.items():
        for value in values:
            group = [
                plate
                for plate in plates
                if value in (plate["tags"] if column == "difficulty" else (plate[column],))
            ]
            if group:
                results.append(
                    (
                        f"{column}={value}",
                        summarize(group, seconds, detections_by_image=detections_by_image),
                    )
                )
    return results


def format_table(results: list[tuple[str, dict]]) -> str:
    """Dựng bảng Markdown từ kết quả phân tầng."""

    def percent(value: float | None) -> str:
        return "N/A" if value is None else f"{value:.1%}"

    lines = [
        "| Nhóm | Ảnh | Biển | Precision | Recall | mAP@0.5 | CER (OCR) | CER (e2e) "
        "| Exact Match | FPS |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, item in results:
        lines.append(
            f"| {name} | {item['images']} | {item['plates']} | {percent(item['precision'])} "
            f"| {percent(item['recall'])} | {percent(item['map50'])} "
            f"| {percent(item['cer_ocr'])} | {percent(item['cer_e2e'])} "
            f"| {percent(item['exact'])} | {item['fps']:.1f} |"
        )
    return "\n".join(lines)


def write_reports(output_dir: Path, report: str, plates: list[dict]) -> None:
    """Ghi bảng Baseline (Markdown) và kết quả từng biển (CSV) để phân tích lỗi."""
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "baseline.md").write_text(report, encoding="utf-8")
    fields = [*COLUMNS, "detected", "predicted", "edit_distance"]
    with (output_dir / "predictions.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for plate in plates:
            distance = levenshtein_distance(plate["text"], plate["predicted"])
            writer.writerow({**plate, "edit_distance": distance})


def main() -> int:
    for stream in (sys.stdout, sys.stderr):  # Console Windows mặc định không in được tiếng Việt
        stream.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="Đánh giá lõi ALPR trên bộ benchmark có nhãn.")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR / "benchmark")
    parser.add_argument("--output-dir", type=Path, help="Mặc định: <data-dir>/results")
    parser.add_argument("--plate-conf", type=float, default=DETECTION_CONFIG["web_plate_conf"])
    parser.add_argument("--ocr-conf", type=float, default=DETECTION_CONFIG["web_ocr_conf"])
    parser.add_argument("--check-only", action="store_true", help="Chỉ kiểm tra nhãn")
    parser.add_argument(
        "--no-vn-rules",
        action="store_true",
        help="Tắt hậu xử lý luật biển số VN khi đo OCR (so sánh trước/sau)",
    )
    args = parser.parse_args()

    plates, errors, warnings = load_ground_truth(args.data_dir)
    for warning in warnings:
        print(f"⚠️ {warning}")
    if errors:
        print(f"❌ Nhãn có {len(errors)} lỗi:")
        for error in errors:
            print(f"  - {error}")
        return 1

    image_count = len({plate["filename"] for plate in plates})
    print(f"✅ Nhãn hợp lệ: {image_count} ảnh, {len(plates)} biển")
    for column in ALLOWED_VALUES:
        values = [t for p in plates for t in (p["tags"] if column == "difficulty" else [p[column]])]
        print(f"  {column}: {dict(Counter(values))}")
    quotas = check_quotas(plates)
    missing = [q for q in quotas if not q["met"]]
    if missing:
        print("⚠️ Chưa đủ chỉ tiêu tối thiểu ở các tầng:")
        for item in missing:
            print(f"  - {item['column']}={item['value']}: {item['count']}/{item['target']}")
    else:
        print("✅ Đạt đủ toàn bộ chỉ tiêu tối thiểu các tầng benchmark.")
    if args.check_only:
        return 0

    import torch

    from backend.core.recognizer import PlateRecognizer

    detections_by_image: dict[str, list[dict]] = {}
    seconds = evaluate(
        PlateRecognizer(),
        plates,
        args.plate_conf,
        args.ocr_conf,
        detections_out=detections_by_image,
        apply_vn_rules=not args.no_vn_rules,
    )
    device = torch.cuda.get_device_name(0) if torch.cuda.is_available() else platform.processor()
    boxed = sum(plate["box"] is not None for plate in plates)
    report = (
        f"# Baseline VN-ALPR ({time.strftime('%Y-%m-%d')})\n\n"
        f"- Dữ liệu: {image_count} ảnh, {len(plates)} biển "
        f"({boxed} biển có khung nhãn, khớp khi IoU >= {IOU_THRESHOLD})\n"
        f"- Ngưỡng: plate_conf={args.plate_conf}, ocr_conf={args.ocr_conf}, "
        f"vn_rules={not args.no_vn_rules}\n"
        f"- Thiết bị: {device}, torch {torch.__version__}\n\n"
        f"{format_table(summarize_groups(plates, seconds, detections_by_image))}\n\n"
        "Precision và mAP@0.5 tính trên các khung phát hiện tại IoU >= 0,5. "
        "CER (OCR) chỉ tính trên biển đã phát hiện được; CER (e2e) và Exact Match tính trên mọi "
        "biển, biển bỏ sót coi như sai toàn bộ. FPS gồm phát hiện + OCR, không gồm đọc file.\n"
    )
    output_dir = args.output_dir or args.data_dir / "results"
    write_reports(output_dir, report, plates)
    print(f"\n{report}\nĐã ghi baseline.md và predictions.csv vào {output_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
