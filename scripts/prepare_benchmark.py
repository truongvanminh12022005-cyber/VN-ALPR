"""Chuẩn bị ảnh cho bộ benchmark: lọc ảnh gần trùng, làm mờ vùng đầu người, xóa EXIF/GPS.

    python scripts/prepare_benchmark.py <thư mục ảnh gốc>

Ảnh gốc được giữ nguyên; ảnh đã xử lý ghi vào data/benchmark/images/ với tên bm_XXXX.jpg.
Việc làm mờ là tự động và có thể bỏ sót, nên BẮT BUỘC xem lại từng ảnh bằng mắt.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.config import DATA_DIR, GENERAL_DETECTOR_MODEL  # noqa: E402
from scripts.evaluate_alpr import read_image  # noqa: E402

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
HEAD_RATIO = 1 / 3  # Phần trên của khung người được làm mờ (đầu, mũ bảo hiểm, vai)
FULL_BODY_ASPECT = 1.5  # Cao/rộng thấp hơn mức này: chỉ thấy đầu-vai nên làm mờ cả khung


def difference_hash(image: np.ndarray) -> int:
    """Tính dHash 64 bit; hai ảnh gần giống nhau có số bit khác nhau nhỏ."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    return int("".join("1" if bit else "0" for bit in bits), 2)


def find_duplicate(value: int, known: dict[str, int], max_distance: int) -> str | None:
    """Trả về tên ảnh đã giữ có dHash cách `value` không quá `max_distance` bit."""
    for name, other in known.items():
        if (value ^ other).bit_count() <= max_distance:
            return name
    return None


def pixelate_heads(image: np.ndarray, people: list[tuple[int, int, int, int]]) -> None:
    """Làm mờ (pixelate) trực tiếp phần đầu của từng khung người `(x1, y1, x2, y2)`."""
    for x1, y1, x2, y2 in people:
        ratio = HEAD_RATIO if (y2 - y1) >= FULL_BODY_ASPECT * (x2 - x1) else 1
        region = image[y1 : y1 + max(1, round((y2 - y1) * ratio)), x1:x2]
        if region.size == 0:
            continue
        height, width = region.shape[:2]
        small = cv2.resize(region, (4, 4), interpolation=cv2.INTER_AREA)
        region[:] = cv2.resize(small, (width, height), interpolation=cv2.INTER_NEAREST)


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="Lọc trùng và làm mờ mặt cho ảnh benchmark.")
    parser.add_argument("input_dir", type=Path, help="Thư mục ảnh gốc (để ngoài repo)")
    parser.add_argument("--output-dir", type=Path, default=DATA_DIR / "benchmark" / "images")
    parser.add_argument("--max-distance", type=int, default=5, help="Ngưỡng dHash coi là trùng")
    args = parser.parse_args()

    output_dir = args.output_dir.resolve()
    sources = [
        path
        for path in sorted(args.input_dir.rglob("*"))
        if path.suffix.lower() in IMAGE_SUFFIXES and output_dir not in path.resolve().parents
    ]
    if not sources:
        print(f"❌ Không có ảnh .jpg/.jpeg/.png trong {args.input_dir}")
        return 1

    output_dir.mkdir(parents=True, exist_ok=True)
    known: dict[str, int] = {}
    next_index = 1
    for path in sorted(output_dir.glob("bm_*.jpg")):  # Cho phép chạy bổ sung nhiều đợt
        known[path.name] = difference_hash(read_image(path))
        next_index = max(next_index, int(path.stem.removeprefix("bm_")) + 1)

    from backend.core.recognizer import load_local_yolov5

    detector = load_local_yolov5(GENERAL_DETECTOR_MODEL)
    detector.classes = [0]  # Chỉ lấy lớp "person" của COCO
    detector.conf = 0.25

    kept = duplicates = 0
    for source in sources:
        image = read_image(source)
        if image is None:
            print(f"⚠️ Bỏ qua, không đọc được: {source.name}")
            continue
        value = difference_hash(image)
        duplicate_of = find_duplicate(value, known, args.max_distance)
        if duplicate_of:
            duplicates += 1
            print(f"Trùng: {source.name} ~ {duplicate_of}")
            continue

        boxes = detector(image[:, :, ::-1], size=1280).xyxy[0].tolist()
        people = [tuple(max(0, int(v)) for v in box[:4]) for box in boxes]
        pixelate_heads(image, people)

        name = f"bm_{next_index:04d}.jpg"
        # Mã hóa lại từ mảng điểm ảnh nên EXIF (GPS, thời gian chụp) không được ghi ra
        cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tofile(output_dir / name)
        known[name] = value
        next_index += 1
        kept += 1
        print(f"{source.name} -> {name} (làm mờ {len(people)} người)")

    print(f"\n✅ Giữ {kept} ảnh, bỏ {duplicates} ảnh trùng. Kết quả: {output_dir}")
    print("👉 Hãy xem lại TỪNG ảnh: che nốt khuôn mặt bị sót, bỏ ảnh có biển bị che nhầm.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
