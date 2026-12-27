"""Điểm chạy chính của hệ thống Web Nhận diện Biển số xe Việt Nam (VN-ALPR).

Cách chạy:
  - Khởi chạy Web server (Flask): python backend/main.py
  - Tùy chỉnh host/port: python backend/main.py --host 0.0.0.0 --port 5000
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def parse_args() -> argparse.Namespace:
    """Phân tích tham số dòng lệnh khởi chạy Web server VN-ALPR."""
    parser = argparse.ArgumentParser(
        description=(
            "VN-ALPR — Hệ thống Web Nhận diện Biển số xe Việt Nam & Giám sát Vi phạm Giao thông"
        )
    )
    parser.add_argument(
        "--web",
        action="store_true",
        help="Giữ tương thích lệnh cũ (hệ thống luôn khởi chạy ở chế độ Web server).",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Địa chỉ host khi chạy Web server (mặc định: 127.0.0.1).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=5000,
        help="Cổng kết nối khi chạy Web server (mặc định: 5000).",
    )
    return parser.parse_args()


def main() -> None:
    """Khởi chạy Web server Flask VN-ALPR."""
    args = parse_args()
    from backend.web.app import run_web_app

    run_web_app(host=args.host, port=args.port)


if __name__ == "__main__":
    main()
