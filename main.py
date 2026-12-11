"""Điểm chạy chính của hệ thống Nhận diện Biển số xe Việt Nam.

Cách chạy:
  - Giao diện Desktop (mặc định): python main.py
  - Giao diện Web Quản trị (Flask): python main.py --web
"""

import argparse


def parse_args() -> argparse.Namespace:
    """Phân tích tham số dòng lệnh để chọn chế độ chạy Desktop hoặc Web."""
    parser = argparse.ArgumentParser(
        description=(
            "VN-ALPR — Hệ thống Nhận diện Biển số xe Việt Nam & Phát hiện Vi phạm Giao thông"
        )
    )
    parser.add_argument(
        "--mode",
        choices=("desktop", "web"),
        default="desktop",
        help="Chế độ giao diện cần khởi chạy (mặc định: desktop).",
    )
    parser.add_argument(
        "--web",
        action="store_true",
        help="Phím tắt khởi chạy nhanh giao diện Web Flask (tương đương --mode web).",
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
    """Điều phối khởi chạy ứng dụng theo chế độ người dùng chọn."""
    args = parse_args()
    if args.web or args.mode == "web":
        from src.web.app import run_web_app

        run_web_app(host=args.host, port=args.port)
    else:
        from src.desktop.app import run_desktop_app

        run_desktop_app()


if __name__ == "__main__":
    main()
