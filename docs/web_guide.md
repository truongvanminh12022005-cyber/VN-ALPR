# VN-ALPR — Tài Liệu Chi Tiết Phân Hệ Web Quản Trị

## 1. Tổng quan chức năng

Phân hệ Web (`backend/web/` và `frontend/`) cung cấp giao diện quản lý trực quan hoàn toàn trên trình duyệt cho hệ thống Nhận diện Biển số xe Việt Nam & Phát hiện Vi phạm Giao thông:

- **Giám sát Camera Realtime (`/`, `/realtime`):** Stream luồng MJPEG từ camera qua `/video_feed`, tự động phát hiện đa biển số, theo dõi & bỏ phiếu đa khung hình và cập nhật trạng thái mỗi giây.
- **Nhận diện Ảnh tĩnh (`/upload_image`):** Hỗ trợ kéo-thả ảnh (`PNG`, `JPG`, `JPEG`), hậu xử lý theo luật biển số VN (`data/vn_plate_rules.json`), đánh giá độ rõ (`Rõ` / `Mờ`), phân loại phương tiện (`Xe máy`, `Ô tô`, `Xe bus`), kiểm tra danh sách xe miễn phạt và cảnh báo vi phạm.
- **Phân tích Video (`/upload_video`):** Hỗ trợ `MP4`, `AVI`, `MOV` (tối đa 500 MB), tối ưu tốc độ bằng `frame_skip`, theo dõi biển số 2 tầng kết hợp bỏ phiếu đa số có trọng số (`backend/core/tracker.py`), xuất video kết quả kèm metadata overlay `<canvas>` và tự động đưa ca mờ/không đọc được vào hàng đợi duyệt.
- **Lịch sử & Thống kê (`/history`, `/stats`, `/export_excel`, `/export_csv`):** Quản lý nhật ký phát hiện từ CSDL SQLAlchemy (`data/outputs/vn_alpr.db`), vẽ biểu đồ tỷ lệ hợp lệ/vi phạm và xuất báo cáo Excel (`.xlsx`) / CSV.

## 2. Cấu hình xử lý (`backend/config.py`)

Các ngưỡng nhận diện và xử lý video được quản lý tập trung tại `backend/config.py`:

```python
DETECTION_CONFIG = {
    "web_plate_conf": 0.60,
    "web_ocr_conf": 0.50,
    "clarity_threshold": 0.70,
    "review_conf_threshold": 0.70,
    "two_line_aspect_threshold": 0.45,
}

VIDEO_CONFIG = {
    "frame_skip": 5,
    "plate_confidence_threshold": 0.60,
    "ocr_confidence_threshold": 0.50,
    "clarity_threshold": 0.70,
    "default_fps": 30,
}
```

- Muốn tăng tốc xử lý video dài: tăng `VIDEO_CONFIG["frame_skip"]` lên `8` hoặc `10`.
- Muốn bắt thêm các biển số ở xa/nhỏ: giảm `plate_confidence_threshold` xuống `0.45 - 0.50`.

## 3. Danh sách API Endpoints

| Phương thức | Đường dẫn | Mô tả |
|---|---|---|
| `GET` | `/api/get_latest` | Trả về JSON biển số và trạng thái mới nhất từ camera realtime |
| `GET` | `/api/status` | Alias trạng thái realtime cho trang `/realtime` |
| `GET` | `/api/get_history` | Trả về 10 bản ghi lịch sử gần nhất (mới nhất lên đầu) |
| `POST` | `/api/detect_image` | Tải ảnh lên, xử lý toàn bộ biển số trong khung hình, trả về danh sách `plates`, `total_plates`, `needs_review` và ảnh kết quả |
| `POST` | `/api/process_video` | Tải video lên, trả về danh sách biển số đã khử trùng lặp và URL metadata overlay |
| `POST` | `/api/save_detection` | Lưu thủ công một kết quả nhận diện vào CSDL (`detection_history`) |
| `POST` | `/api/manual_capture` | Chụp và ghi nhận biển số hiện tại từ camera khi nhấn phím `Space` |
| `POST` | `/api/manual_open` | API mô phỏng tín hiệu mở cổng/barie khẩn cấp |
| `GET` | `/api/review_queue` | Lấy danh sách các ca tin cậy thấp đang chờ duyệt thủ công (`status=pending\|approved\|rejected\|all`, `limit`) |
| `POST` | `/api/review_queue/<id>/approve` | Xác nhận & cập nhật chuỗi biển số chuẩn (`{"plate": "...", "note": "..."}`) và đóng cờ `needs_review` |
| `POST` | `/api/review_queue/<id>/reject` | Từ chối bản ghi phát hiện nhầm/không đọc được (`{"reason": "..."}`) và đóng cờ `needs_review` |
| `GET` | `/export_excel` | Xuất toàn bộ bảng `detection_history` ra file Excel (`.xlsx`) |
| `GET` | `/export_csv` | Xuất toàn bộ bảng `detection_history` ra file CSV tương thích 5 cột chuẩn |

## 4. Lưu trữ dữ liệu & nhật ký

- Tầng CSDL SQLAlchemy 2.0 (`backend/core/database.py`): mặc định dùng SQLite tại `data/outputs/vn_alpr.db`, đổi sang PostgreSQL qua biến môi trường `DATABASE_URL` với 2 bảng `detection_history` và `exempt_vehicles`.
- Quy tắc biển số cấu hình động: `data/vn_plate_rules.json`.
- Dữ liệu mẫu & tương thích CSV: `data/xe_mien_phat.csv` (`bien_so,ghi_chu`) và `data/lich_su_vi_pham.csv` (`ThoiGian,BienSo,HanhDong,DoiTuong,GhiChu`).
- File tải lên và ảnh cắt tạm thời: `frontend/static/uploads/` (đã được cấu hình bỏ qua trong `.gitignore`).
- File log hệ thống: `data/outputs/logs/app.log`.
