# VN-ALPR — Tài Liệu Chi Tiết Phân Hệ Web Quản Trị

## 1. Tổng quan chức năng

Phân hệ Web (`src/web/`) cung cấp giao diện quản lý trực quan qua trình duyệt cho hệ thống Nhận diện Biển số xe Việt Nam & Phát hiện Vi phạm Giao thông:

- **Giám sát Camera Realtime (`/`, `/realtime`):** Stream luồng MJPEG từ camera qua `/video_feed`, tự động phát hiện biển số và cập nhật trạng thái mỗi giây.
- **Nhận diện Ảnh tĩnh (`/upload_image`):** Hỗ trợ kéo-thả ảnh (`PNG`, `JPG`, `JPEG`), đánh giá độ rõ (`Rõ` / `Mờ`), phân loại phương tiện (`Xe máy`, `Ô tô`, `Xe bus`), kiểm tra danh sách xe miễn phạt và cảnh báo vi phạm.
- **Phân tích Video (`/upload_video`):** Hỗ trợ `MP4`, `AVI`, `MOV` (tối đa 500 MB), tối ưu tốc độ bằng `frame_skip`, gom nhóm biển số trùng qua nhiều frame bằng khoảng cách Levenshtein, xuất video kết quả kèm overlay bounding box theo thời gian thực trên `<canvas>`.
- **Lịch sử & Thống kê (`/history`, `/stats`, `/export_excel`):** Quản lý nhật ký phát hiện từ `data/lich_su_vi_pham.csv`, vẽ biểu đồ tỷ lệ hợp lệ/vi phạm và xuất báo cáo Excel (`.xlsx`).

## 2. Cấu hình xử lý (`src/config.py`)

Các ngưỡng nhận diện và xử lý video được quản lý tập trung tại `src/config.py`:

```python
DETECTION_CONFIG = {
    "desktop_plate_conf": 0.50,
    "web_plate_conf": 0.60,
    "desktop_ocr_conf": 0.60,
    "web_ocr_conf": 0.50,
    "clarity_threshold": 0.70,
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
| `POST` | `/api/detect_image` | Tải ảnh lên, trả về JSON biển số, loại xe, độ rõ, vi phạm và URL ảnh |
| `POST` | `/api/process_video` | Tải video lên, trả về danh sách biển số đã khử trùng lặp và URL metadata overlay |
| `POST` | `/api/save_detection` | Lưu thủ công một kết quả nhận diện vào `data/lich_su_vi_pham.csv` |
| `POST` | `/api/manual_capture` | Chụp và ghi nhận biển số hiện tại từ camera khi nhấn phím `Space` |
| `POST` | `/api/manual_open` | API mô phỏng tín hiệu mở cổng/barie khẩn cấp |

## 4. Lưu trữ dữ liệu & nhật ký

- Danh sách xe ưu tiên / miễn phạt: `data/xe_mien_phat.csv` (`bien_so,ghi_chu`).
- Lịch sử nhận diện & vi phạm: `data/lich_su_vi_pham.csv` (`ThoiGian,BienSo,HanhDong,DoiTuong,GhiChu`).
- File tải lên và ảnh cắt tạm thời: `src/web/static/uploads/` (đã được cấu hình bỏ qua trong `.gitignore`).
- File log hệ thống: `logs/app.log`.
