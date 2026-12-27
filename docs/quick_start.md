# VN-ALPR — Hướng Dẫn Khởi Động Nhanh Hệ Thống Web (Quick Start)

## 1. Cài đặt môi trường

Mở PowerShell hoặc Terminal tại thư mục gốc của dự án:

```powershell
# Tạo và kích hoạt môi trường ảo
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Cài đặt các thư viện phụ thuộc cho Backend & Core AI
pip install -r backend/requirements.txt
```

## 2. Khởi chạy hệ thống Web (Flask)

Khởi chạy Web server trực tiếp từ **thư mục gốc** của dự án:

```powershell
python backend/main.py
```

*(Hỗ trợ tùy chỉnh địa chỉ/cổng qua `--host` và `--port`, ví dụ: `python backend/main.py --host 0.0.0.0 --port 5000`.)*

Sau khi màn hình báo `✅ Model AI OK!`, mở **trình duyệt web** truy cập:
- Trang chủ giám sát trực tiếp: `http://127.0.0.1:5000/`
- Màn hình camera thời gian thực: `http://127.0.0.1:5000/realtime`
- Nhận diện qua ảnh tĩnh: `http://127.0.0.1:5000/upload_image`
- Nhận diện qua video: `http://127.0.0.1:5000/upload_video`
- Lịch sử nhận diện & xuất Excel/CSV: `http://127.0.0.1:5000/history`
- Thống kê trực quan: `http://127.0.0.1:5000/stats`

## 3. Thử nghiệm nhanh với dữ liệu mẫu

Dự án có sẵn 3 ảnh thực tế tại thư mục `data/samples/` để kiểm thử ngay trên trang `/upload_image`:
- `data/samples/sample_car_plate.jpg`: Ảnh ô tô biển vàng 2 dòng (`63E-000.06`).
- `data/samples/sample_multi_vehicles.jpg`: Ảnh giao thông nhiều phương tiện (ô tô và xe máy).
- `data/samples/sample_red_light.jpg`: Ảnh phương tiện dừng tại chốt đèn tín hiệu giao thông.

## 4. Chạy bộ kiểm thử tự động

```powershell
python -m unittest discover -s backend/tests -t . -v
```
