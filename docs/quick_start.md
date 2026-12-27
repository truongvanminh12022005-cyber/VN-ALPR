# VN-ALPR — Hướng Dẫn Khởi Động Nhanh (Quick Start)

## 1. Cài đặt môi trường

Mở PowerShell hoặc Terminal tại thư mục gốc của dự án:

```powershell
# Tạo và kích hoạt môi trường ảo
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Cài đặt các thư viện phụ thuộc
pip install -r requirements.txt
```

## 2. Chạy ứng dụng

Tất cả các chế độ đều được khởi chạy trực tiếp từ **thư mục gốc** của dự án:

### Chế độ 1: Ứng dụng Desktop (Tkinter + Webcam)
```powershell
python main.py
```
- Hiển thị luồng hình ảnh trực tiếp từ webcam.
- Nhấn phím `SPACE` để chụp khung hình, phát hiện vùng biển số và đọc ký tự.

### Chế độ 2: Ứng dụng Web Quản trị (Flask)
```powershell
python main.py --web
```
Sau khi màn hình báo `✅ Model AI OK!`, mở trình duyệt truy cập:
- Trang chủ giám sát trực tiếp: `http://127.0.0.1:5000/`
- Nhận diện qua ảnh tĩnh: `http://127.0.0.1:5000/upload_image`
- Nhận diện qua video: `http://127.0.0.1:5000/upload_video`
- Lịch sử nhận diện & xuất Excel: `http://127.0.0.1:5000/history`
- Thống kê trực quan: `http://127.0.0.1:5000/stats`

## 3. Thử nghiệm nhanh với dữ liệu mẫu

Dự án có sẵn 3 ảnh thực tế tại thư mục `data/samples/` để kiểm thử ngay trên trang `/upload_image`:
- `data/samples/sample_car_plate.jpg`: Ảnh ô tô biển vàng 2 dòng (`63E-000.06`).
- `data/samples/sample_multi_vehicles.jpg`: Ảnh giao thông nhiều phương tiện (ô tô và xe máy).
- `data/samples/sample_red_light.jpg`: Ảnh phương tiện dừng tại chốt đèn tín hiệu giao thông.

## 4. Chạy bộ kiểm thử tự động

```powershell
python -m unittest discover -s tests -v
```
