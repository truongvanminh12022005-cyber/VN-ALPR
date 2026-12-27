# VN-ALPR — Hệ Thống Nhận Diện Biển Số Xe Việt Nam

Dự án môn **Trí tuệ nhân tạo** — Lĩnh vực **Xử lý ảnh & Thị giác máy tính (Computer Vision / Deep Learning)**.

**VN-ALPR** là **hệ thống Web (chạy trên trình duyệt)** nhận diện biển số xe Việt Nam tự động (ALPR/ANPR) với lõi AI vận hành **offline**, tập trung giải quyết chính xác cả biển số 1 dòng và 2 dòng (ô tô, xe máy) từ ảnh tĩnh, video và luồng camera trực tiếp; trên nền lõi nhận diện đó tích hợp các phân hệ nghiệp vụ giao thông/quản lý phương tiện (xe ưu tiên/miễn phạt, cảnh báo vi phạm, duyệt ca tin cậy thấp, thống kê và xuất báo cáo).

> Tài liệu nghiên cứu chuyên sâu về quy chuẩn biển số, cơ sở khoa học, dữ liệu và bảo vệ dữ liệu cá nhân xem tại [docs/bao_cao_tim_hieu_de_tai_VN_ALPR.md](docs/bao_cao_tim_hieu_de_tai_VN_ALPR.md).

---

## 1. Tổng quan Bài toán & Đặc thù Biển số xe Việt Nam

Theo **Thông tư 79/2024/TT-BCA** (hiệu lực 01/01/2025), **QCVN 08:2024/BCA** và **Thông tư 51/2025/TT-BCA** (cập nhật mã địa phương từ 01/07/2025), hệ thống phải xử lý đồng thời các đặc thù sau:

- **3 kích thước & 2 bố cục chuẩn:**
  - *Ô tô biển dài (1 dòng):* `520 × 110 mm` (`H/W ≈ 0,21`).
  - *Ô tô, rơ-moóc biển ngắn (2 dòng):* `330 × 165 mm` (`H/W = 0,50`).
  - *Xe mô tô / xe máy (2 dòng):* `190 × 140 mm` (`H/W ≈ 0,74`).
- **4 nhóm màu nền – màu chữ:** Trắng–đen (cá nhân/doanh nghiệp), Vàng–đen (kinh doanh vận tải), Xanh–trắng (cơ quan Nhà nước, sê-ri `A–M`), Đỏ–trắng (quân đội) và nhóm ngoại giao/quốc tế (`NG`, `QT`, `CV`, `NN`).
- **Định dạng ký tự song hành:** Biển định danh 5 số (`000.01–999.99`) lưu hành song song với biển cũ 3–4 số, sê-ri mô tô chữ+số (`29-B1`) và ký hiệu chuyên biệt (`RM`, `QT`, `CD`, `HC`, `KT`, `MĐ`). Do đó bộ luật hậu xử lý phải đặt trong **cấu hình động**, không viết cứng.

---

## 2. Quy định Công nghệ & Môi trường Xây dựng Hệ thống (FE · BE · DATA · Docker)

Để toàn nhóm thống nhất môi trường phát triển, tránh xung đột thư viện và bám sát lộ trình từ bản nền hiện có lên bản **hoàn thiện 100%**, dự án quy định rõ công nghệ cho 4 mảng trọng tâm dưới đây.

### 2.1. Bảng tổng hợp quy chuẩn công nghệ theo 4 phân hệ

| Phân hệ | Hiện trạng đang chạy trong repo (MVP nền tảng) | Quy chuẩn đích khi hoàn thiện 100% (Khuyến nghị) | Lý do lựa chọn cho bài toán VN-ALPR |
|---|---|---|---|
| **Frontend (FE)** | • **Web:** Flask Jinja2 + HTML5 + Bootstrap 5.3 + Chart.js + Vanilla JS + `<canvas>` overlay (`frontend/templates/`, `frontend/static/`), hỗ trợ giao diện phản hồi trên trình duyệt máy tính và thiết bị di động. | • **Web SPA:** **React 18 + TypeScript + Vite + Tailwind CSS**, biểu đồ `Chart.js`/`Recharts`, `<canvas>` vẽ vùng ROI/vạch dừng & bounding box.<br>• **Giao tiếp Realtime:** **WebSocket / SSE** (thay cho HTTP polling mỗi giây).<br>• **Tài sản tĩnh:** Đóng gói **100% offline** (không phụ thuộc CDN ngoài), phục vụ qua **Nginx**. | Tách biệt hoàn toàn giao diện Web với tầng AI; chạy trực tiếp trên trình duyệt trong mạng nội bộ không Internet mà không cần cài đặt phần mềm khách; hỗ trợ mượt các tác vụ ALPR (vẽ ROI camera, xem luồng realtime, hàng đợi duyệt ca tin cậy thấp *Human-in-the-loop*). |
| **Backend & Core AI (BE)** | • **Runtime:** Python `3.10–3.12`.<br>• **Web Server:** Flask (`backend/web/app.py`, đồng bộ).<br>• **Core AI (offline):** `YOLOv5s` (`backend/models/lp_detector.pt` qua `backend/vendor/yolov5/`) + `OpenCV` (CLAHE, Sharpen, Hough `deskew`) + `YOLOv8` (`backend/models/ocr_characters.pt`, 31 lớp ký tự) + `plate_utils.py` / `plate_rules.py` / `tracker.py` (tách 1/2 dòng `H/W > 0,45`, luật biển số VN cấu hình động, theo dõi đa khung hình & bỏ phiếu có trọng số).<br>• **Mở rộng:** `YOLOv5s COCO` (`backend/models/yolov5s.pt`), `SQLAlchemy 2.0`, `pandas`, `openpyxl`. | • **Runtime:** Chuẩn hóa **Python 3.12** (khớp CI).<br>• **API Framework:** **FastAPI + Uvicorn (ASGI)** + **Pydantic v2** (tự sinh OpenAPI/Swagger, hỗ trợ `async` & `WebSocket` gốc).<br>• **Core AI (100% Offline):** Thống nhất họ **Ultralytics YOLO (`YOLOv8/YOLO11`)** cho phát hiện xe/biển + nắn phối cảnh 4 góc (`YOLO-Pose` / `WPOD-NET` + `cv2.warpPerspective`) + `YOLOv8-Char` (bổ sung character NMS) + bộ luật VN cấu hình động + **ByteTrack** & bỏ phiếu đa số theo `track_id`.<br>• **Tăng tốc suy luận:** Xuất **ONNX Runtime** (CPU/GPU phổ thông) hoặc **TensorRT** (NVIDIA GPU/Jetson).<br>• **Xử lý nền bất đồng bộ:** **Celery / RQ Worker + Redis** xử lý video dài (≤ 500 MB) & luồng camera `RTSP`.<br>• **Bảo mật:** **JWT + RBAC** (Admin / Operator / Viewer) & Audit Log. | Loại bỏ nghẽn HTTP khi xử lý video nặng; chuẩn hóa 1 nền tảng Ultralytics (giảm nợ kỹ thuật `backend/vendor/yolov5`); chạy mượt thời gian thực trên cả CPU lẫn GPU biên; đảm bảo hợp đồng API rõ ràng giữa FE và BE. |
| **Dữ liệu & Lưu trữ (DATA)** | • **CSDL & Cấu hình:** SQLite (`data/outputs/vn_alpr.db`, hỗ trợ PostgreSQL qua `DATABASE_URL`), `data/xe_mien_phat.csv`, `data/lich_su_vi_pham.csv`, `data/vn_plate_rules.json`.<br>• **Ảnh mẫu & Tạm:** `data/samples/`, `frontend/static/uploads/`.<br>• **Trọng số AI:** `backend/models/*.pt`. | • **CSDL nghiệp vụ:** **PostgreSQL 16** (đơn máy/Edge dùng **SQLite**) quản lý qua **SQLAlchemy 2.0 + Alembic** migrations — thay thế CSV cho ghi đồng thời đa camera.<br>• **Cache & Realtime State:** **Redis 7** (hàng đợi job video, trạng thái camera tức thời, chống ghi trùng biển số theo cửa sổ *cooldown*).<br>• **Media & Bằng chứng:** Persistent Volume (`storage/evidence/YYYY/MM/DD/`) hoặc **MinIO (S3)**; tự động **làm mờ khuôn mặt** và xóa theo chu kỳ *Data Retention* (tuân thủ Luật 91/2025/QH15).<br>• **Dữ liệu AI & Quy tắc:** Bộ train/val/test (`70/20/10`, chia theo **nhóm xe/phiên quay** chống data leakage) + bộ benchmark phân tầng (ngày/đêm/nghiêng/mờ) quản lý bằng **DVC / Git LFS**; tệp luật biển số `data/vn_plate_rules.json`.<br>• **Báo cáo:** Xuất/nhập Excel (`.xlsx`) & CSV tương thích ngược. | CSV không an toàn khi nhiều luồng camera ghi cùng lúc và truy vấn chậm; PostgreSQL + Redis giải quyết đồng thời tính toàn vẹn giao dịch (ACID), tìm kiếm nhanh và chống trùng lặp realtime; DVC/Git LFS tránh phình dung lượng Git. |
| **Docker & Môi trường (DevOps)** | • Chạy cục bộ qua `.venv` + `backend/requirements.txt`.<br>• **CI:** GitHub Actions (`.github/workflows/pr-quality-gate.yml`) + `Ruff` + `unittest` + `scripts/check_pr_rules.py`. | • **Containerization:** **Docker Engine + Docker Compose v2** với 5 dịch vụ tách biệt: `frontend` (Nginx), `backend` (API), `worker` (ALPR video/RTSP), `db` (PostgreSQL 16), `redis` (Redis 7).<br>• **2 Profile phần cứng:** `--profile cpu` (`python:3.12-slim` + `libgl1`, `libglib2.0-0`, `ffmpeg`, PyTorch CPU / ONNX Runtime) và `--profile gpu` (`nvidia/cuda:12.x-runtime` + **NVIDIA Container Toolkit**).<br>• **Chuẩn vận hành:** Multi-stage build, chạy `non-root user`, cấu hình qua `.env` (`.env.example`), `healthcheck` đầy đủ, mount volume cho `backend/models/` (read-only), `pgdata/`, `storage/`, `logs/`. | Đảm bảo "chạy giống nhau trên mọi máy" (Windows/Linux/Server); cài sẵn phụ thuộc hệ thống OpenCV/FFmpeg; dễ chuyển đổi giữa laptop CPU khi demo và máy chủ GPU khi triển khai thật. |

### 2.2. Quy định chi tiết về Môi trường phát triển & Kiểm soát chất lượng
- **Hệ điều hành hỗ trợ:** Windows 10/11 (khuyến nghị WSL2 cho Docker), Ubuntu 22.04/24.04 LTS (khuyến nghị khi triển khai server/camera USB).
- **Lưu ý kỹ thuật camera khi chạy Docker:**
  - *Linux host:* Truyền trực tiếp webcam USB vào container qua `devices: ["/dev/video0:/dev/video0"]`.
  - *Windows/macOS (Docker Desktop):* Không pass-through trực tiếp webcam USB; sử dụng **luồng camera IP (`RTSP`)** hoặc cầu nối RTSP cục bộ (ví dụ `MediaMTX`), hoặc chạy trực tiếp Web server cục bộ (`python backend/main.py`) và mở trình duyệt.
- **Quy tắc mã nguồn bắt buộc (được CI kiểm tra tự động trên mọi PR):**
  - Tách tầng nghiêm ngặt: `backend/core/` **không được import** Flask, Tkinter hay các thành phần giao diện Web (`backend/web/`, `frontend/`).
  - Định dạng & lint bằng **Ruff** (`pyproject.toml`, độ dài dòng ≤ 100), đặt tên file Python theo `snake_case`.
  - Toàn bộ trọng số mô hình (`.pt`/`.onnx`) đặt duy nhất tại `backend/models/`; không commit file `.log`, file upload tạm, đường dẫn máy cá nhân hoặc secret key.
  - Tiền tố tiêu đề PR theo **Conventional Commits** (`feat`, `fix`, `docs`, `refactor`, `test`, `chore`, `ci`, `perf`).

---

## 3. Kiến trúc & Luồng Hoạt động Hoàn chỉnh của Hệ thống (100%)

### 3.1. Sơ đồ Kiến trúc Triển khai Hoàn chỉnh (Docker Multi-Container)

```mermaid
flowchart TB
    subgraph Clients["Nguồn đầu vào & Người dùng"]
        CAM["Camera IP (RTSP) / Webcam"]
        USR["Trình duyệt (Admin / Operator)"]
    end

    subgraph Edge["Docker Compose Network"]
        NGX["frontend\nNginx + React/Vite Static\n(HTTP/WS Reverse Proxy)"]
        API["backend\nFastAPI + Uvicorn\n(REST API · WebSocket · Auth JWT)"]
        WRK["worker\nCore ALPR Engine (Offline)\nYOLO + OpenCV + ByteTrack + Rules"]
        RDS["redis\nRedis 7\n(Job Queue · Pub/Sub · Cooldown Cache)"]
        DB["db\nPostgreSQL 16\n(Sự kiện · Xe miễn phạt · ROI · Users)"]
        VOL["Persistent Volumes\nmodels/ (ro) · storage/evidence/ · logs/"]
    end

    USR <-->|"HTTPS / WebSocket"| NGX
    NGX <-->|"Proxy /api & /ws"| API
    CAM -->|"Luồng RTSP / Frame"| WRK
    API <-->|"Đẩy job / Nhận sự kiện"| RDS
    WRK <-->|"Lấy job / Phát kết quả"| RDS
    API <--> DB
    WRK --> DB
    WRK <--> VOL
    API <--> VOL
```

### 3.2. Sơ đồ Luồng Xử lý Lõi ALPR & Nghiệp vụ Khép kín (End-to-End 100%)

```mermaid
flowchart LR
    A["1. Thu nhận đầu vào\n(RTSP / Webcam / Ảnh / Video)"] --> B["2. Lọc khung hình\n(Kiểm tra định dạng,\nframe_skip, lọc mờ Laplacian)"]
    B --> C["3. Phát hiện xe & biển số\n(YOLO Detection +\nByteTrack gán track_id)"]
    C --> D["4. Tiền xử lý & Nắn thẳng\n(CLAHE, Sharpen,\nNắn phối cảnh 4 góc)"]
    D --> E["5. Phân loại biển & OCR\n(1/2 dòng · Màu nền\nYOLOv8-Char + Char NMS)"]
    E --> F["6. Hậu xử lý Luật VN\n(Cấu hình động TT 79/2024\n& 51/2025 · Sửa nhầm vị trí)"]
    F --> G{"Đầu vào dạng\nVideo / Stream?"}
    G -- "Có" --> H["7. Tổng hợp đa khung hình\n(Bỏ phiếu đa số có trọng số\ntheo track_id + Cooldown)"]
    G -- "Không" --> I{"Độ tin cậy\nđạt ngưỡng?"}
    H --> I
    I -- "Đạt (Cao)" --> J["8. Nghiệp vụ tự động\n(Đối chiếu Xe miễn phạt,\nKiểm tra ROI vi phạm,\nLàm mờ khuôn mặt)"]
    I -- "Thấp (Nghi ngờ)" --> K["Hàng đợi Người duyệt\n(Human-in-the-loop +\nLưu mẫu Active Learning)"]
    J --> L["9. Lưu CSDL & Đẩy Realtime\n(PostgreSQL + Evidence +\nWebSocket Dashboard / Báo cáo)"]
    K -->|"Sau khi duyệt"| L
```

### 3.3. Chi tiết 4 Luồng Nghiệp vụ Chính khi Hoàn thiện 100%

1. **Luồng Giám sát Camera Realtime (`/realtime`, `/ws/events`):**
   - `worker` đọc luồng RTSP/Webcam liên tục, bỏ qua khung hình mờ (phương sai Laplacian thấp) để tiết kiệm tài nguyên.
   - Chạy **YOLO + ByteTrack** định vị đồng thời **nhiều phương tiện và biển số** trong khung hình, gắn `track_id` ổn định.
   - Mỗi vùng biển số được nắn thẳng phối cảnh, tăng tương phản cục bộ (`CLAHE`), phân loại màu nền/bố cục, đọc ký tự qua `YOLOv8-Char` + `character-level NMS` và kiểm tra cú pháp theo `data/vn_plate_rules.json`.
   - Khi một `track_id` tích lũy đủ số khung hình rõ nét, bộ **Majority Voting có trọng số tin cậy** chốt biển số duy nhất; kiểm tra `Redis` cooldown (tránh ghi trùng cùng một xe trong vài giây).
   - **Nhánh tin cậy cao:** Đối chiếu danh sách xe miễn phạt/whitelist, kiểm tra điều kiện vi phạm theo vùng ROI/vạch dừng đã cấu hình cho từng camera, làm mờ khuôn mặt trên ảnh bằng chứng, lưu vào **PostgreSQL + Evidence Storage**, đồng thời đẩy sự kiện qua **Redis Pub/Sub → WebSocket** cập nhật Dashboard và phát cảnh báo/tín hiệu mở cổng.
   - **Nhánh tin cậy thấp:** Chuyển sang hàng đợi **Duyệt thủ công (Human-in-the-loop)** để nhân viên kiểm tra, hiệu chỉnh chuỗi biển và đánh dấu đưa vào tập huấn luyện bổ sung (*Active Learning*).
2. **Luồng Phân tích Ảnh tĩnh (`/upload_image` → `POST /api/v1/detect/image`):**
   - Kiểm tra định dạng (`PNG/JPG/JPEG`) và dung lượng an toàn; chạy trọn bộ lõi ALPR cho **toàn bộ biển số** có trong ảnh (không chỉ dừng ở 1 biển).
   - Trả về JSON gồm danh sách biển số, độ tin cậy, độ rõ, loại xe, màu biển, trạng thái miễn phạt/vi phạm, ảnh đã vẽ khung chú thích và ảnh cắt từng biển; cho phép lưu vào lịch sử CSDL.
3. **Luồng Phân tích Video dài (`/upload_video` → `POST /api/v1/detect/video`):**
   - Backend xác thực tệp (`MP4/AVI/MOV`, ≤ 500 MB), lưu tệp và tạo `job_id` đẩy vào **Redis Queue**, phản hồi ngay cho FE (không treo kết nối HTTP).
   - `worker` chạy phân tích bất đồng bộ theo `frame_skip`, liên kết biển số xuyên suốt video bằng `ByteTrack` + `Levenshtein`/`Majority Voting`, cập nhật phần trăm tiến độ qua **WebSocket** và xuất metadata overlay `<canvas>` kèm bảng tổng hợp phương tiện.
4. **Luồng Quản trị, Thống kê, Báo cáo & Tuân thủ Pháp lý (`/history`, `/stats`, `/admin`):**
   - Đăng nhập phân quyền **JWT + RBAC** (`Admin`: cấu hình camera/ROI, luật biển số, xe miễn phạt, quản lý người dùng; `Operator`: giám sát, duyệt ca tin cậy thấp, xuất báo cáo; `Viewer`: xem thống kê).
   - Lọc lịch sử theo khoảng thời gian, biển số, loại vi phạm, camera; xem biểu đồ tổng hợp; xuất báo cáo **Excel (`.xlsx`) / CSV**.
   - Tác vụ định kỳ tự động dọn ảnh bằng chứng và ẩn danh hóa bản ghi không vi phạm quá hạn lưu trữ theo **Luật Bảo vệ dữ liệu cá nhân 91/2025/QH15**.

---

## 4. Trọng tâm Lõi ALPR & Bộ Chỉ số Đánh giá Định lượng

### 4.1. Sáu khối chức năng trọng tâm của Lõi ALPR (`src/core/`)

| # | Khối chức năng | Hiện trạng trong dự án | Điểm cần hoàn thiện để đạt 100% |
|---|---|---|---|
| **1** | **Thu nhận & Chuẩn hóa đầu vào** | Hỗ trợ ảnh/video/webcam (`src/config.py`, `frame_skip = 5`, giới hạn `500 MB`). | Thêm lọc độ mờ Laplacian và hỗ trợ ổn định luồng `RTSP` tự động kết nối lại. |
| **2** | **Phát hiện vùng biển số** | `YOLOv5s` offline (`models/lp_detector.pt`, `src/core/recognizer.py`). | Đọc đồng thời nhiều biển/khung hình, thêm padding khi crop, chuẩn hóa sang `YOLOv8/11` + `YOLO-Pose` 4 góc. |
| **3** | **Tiền xử lý & Hiệu chỉnh hình học** | Có sẵn `enhance_plate_image()` (CLAHE + Sharpen) và `deskew()` (Hough) tại `src/core/preprocessing.py`. | Kích hoạt kiểm chứng `deskew()` trong luồng OCR và nâng cấp lên nắn phối cảnh 4 điểm (`cv2.warpPerspective`). |
| **4** | **Nhận dạng ký tự (OCR)** | `YOLOv8` 31 lớp ký tự (`models/ocr_characters.pt`) xuất tọa độ `(cx, cy)`. | Bổ sung `character-level NMS` chống đọc đúp ký tự chồng lấn; đối chiếu chuẩn với `CRNN+CTC` / `PaddleOCR`. |
| **5** | **Hậu xử lý & Tổng hợp video** | Lọc ký tự VN, tách 1/2 dòng (`H/W > 0,45`), sắp xếp `cx/cy`, gom nhóm `Levenshtein` (`src/core/plate_utils.py`). | Cấu hình động luật biển số (`vn_plate_rules.json`), sửa nhầm theo vị trí (`0/O/D`, `1/I`, `8/B`, `5/S`, `2/Z`), hỗ trợ `RM`/`QT`/`MĐ`, tích hợp `ByteTrack` + Majority Voting. |
| **6** | **Kiểm thử & Đánh giá định lượng** | 20 unit test (`tests/`), `scripts/check_pr_rules.py` và GitHub Actions CI. | Xây dựng tập benchmark nội bộ độc lập (200–300 ảnh phân tầng ngày/đêm/nghiêng/mờ) để đo đầy đủ các chỉ số bên dưới. |

### 4.2. Bộ chỉ số đánh giá định lượng (Đo phân tầng theo 6 điều kiện: ngày, đêm, mưa/lóa, nghiêng, xa, che khuất)
- **Phát hiện biển số (Detection):** `IoU`, `Precision`, `Recall`, **`mAP@0.5`** (mục tiêu `≥ 0,90`), `mAP@0.5:0.95`.
- **Nhận dạng ký tự & Toàn biển (OCR / End-to-End):**
  - **`CER`** `= (S + D + I) / N` (mục tiêu `≤ 5%`).
  - **`Plate-level Exact Match Accuracy`** — tỷ lệ đúng hoàn toàn 100% ký tự và thứ tự (mục tiêu `≥ 85%` ảnh đơn, `≥ 92%` video).
- **Hiệu năng vận hành:** `FPS` (`≥ 15 FPS` trên GPU phổ thông hoặc ổn định với `frame_skip` trên CPU), độ trễ `ms/ảnh`, tỷ lệ ca chuyển người duyệt thủ công.

---

## 5. Cấu trúc Thư mục Dự án

```text
VN-ALPR/
├── pyproject.toml                       # Cấu hình dự án & linter Ruff
├── .gitignore                           # Loại trừ .venv, cache, log, outputs, file tạm, .env
├── README.md                            # Tài liệu tổng quan, quy chuẩn công nghệ & luồng Web 100%
│
├── backend/                             # Toàn bộ mã nguồn Backend, Core AI, Models & Tests
│   ├── main.py                          # Điểm chạy chính khởi chạy Web Server Flask
│   ├── config.py                        # Cấu hình đường dẫn (pathlib) & ngưỡng nhận diện
│   ├── requirements.txt                 # Thư viện phụ thuộc Python
│   ├── core/                            # Tầng lõi ALPR & nghiệp vụ (độc lập giao diện Web)
│   │   ├── recognizer.py                # Nạp YOLOv5/YOLOv8 offline & suy luận
│   │   ├── preprocessing.py             # CLAHE, làm sắc nét, ước lượng & xoay góc nghiêng
│   │   ├── plate_utils.py               # Lọc ký tự VN, phân dòng 1/2, sắp xếp, Levenshtein
│   │   ├── plate_rules.py               # Hậu xử lý & sửa nhầm theo luật biển số VN cấu hình động
│   │   ├── tracker.py                   # Theo dõi đa khung hình 2 tầng & bỏ phiếu có trọng số
│   │   ├── database.py                  # Tầng CSDL SQLAlchemy 2.0 (SQLite / PostgreSQL)
│   │   └── violation.py                 # Xe miễn phạt, ngữ cảnh vi phạm & tương thích lịch sử CSV
│   ├── web/
│   │   ├── app.py                       # Flask server, route giao diện Web & REST API
│   │   └── services.py                  # Dịch vụ xử lý ảnh tĩnh, video & camera realtime
│   ├── models/                          # Trọng số mô hình AI (tập trung duy nhất tại đây)
│   │   ├── lp_detector.pt               # [Lõi] YOLOv5s phát hiện vùng biển số xe
│   │   ├── ocr_characters.pt            # [Lõi] YOLOv8 nhận dạng 31 lớp ký tự biển số
│   │   └── yolov5s.pt                   # [Mở rộng] YOLOv5s phát hiện vật thể ngữ cảnh
│   ├── tests/                           # Bộ kiểm thử tự động (42 test case unittest)
│   └── vendor/
│       └── yolov5/                      # Mã nguồn YOLOv5 nội bộ phục vụ chạy offline
│
├── frontend/                            # Giao diện Web trình duyệt (HTML5 / Jinja2 / Static)
│   ├── templates/                       # Các trang giao diện Web quản trị (Bootstrap + Chart.js)
│   └── static/uploads/                  # Thư mục tạm cho file tải lên trên Web
│
├── data/                                # Dữ liệu mẫu, quy tắc & dữ liệu vận hành
│   ├── samples/                         # Ảnh biển số VN mẫu kèm nhãn ví dụ (ground_truth.csv, labels/)
│   ├── benchmark/                       # Bộ benchmark tải từ Drive (không commit lên Git)
│   ├── outputs/                         # Dữ liệu phát sinh cục bộ (vn_alpr.db, logs/app.log - bị gitignore)
│   ├── vn_plate_rules.json              # Bộ luật biển số VN cấu hình động (TT 79/2024 & 51/2025)
│   ├── xe_mien_phat.csv                 # Danh sách biển số xe ưu tiên/miễn phạt (bien_so,ghi_chu)
│   └── lich_su_vi_pham.csv              # Mẫu nhật ký nhận diện & vi phạm (tương thích CSV)
│
├── docs/                                # Tài liệu kỹ thuật & hướng dẫn
│   ├── bao_cao_tim_hieu_de_tai_VN_ALPR.md  # Báo cáo tổng kết nghiên cứu đề tài hoàn thiện
│   ├── baseline_benchmark_v2.md         # Kết quả Baseline trên benchmark v2 & nhận xét lỗi
│   ├── data_guidelines.md               # Gán nhãn, chia tập chống rò rỉ & chạy đánh giá Baseline
│   ├── quick_start.md                   # Hướng dẫn chạy nhanh Web trong 2 phút
│   └── web_guide.md                     # Tài liệu cấu hình & REST API phân hệ Web
└── scripts/
    ├── check_pr_rules.py                # Kiểm tra tự động chuẩn PR (structure/backend/frontend/data)
    ├── prepare_benchmark.py             # Lọc ảnh trùng, làm mờ khuôn mặt, xóa EXIF cho benchmark
    └── evaluate_alpr.py                 # Đo Precision, Recall, mAP@0.5, CER, Exact Match, FPS
```

*(Khi nâng cấp lên bản **hoàn thiện 100%**, bổ sung thêm ở thư mục gốc: `docker-compose.yml`, `docker/backend.Dockerfile`, `docker/frontend.Dockerfile`, `.env.example`, và `alembic/` cho migration PostgreSQL.)*

---

## 6. Hướng dẫn Cài đặt, Vận hành & Kiểm thử

### 6.1. Chạy Web cục bộ với mã nguồn hiện tại (Python 3.10 – 3.12)

```powershell
# 1. Tạo và kích hoạt môi trường ảo
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r backend/requirements.txt

# 2. Khởi chạy Web Quản trị (Flask) và mở trình duyệt tại http://127.0.0.1:5000
python backend/main.py
```

*(Hệ thống nạp trọng số trực tiếp từ `backend/models/` và `backend/vendor/yolov5/`, vận hành hoàn toàn offline cho phần suy luận AI và truy cập trực tiếp qua trình duyệt web.)*

### 6.2. Quy chuẩn lệnh vận hành Docker (khi hoàn thiện đóng gói)

```powershell
# Khởi tạo biến môi trường từ mẫu (không commit .env lên Git)
Copy-Item .env.example .env

# Chạy toàn bộ hệ thống Web (FE + BE + Worker + PostgreSQL + Redis) trên CPU
docker compose --profile cpu up -d --build

# Chạy trên máy chủ có NVIDIA GPU (yêu cầu NVIDIA Container Toolkit)
docker compose --profile gpu up -d --build

# Xem trạng thái & kiểm tra healthcheck các container
docker compose ps
```

### 6.3. Kiểm thử & Kiểm tra chất lượng trước khi tạo Pull Request

```powershell
python -m unittest discover -s backend/tests -t . -v
python scripts/check_pr_rules.py --mode all
ruff check backend scripts
```

Xem thêm hướng dẫn sử dụng chi tiết tại [docs/quick_start.md](docs/quick_start.md) và [docs/web_guide.md](docs/web_guide.md).
