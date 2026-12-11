# VN-ALPR — Hệ Thống Nhận Diện Biển Số Xe Việt Nam

Dự án môn **Trí tuệ nhân tạo** — Lĩnh vực **Xử lý ảnh & Thị giác máy tính**.

**VN-ALPR** tập trung xây dựng **hệ thống nhận diện biển số xe Việt Nam tự động (ALPR)** hoạt động hoàn toàn **offline**, kết hợp học sâu (**YOLOv5** phát hiện vùng biển số, **YOLOv8** nhận dạng ký tự OCR) với xử lý ảnh (**OpenCV**) để đọc chính xác biển số 1 dòng và 2 dòng từ ảnh tĩnh, video và camera trực tiếp. Trên nền lõi nhận diện đó, hệ thống mở rộng thêm các phân hệ quản lý và nghiệp vụ giao thông (xe miễn phạt, cảnh báo vi phạm, thống kê và xuất báo cáo).

---

## 1. Tổng quan Bài toán & Đặc thù Biển số xe Việt Nam

**Nhận diện biển số xe tự động (ALPR)** là chuỗi xử lý thị giác máy tính nhiều giai đoạn nhằm chuyển đổi hình ảnh/video phương tiện ngoài thực tế thành chuỗi ký tự biển số chuẩn hóa theo thời gian thực.

Theo quy chuẩn hiện hành (**Thông tư 79/2024/TT-BCA**, hiệu lực từ 01/01/2025), bài toán tại Việt Nam có các đặc thù trực tiếp chi phối thiết kế thuật toán:

- **Hai bố cục hiển thị và 3 kích thước chuẩn:**
  - *Ô tô biển dài (1 dòng):* `520 × 110 mm` (tỷ lệ `H/W ≈ 0.21`).
  - *Ô tô, rơ-moóc biển ngắn (2 dòng):* `330 × 165 mm` (tỷ lệ `H/W = 0.50`).
  - *Xe mô tô / xe máy (2 dòng):* `190 × 140 mm` (tỷ lệ `H/W ≈ 0.74`).
- **Cấu trúc ký tự định danh:** `2 chữ số mã địa phương` + `sê-ri chữ cái / chữ-số` (biển dân sự dùng 20 chữ cái `A, B, C, D, E, F, G, H, K, L, M, N, P, S, T, U, V, X, Y, Z`, loại trừ `I, O, Q`) + `nhóm 5 chữ số thứ tự (000.01 – 999.99)`.
- **Đa dạng màu nền & màu chữ:** Nền trắng chữ đen (cá nhân/doanh nghiệp), nền vàng chữ đen (kinh doanh vận tải), nền xanh chữ trắng (cơ quan nhà nước), nền đỏ chữ trắng (quân sự) và biển ngoại giao/quốc tế (`NG`, `QT`, `CV`, `NN`).
- **Thách thức tại hiện trường:** Mật độ xe máy cao với biển kích thước nhỏ; góc camera đặt cao gây nghiêng/méo phối cảnh; chói đèn pha hoặc phản quang ban đêm; nhòe do chuyển động (`motion blur`); che khuất/bùn đất; dễ nhầm các cặp ký tự đồng dạng (`0 ↔ D`, `8 ↔ B`, `5 ↔ S`, `2 ↔ Z`, `1 ↔ 7`).

---

## 2. Trọng tâm Xây dựng: Hệ thống Nhận diện Biển số xe Cốt lõi (Core ALPR)

Mọi tính năng nghiệp vụ phía sau đều phụ thuộc trực tiếp vào độ chính xác và độ ổn định của chuỗi nhận diện lõi. Do đó, dự án ưu tiên xây dựng chặt chẽ **pipeline ALPR 5 bước** và **6 nhóm chức năng trọng tâm** dưới đây.

### 2.1. Kiến trúc Pipeline ALPR cốt lõi

```text
Đầu vào (Ảnh tĩnh / Video / Webcam)
   │
   ▼
[1] Thu nhận & Chuẩn hóa khung hình (src/desktop/app.py, src/web/services.py)
   │  └─ Kiểm soát định dạng, kích thước, tỷ lệ lấy mẫu frame video (frame_skip = 5)
   ▼
[2] Phát hiện vùng biển số — Plate Detection (YOLOv5s · models/lp_detector.pt)
   │  └─ Trích xuất bounding box (xmin, ymin, xmax, ymax) vượt ngưỡng tin cậy
   ▼
[3] Tiền xử lý vùng biển số & Hiệu chỉnh hình học (src/core/preprocessing.py)
   │  └─ Tăng tương phản cục bộ CLAHE, làm sắc nét (Sharpen), xoay thẳng góc nghiêng (Deskew)
   ▼
[4] Nhận dạng từng ký tự — Character OCR (YOLOv8 · models/ocr_characters.pt)
   │  └─ Định vị tọa độ tâm (cx, cy) và phân loại trực tiếp 31 lớp ký tự
   ▼
[5] Hậu xử lý & Chuẩn hóa biển số VN (src/core/plate_utils.py)
   │  ├─ Lọc bảng ký tự VN hợp lệ (loại I, O, Q)
   │  ├─ Tách biển 1 dòng / 2 dòng (H/W > 0.45) và sắp xếp trái → phải theo (cx, cy)
   │  └─ Gom nhóm & khử trùng lặp qua nhiều frame video bằng khoảng cách Levenshtein
   ▼
Kết quả nhận diện chuẩn hóa (Chuỗi biển số · Độ tin cậy · Ảnh crop · Khung chú thích)
```

### 2.2. Các khối chức năng trọng tâm cần xây dựng chặt chẽ

| # | Khối chức năng trọng tâm | Yêu cầu kỹ thuật cốt lõi | Hiện trạng triển khai trong dự án | Điểm cần tiếp tục siết chặt trong lõi ALPR |
|---|---|---|---|---|
| **1** | **Thu nhận & Chuẩn hóa đầu vào** | Hỗ trợ đồng nhất ảnh tĩnh, video và webcam thời gian thực; kiểm tra định dạng/dung lượng an toàn; tách khung hình ổn định không nghẽn bộ nhớ. | Đã xây dựng ở `src/desktop/app.py`, `src/web/services.py`, `src/config.py` (hỗ trợ `png/jpg/jpeg/mp4/avi/mov`, giới hạn video 500 MB, `frame_skip = 5`). | Bổ sung lọc khung hình quá mờ (ví dụ phương sai Laplacian) trước khi đưa vào suy luận để giảm đọc sai và tiết kiệm CPU. |
| **2** | **Phát hiện vùng biển số (Detection)** | Tìm đúng vị trí biển số trong bối cảnh phức tạp (nhiều xe, ánh sáng yếu, biển nhỏ), loại trùng bằng NMS, giữ khung cắt nằm gọn trong biên ảnh và chạy hoàn toàn offline. | Đã cài đặt lớp `PlateRecognizer.detect_plates()` trong `src/core/recognizer.py` dùng **YOLOv5s** ([lp_detector.pt](models/lp_detector.pt)) nạp nội bộ từ `vendor/yolov5/`; ngưỡng tin cậy `0.50` (Desktop) / `0.60` (Web). | Mở rộng đọc đồng thời **nhiều biển số** trên cùng khung hình (hiện luồng Web/Desktop mới ưu tiên biển tin cậy cao nhất `plates[0]`) và thêm vùng lề đệm (padding) hợp lý khi crop ROI. |
| **3** | **Tiền xử lý ROI & Hiệu chỉnh hình học** | Khắc phục thiếu sáng/ngược sáng bằng tăng tương phản cục bộ; làm rõ nét biên ký tự; xoay thẳng biển nghiêng trước khi OCR. | Đã có `enhance_plate_image()` (CLAHE + Sharpen), `enhance_contrast_lab()`, `compute_skew()` và `deskew()` (Canny + HoughLinesP) tại `src/core/preprocessing.py`. | Kích hoạt và kiểm chứng bước `deskew()` tự động trong `read_plate_text()` với ảnh nghiêng; nâng cấp lên **nắn phối cảnh 4 điểm (perspective transform)** cho góc camera cao. |
| **4** | **Tách & Nhận dạng ký tự (OCR)** | Đọc chính xác từng ký tự kể cả khi có bóng đổ hoặc nét mảnh, đồng thời xuất tọa độ tâm `(cx, cy)` và độ tin cậy từng ký tự. | Đã cài đặt `PlateRecognizer.read_plate_text()` dùng **YOLOv8** ([ocr_characters.pt](models/ocr_characters.pt), 31 lớp ký tự `0–9` và 21 chữ cái trừ `I, J, O, Q, W`) với ngưỡng `0.60` (Desktop) / `0.50` (Web). | Tinh chỉnh ngưỡng tin cậy và lọc chồng lấp ký tự trùng vị trí (character-level NMS) khi một ký tự bị nhận diện thành 2 nhãn gần nhau. |
| **5** | **Hậu xử lý & Chuẩn hóa biển số VN** | Lọc ký tự hợp lệ theo quy chuẩn VN; ghép đúng thứ tự biển 1 dòng / 2 dòng; hợp nhất kết quả đọc nhiễu giữa các frame liên tiếp trên video. | Đã cài đặt tại `src/core/plate_utils.py`: lọc `VALID_PLATE_CHARS`, tách 1/2 dòng theo `H/W > 0.45`, sắp xếp theo `cx/cy`, chuẩn hóa chuỗi và gom nhóm **Levenshtein** (`find_canonical_plate`). | Bổ sung **ràng buộc regex theo mẫu biển VN** (mã tỉnh `11–99`, sê-ri, đuôi 4–5 số), tự động sửa cặp ký tự dễ nhầm theo vị trí (`B→8`, `D→0`, `S→5`, `Z→2`), và **bỏ phiếu đa số (majority voting)** có trọng số tin cậy trên video. |
| **6** | **Kiểm thử & Đánh giá định lượng ALPR** | Đảm bảo tách tầng sạch (`src/core/` độc lập giao diện), có kiểm thử tự động cho pipeline và bộ chỉ số đánh giá khoa học cho cả 2 pha Detection & OCR. | Đã có 20 kiểm thử tự động trong `tests/`, kịch bản kiểm tra quy tắc `scripts/check_pr_rules.py`, ảnh mẫu trong `data/samples/` và CI `.github/workflows/pr-quality-gate.yml`. | Xây dựng tập test độc lập gán nhãn (100–300 ảnh theo điều kiện ngày/đêm/nghiêng/mờ) để đo và báo cáo đầy đủ các chỉ số định lượng bên dưới. |

### 2.3. Bộ chỉ số đánh giá định lượng cho hệ thống nhận diện cốt lõi

1. **Pha Phát hiện vùng biển số (Detection):** `IoU`, `Precision`, `Recall`, **`mAP@0.5`** và **`mAP@0.5:0.95`**.
2. **Pha Nhận dạng ký tự & Toàn chuỗi (OCR / End-to-End):**
   - **`CER` (Character Error Rate):** `CER = (S + D + I) / N` (*S*: thay thế, *D*: thiếu, *I*: thừa, *N*: tổng số ký tự biển thật).
   - **`Plate-level Exact Match Accuracy`:** Tỷ lệ ảnh/biển số đọc đúng hoàn toàn 100% ký tự và đúng thứ tự.
3. **Hiệu năng vận hành:** Độ trễ xử lý trung bình (`ms/ảnh`) và tốc độ khung hình (`FPS`) trên CPU/GPU.

---

## 3. Các Chức năng Mở rộng & Định hướng Phát triển Hệ thống

Sau khi lõi nhận diện biển số vận hành ổn định, hệ thống được mở rộng thêm các nghiệp vụ ứng dụng thực tế theo hai tầng: **chức năng đã tích hợp nền tảng** và **định hướng phát triển giai đoạn tiếp theo**.

### 3.1. Chức năng mở rộng đã tích hợp nền tảng trong dự án

Các chức năng này nằm tách biệt khỏi chuỗi OCR cốt lõi (chủ yếu tại `src/core/violation.py` và phân hệ Web Quản trị `src/web/`):

- **Đối chiếu danh sách xe ưu tiên / miễn phạt:** Tra cứu biển số sau khi nhận diện với [data/xe_mien_phat.csv](data/xe_mien_phat.csv) (hỗ trợ khớp chính xác và khớp xấp xỉ theo ngưỡng tương đồng qua `find_exempt_note`).
- **Phân tích ngữ cảnh vi phạm giao thông (mức thử nghiệm):** Dùng mô hình phát hiện vật thể tổng quát [models/yolov5s.pt](models/yolov5s.pt) (`detect_violations`) để kiểm tra dấu hiệu vượt đèn đỏ, đè vạch dừng, lấn làn, đỗ sai quy định quanh vị trí phương tiện.
- **Ước lượng loại phương tiện cơ bản:** Phân loại sơ bộ xe máy / ô tô / xe bus dựa trên kích thước và tỷ lệ khung biển số (`classify_vehicle_by_plate_box`).
- **Lưu trữ nhật ký, thống kê & báo cáo Web Admin:** Ghi nhận lịch sử nhận diện/vi phạm vào [data/lich_su_vi_pham.csv](data/lich_su_vi_pham.csv), xem biểu đồ thống kê tại `/stats`, lọc lịch sử tại `/history` và xuất báo cáo Excel (`.xlsx`).

### 3.2. Hướng mở rộng & phát triển giai đoạn tiếp theo

1. **Theo dõi đa phương tiện liên khung (Multi-Object Tracking):**
   - Tích hợp **ByteTrack** hoặc **SORT** để gán mã theo dõi (`track_id`) cho từng xe trong video/camera đông đúc, kết hợp bỏ phiếu kết quả OCR theo từng `track_id` giúp đếm lưu lượng và tránh ghi trùng bản ghi.
2. **Nhận diện thuộc tính phương tiện & phân loại màu biển số:**
   - Bổ sung phân loại màu nền biển (trắng / vàng / xanh / đỏ) phục vụ phân nhóm xe cá nhân, vận tải, công vụ.
   - Nhận diện loại phương tiện trực tiếp bằng detector phương tiện thay cho heuristic theo kích thước khung biển.
3. **Nâng cấp nghiệp vụ ứng dụng chuyên sâu:**
   - **Giám sát giao thông / Phạt nguội:** Cho phép vẽ vùng quan tâm (ROI) và vạch dừng/làn đường tùy chỉnh theo từng góc camera thực tế, lưu kèm bằng chứng ảnh trước–sau vi phạm.
   - **Quản lý bãi đỗ xe thông minh:** Đối chiếu xe vào/ra, tính thời gian gửi, quản lý danh sách cư dân/vé tháng.
   - **Lưu trữ CSDL chuyên nghiệp:** Chuyển từ file CSV sang **SQLite / PostgreSQL** khi triển khai dài ngày hoặc đa camera để hỗ trợ tìm kiếm nhanh và đồng thời nhiều người dùng.
4. **Tối ưu hiệu năng & tích hợp triển khai thực tế:**
   - Xuất mô hình sang **ONNX Runtime / TensorRT** để tăng FPS trên GPU hoặc thiết bị biên (Edge).
   - Hỗ trợ trực tiếp luồng camera IP qua giao thức **RTSP**, bổ sung xác thực người dùng cho Web Admin và mở rộng REST API / Webhook kết nối hệ thống bên thứ ba.

---

## 4. Cấu trúc Thư mục Dự án

```text
VN-ALPR/
├── main.py                          # Điểm chạy chính (chế độ Desktop & Web)
├── requirements.txt                 # Thư viện phụ thuộc Python
├── pyproject.toml                   # Cấu hình công cụ lint/format (Ruff)
├── .gitignore                       # Loại trừ môi trường ảo, cache, log, file tạm
├── README.md                        # Tài liệu tổng quan, trọng tâm ALPR & hướng mở rộng
│
├── src/                             # Mã nguồn chính của hệ thống
│   ├── config.py                    # Cấu hình đường dẫn chuẩn (pathlib) & ngưỡng AI
│   ├── core/                        # Tầng xử lý cốt lõi (độc lập giao diện)
│   │   ├── recognizer.py            # [Lõi ALPR] Nạp YOLOv5/YOLOv8 offline & suy luận
│   │   ├── preprocessing.py         # [Lõi ALPR] CLAHE, làm sắc nét, xoay ảnh deskew
│   │   ├── plate_utils.py           # [Lõi ALPR] Lọc ký tự VN, ghép 1/2 dòng, Levenshtein
│   │   └── violation.py             # [Mở rộng] Xe miễn phạt, ngữ cảnh vi phạm & lịch sử CSV
│   ├── desktop/
│   │   └── app.py                   # Giao diện Desktop Tkinter nhận diện qua webcam
│   └── web/
│       ├── app.py                   # Flask server, định tuyến giao diện & REST API
│       ├── services.py              # Dịch vụ nhận diện ảnh tĩnh, video & camera trực tiếp
│       ├── templates/               # Giao diện HTML5 + Bootstrap
│       └── static/uploads/          # Thư mục tạm cho file tải lên khi chạy Web
│
├── models/                          # Trọng số mô hình học sâu (.pt)
│   ├── lp_detector.pt               # [Lõi ALPR] YOLOv5s phát hiện vùng biển số xe
│   ├── ocr_characters.pt            # [Lõi ALPR] YOLOv8 nhận dạng 31 lớp ký tự biển số
│   └── yolov5s.pt                   # [Mở rộng] YOLOv5s phát hiện đèn giao thông & vật thể
│
├── data/                            # Dữ liệu mẫu và dữ liệu vận hành mở rộng
│   ├── samples/                     # [Lõi ALPR] Ảnh biển số VN mẫu cho demo & kiểm thử
│   ├── xe_mien_phat.csv             # [Mở rộng] Danh sách biển số xe ưu tiên/miễn phạt
│   └── lich_su_vi_pham.csv          # [Mở rộng] Nhật ký nhận diện và vi phạm
│
├── docs/                            # Tài liệu hướng dẫn chi tiết
│   ├── quick_start.md               # Hướng dẫn chạy nhanh trong 2 phút
│   └── web_guide.md                 # Tài liệu cấu hình & API phân hệ Web
├── scripts/
│   └── check_pr_rules.py            # Kiểm tra tự động quy tắc mã nguồn, dữ liệu & cấu trúc
├── tests/                           # Bộ kiểm thử tự động (20 test case unittest)
└── vendor/
    └── yolov5/                      # Thư viện YOLOv5 nội bộ giúp nạp mô hình offline
```

---

## 5. Hướng dẫn Cài đặt, Chạy hệ thống & Kiểm thử

### Bước 1: Chuẩn bị môi trường (Python 3.10 – 3.12)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

*(Hệ thống nạp trọng số trực tiếp từ `models/` và `vendor/yolov5/`, hoạt động hoàn toàn **offline** khi chạy demo/thuyết trình.)*

### Bước 2: Khởi chạy ứng dụng

1. **Chế độ Desktop (Tkinter + Webcam — nhận diện biển số nhanh):**
   ```powershell
   python main.py
   ```
   Nhấn phím `SPACE` để chụp khung hình hiện tại từ camera và đọc biển số.

2. **Chế độ Web Quản trị (Flask — nhận diện ảnh, video, camera & các chức năng mở rộng):**
   ```powershell
   python main.py --web
   ```
   Mở trình duyệt tại `http://127.0.0.1:5000` (có thể đổi cổng bằng `--port 8080`).

### Bước 3: Chạy kiểm thử & kiểm tra chất lượng

```powershell
python -m unittest discover -s tests -v
python scripts/check_pr_rules.py --mode all
```

*(GitHub Actions workflow `.github/workflows/pr-quality-gate.yml` tự động chạy toàn bộ kiểm tra Backend, Frontend, Data/Models trên mỗi push hoặc Pull Request vào `develop` hoặc `main`.)*

### Định dạng dữ liệu CSV (phân hệ mở rộng)
- **`data/xe_mien_phat.csv`**: `bien_so,ghi_chu`
- **`data/lich_su_vi_pham.csv`**: `ThoiGian,BienSo,HanhDong,DoiTuong,GhiChu`

Xem thêm hướng dẫn sử dụng chi tiết tại [docs/quick_start.md](docs/quick_start.md) và [docs/web_guide.md](docs/web_guide.md).
