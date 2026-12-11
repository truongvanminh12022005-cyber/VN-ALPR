# VN-ALPR — Hệ Thống Nhận Diện Biển Số Xe Việt Nam

Dự án môn **Trí tuệ nhân tạo** — Lĩnh vực **Xử lý ảnh & Thị giác máy tính**.

Hệ thống kết hợp học sâu (**YOLOv5** phát hiện vùng biển số & ngữ cảnh giao thông, **YOLOv8** nhận dạng ký tự OCR) với xử lý ảnh (**OpenCV**) để tự động đọc biển số xe Việt Nam (biển 1 dòng và 2 dòng) từ webcam, ảnh tĩnh hoặc video, đồng thời hỗ trợ cảnh báo vi phạm và quản lý lịch sử.

---

## 1. Tổng quan & Ý nghĩa Chủ đề "Nhận diện Biển số xe Việt Nam"

### 1.1. Bản chất bài toán và ý nghĩa thực tiễn

**Nhận diện biển số xe tự động (ALPR — Automatic License Plate Recognition)** là bài toán kinh điển của Thị giác máy tính nhằm chuyển đổi hình ảnh/video phương tiện ngoài thực tế thành chuỗi ký tự biển số chuẩn hóa theo thời gian thực. Về mặt kỹ thuật, đây là một **chuỗi xử lý đa giai đoạn (multi-stage pipeline)** kết hợp giữa:
- **Phát hiện vật thể (Object Detection):** Tìm chính xác vị trí vùng biển số trong khung cảnh giao thông phức tạp.
- **Xử lý ảnh số (Digital Image Processing):** Nâng cao chất lượng vùng ảnh quan tâm (ROI), giảm nhiễu và hiệu chỉnh góc nghiêng.
- **Nhận dạng ký tự quang học (OCR) & Hậu xử lý theo tri thức miền:** Đọc từng ký tự, sắp xếp đúng thứ tự dòng và chuẩn hóa theo quy tắc biển số quốc gia.

**Ý nghĩa ứng dụng tại Việt Nam:**
- **Giao thông thông minh (ITS) & "Phạt nguội":** Tự động trích xuất biển số phương tiện vượt đèn đỏ, đi sai làn, dừng đỗ trái phép làm căn cứ xử lý vi phạm.
- **Quản lý bãi đỗ xe thông minh:** Kiểm soát xe ra/vào tự động thay thế vé giấy, đối chiếu danh sách xe ưu tiên/cư dân.
- **Thu phí không dừng (ETC) & An ninh trật tự:** Hỗ trợ định danh phương tiện tại trạm thu phí, chốt kiểm soát và truy vết xe liên quan đến sự cố giao thông.

### 1.2. Đặc thù & Thách thức của Biển số xe Việt Nam

Theo quy chuẩn hiện hành (**Thông tư 79/2024/TT-BCA**, hiệu lực từ 01/01/2025), biển số xe Việt Nam có các đặc trưng trực tiếp ảnh hưởng đến thiết kế thuật toán thị giác máy tính:

- **Hai bố cục hiển thị và 3 kích thước chuẩn:**
  - *Ô tô biển dài (1 dòng):* `520 × 110 mm` (tỷ lệ `H/W ≈ 0.21`).
  - *Ô tô, rơ-moóc biển ngắn (2 dòng):* `330 × 165 mm` (tỷ lệ `H/W = 0.50`).
  - *Xe mô tô / xe máy (2 dòng):* `190 × 140 mm` (tỷ lệ `H/W ≈ 0.74`).
- **Cấu trúc ký tự định danh:** `2 chữ số mã địa phương` + `sê-ri chữ cái/chữ-số` (biển dân sự dùng 20 chữ cái `A, B, C, D, E, F, G, H, K, L, M, N, P, S, T, U, V, X, Y, Z`, loại trừ các chữ cái dễ gây nhầm lẫn như `I, O, Q`) + `nhóm 5 chữ số thứ tự (000.01 – 999.99)`.
- **Phân loại theo màu nền & màu chữ:** Nền trắng chữ đen (xe cá nhân/doanh nghiệp), nền vàng chữ đen (kinh doanh vận tải), nền xanh chữ trắng (cơ quan nhà nước), nền đỏ chữ trắng (quân sự) và các nhóm ngoại giao/quốc tế (`NG`, `QT`, `CV`, `NN`).
- **Thách thức tại hiện trường giao thông Việt Nam:** Mật độ xe máy rất cao với diện tích biển nhỏ; góc camera đặt cao làm biển bị nghiêng/méo phối cảnh; lóa đèn pha hoặc phản quang ban đêm; nhòe do chuyển động (`motion blur`); bùn đất/vật cản che khuất; nhầm lẫn các cặp ký tự giống nhau về hình thái (`0 ↔ D`, `8 ↔ B`, `5 ↔ S`, `2 ↔ Z`, `1 ↔ 7`).

---

## 2. Phương pháp luận: Cần làm gì & Làm như thế nào?

Để giải quyết bài toán một cách chặt chẽ, hệ thống được chia thành **6 giai đoạn chuẩn** từ dữ liệu đầu vào đến đánh giá và triển khai:

| Giai đoạn | Mục tiêu & Cách làm chuẩn | Hiện trạng triển khai trong dự án |
|---|---|---|
| **1. Dữ liệu & Gán nhãn** | Thu thập ảnh/video đa dạng (xe máy, ô tô 1–2 dòng, biển trắng/vàng/xanh, ngày/đêm, góc nghiêng); gán nhãn 2 tập: vùng biển số (`license_plate`) và từng ký tự; chia `Train / Val / Test` và tăng cường dữ liệu (xoay, sáng/tương phản, mờ). | Sử dụng trọng số đã huấn luyện sẵn ([lp_detector.pt](models/lp_detector.pt), [ocr_characters.pt](models/ocr_characters.pt)) cùng bộ ảnh mẫu thực tế tại `data/samples/`. |
| **2. Phát hiện vùng biển số** | Dùng mạng phát hiện đối tượng 1 giai đoạn (YOLO) để tìm tọa độ `(xmin, ymin, xmax, ymax)` chứa biển số, áp dụng ngưỡng tin cậy (`conf`) và loại bỏ khung chồng lấp (`NMS`). | **YOLOv5s** (157 lớp, ~7,01M tham số, 1 lớp `license_plate`) nạp hoàn toàn offline từ `vendor/yolov5/` trong `src/core/recognizer.py`. |
| **3. Tiền xử lý & Hiệu chỉnh hình học** | Cắt vùng ảnh biển số (ROI), tăng tương phản cục bộ bằng **CLAHE** (Grayscale/LAB), khử nhiễu/làm sắc nét có kiểm soát và xoay thẳng biển bị nghiêng (**Deskew** bằng Canny + HoughLinesP hoặc biến đổi phối cảnh 4 điểm). | Cài đặt tại `src/core/preprocessing.py` (`enhance_plate_image`, `enhance_contrast_lab`, `compute_skew`, `deskew`). |
| **4. Tách & Nhận dạng ký tự (OCR)** | Thay vì tách ký tự cổ điển bằng phân ngưỡng + tìm contour (dễ lỗi khi dính nét hoặc bóng đổ), sử dụng mô hình phát hiện ký tự trực tiếp để đồng thời định vị tọa độ tâm `(cx, cy)` và phân loại từng ký tự. | **YOLOv8** phát hiện **31 lớp ký tự** (`0–9` và 21 chữ cái in hoa `A–Z` trừ `I, J, O, Q, W`) tại `models/ocr_characters.pt`. |
| **5. Hậu xử lý & Chuẩn hóa biển số VN** | Lọc ký tự ngoài bảng chữ cái hợp lệ; phân biệt biển 1 dòng / 2 dòng theo tỷ lệ `H/W` và tọa độ `cy`; sắp xếp trái → phải theo `cx`; khử nhiễu trên video bằng gom nhóm chuỗi gần giống; ràng buộc định dạng biển VN theo vị trí chữ/số. | Đã cài đặt lọc ký tự VN, tách 1/2 dòng (`H/W > 0.45`) và gom nhóm **Levenshtein** tại `src/core/plate_utils.py`. *(Chưa bật luật sửa nhầm ký tự theo regex vị trí — xem mục 6.)* |
| **6. Đánh giá & Triển khai** | Đánh giá định lượng độc lập cho cả 2 bước Detection & OCR trước khi đóng gói ứng dụng vận hành thực tế (Desktop/Web/API). | Có 14 kiểm thử tự động (`tests/`), ứng dụng Desktop Tkinter (`src/desktop/`) và Web Flask (`src/web/`). *(Cần bổ sung tập test gán nhãn để đo mAP/CER báo cáo giảng viên.)* |

### Các chỉ số đánh giá định lượng cần đo khi báo cáo

1. **Bước Phát hiện vùng biển số (Detection):**
   - `IoU` (Intersection over Union): mức độ trùng khớp giữa khung dự đoán và khung nhãn thật.
   - `Precision`, `Recall`, **`mAP@0.5`** và **`mAP@0.5:0.95`**.
2. **Bước Nhận dạng ký tự (OCR & Toàn hệ thống):**
   - **`CER` (Character Error Rate):** Tỷ lệ lỗi cấp ký tự, tính bằng `CER = (S + D + I) / N` (với `S`: thay thế, `D`: thiếu ký tự, `I`: thừa ký tự, `N`: tổng số ký tự biển số thật).
   - **Độ chính xác toàn biển số (`Plate-level Exact Match Accuracy`):** Tỷ lệ biển số đọc đúng hoàn toàn 100% ký tự và đúng thứ tự.
3. **Hiệu năng vận hành:** Độ trễ xử lý trung bình (`ms/ảnh`) và tốc độ khung hình (`FPS`) trên CPU/GPU.

---

## 3. Kiến trúc Pipeline Hệ thống hiện tại

```text
Đầu vào (Ảnh / Video / Webcam)
   │
   ▼
[1] Phát hiện vùng biển số (YOLOv5s - models/lp_detector.pt)
   │  └─ Trích xuất bounding box (xmin, ymin, xmax, ymax) có độ tin cậy cao nhất
   ▼
[2] Tiền xử lý ảnh biển số (src/core/preprocessing.py)
   │  └─ Tăng tương phản cục bộ CLAHE, làm sắc nét (Sharpen) & hỗ trợ xoay chỉnh nghiêng (Deskew)
   ▼
[3] Tách & Nhận dạng ký tự OCR (YOLOv8 - models/ocr_characters.pt)
   │  └─ Phát hiện từng ký tự (31 lớp) và lọc theo bảng chữ cái biển số Việt Nam
   ▼
[4] Hậu xử lý & Ghép chuỗi biển số (src/core/plate_utils.py)
   │  ├─ Phân tách biển 1 dòng / 2 dòng theo tỷ lệ khung (H/W > 0.45) và tọa độ tâm (cx, cy)
   │  └─ Gom nhóm kết quả OCR qua nhiều frame video bằng khoảng cách chỉnh sửa Levenshtein
   ▼
[5] Kiểm tra nghiệp vụ & Lưu trữ (src/core/violation.py)
   │  ├─ Đối chiếu danh sách xe ưu tiên/miễn phạt (data/xe_mien_phat.csv)
   │  ├─ Kiểm tra ngữ cảnh vi phạm (đèn đỏ, vạch dừng, đè làn, đỗ sai với models/yolov5s.pt)
   │  └─ Ghi nhật ký vào data/lich_su_vi_pham.csv & xuất báo cáo Excel (.xlsx)
```

---

## 4. Cấu trúc Thư mục Dự án

```text
VN-ALPR/
├── main.py                          # Điểm chạy chính (hỗ trợ cả chế độ Desktop & Web)
├── requirements.txt                 # Danh sách thư viện phụ thuộc
├── .gitignore                       # Quy tắc loại trừ file tạm, môi trường ảo, log
├── README.md                        # Tài liệu tổng quan dự án & phương pháp luận đề tài
│
├── src/                             # Mã nguồn chính của hệ thống
│   ├── config.py                    # Cấu hình đường dẫn chuẩn (pathlib) & ngưỡng tham số AI
│   ├── core/                        # Các module xử lý cốt lõi (độc lập giao diện)
│   │   ├── preprocessing.py         # Tiền xử lý ảnh: CLAHE, làm sắc nét, xoay ảnh deskew
│   │   ├── plate_utils.py           # Sắp xếp ký tự biển 1/2 dòng, lọc ký tự VN, Levenshtein
│   │   ├── recognizer.py            # Nạp mô hình YOLOv5 (offline) & YOLOv8 OCR, suy luận
│   │   └── violation.py             # Kiểm tra vi phạm, xe miễn phạt và đọc/ghi lịch sử CSV
│   ├── desktop/
│   │   └── app.py                   # Giao diện Desktop Tkinter nhận diện qua webcam
│   └── web/
│       ├── app.py                   # Flask server, định tuyến trang web & REST API
│       ├── services.py              # Dịch vụ xử lý ảnh tĩnh, luồng camera và video
│       ├── templates/               # Giao diện HTML5 + Bootstrap
│       └── static/uploads/          # Thư mục lưu file tải lên & kết quả tạm khi chạy Web
│
├── models/                          # Trọng số các mô hình học sâu (.pt)
│   ├── lp_detector.pt               # Mô hình YOLOv5 phát hiện vùng biển số xe
│   ├── ocr_characters.pt            # Mô hình YOLOv8 nhận dạng từng ký tự biển số
│   └── yolov5s.pt                   # Mô hình YOLOv5s phát hiện đèn giao thông & vật thể
│
├── data/                            # Dữ liệu cấu hình, lịch sử và ảnh mẫu
│   ├── xe_mien_phat.csv             # Danh sách biển số xe công vụ / miễn phạt
│   ├── lich_su_vi_pham.csv          # Nhật ký nhận diện và vi phạm
│   └── samples/                     # Bộ ảnh biển số Việt Nam mẫu phục vụ demo & kiểm thử
│
├── docs/                            # Tài liệu hướng dẫn chi tiết
│   ├── quick_start.md               # Hướng dẫn chạy nhanh trong 2 phút
│   └── web_guide.md                 # Tài liệu cấu hình & API phân hệ Web
│
├── tests/                           # Bộ kiểm thử tự động (Python unittest)
└── vendor/
    └── yolov5/                      # Thư viện YOLOv5 nội bộ giúp nạp mô hình hoàn toàn offline
```

---

## 5. Hướng dẫn Cài đặt & Sử dụng

### Bước 1: Chuẩn bị môi trường (Python 3.10 – 3.12)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

*(Lưu ý: Hệ thống nạp mô hình trực tiếp từ `models/` và `vendor/yolov5/` nên hoạt động hoàn toàn **offline**, không cần Internet khi thuyết trình/demo.)*

### Bước 2: Khởi chạy hệ thống

1. **Chạy ứng dụng Desktop (Tkinter + Webcam):**
   ```powershell
   python main.py
   ```
   Nhấn phím `SPACE` để chụp khung hình hiện tại từ camera và đọc biển số.

2. **Chạy ứng dụng Web Quản trị (Flask):**
   ```powershell
   python main.py --web
   ```
   Mở trình duyệt tại `http://127.0.0.1:5000` để giám sát trực tiếp, tải ảnh từ `data/samples/`, tải video, xem thống kê và xuất Excel. Có thể đổi cổng bằng `--port 8080`.

### Bước 3: Chạy kiểm thử tự động & kiểm tra quy tắc PR

```powershell
python -m unittest discover -s tests -v
python scripts/check_pr_rules.py --mode all
```

*(Khi mở Pull Request vào `main`, GitHub Actions workflow `.github/workflows/pr-quality-gate.yml` sẽ tự động chạy toàn bộ kiểm tra Backend, Frontend, Data/Models và bình luận báo cáo đánh giá trực tiếp trên PR.)*

---

## 6. Dữ liệu CSV & Định hướng Hoàn thiện Mở rộng

### Định dạng file CSV
- **`data/xe_mien_phat.csv`**: Danh sách xe ưu tiên miễn ghi nhận vi phạm (`bien_so,ghi_chu`).
- **`data/lich_su_vi_pham.csv`**: Nhật ký nhận diện tự động sinh ra trong quá trình vận hành (`ThoiGian,BienSo,HanhDong,DoiTuong,GhiChu`).

### Hướng cải tiến đề xuất cho báo cáo & giai đoạn tiếp theo
1. **Hậu xử lý ràng buộc cú pháp biển số Việt Nam:** Bổ sung kiểm tra biểu thức chính quy (2 số đầu mã tỉnh `11–99`, phần đuôi 4–5 chữ số) kết hợp tự động sửa ký tự dễ nhầm theo vị trí (`B → 8`, `D → 0`, `S → 5`, `Z → 2` tại các vị trí bắt buộc là số).
2. **Đa đối tượng & theo dõi liên khung (Tracking):** Mở rộng từ đọc 1 biển số (`plates[0]`) sang đọc đồng thời nhiều xe trong cùng khung hình kết hợp bộ theo dõi đối tượng (ByteTrack/SORT) và bỏ phiếu đa số (majority voting) qua nhiều frame video.
3. **Đo đạc thực nghiệm định lượng:** Xây dựng tập kiểm thử độc lập (khoảng 100–300 ảnh có nhãn thật phân theo điều kiện sáng/góc nghiêng) để báo cáo các chỉ số `mAP@0.5`, `CER`, `Exact Match Accuracy` và `FPS`.

Xem thêm hướng dẫn sử dụng chi tiết tại [docs/quick_start.md](docs/quick_start.md) và [docs/web_guide.md](docs/web_guide.md).
