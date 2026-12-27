# BÁO CÁO TỔNG KẾT TÌM HIỂU ĐỀ TÀI: NHẬN DIỆN BIỂN SỐ XE VIỆT NAM (VN-ALPR)

- **Học phần:** Trí tuệ nhân tạo (Artificial Intelligence)
- **Lĩnh vực:** Xử lý ảnh & Thị giác máy tính (Computer Vision / Deep Learning)
- **Hệ thống tham chiếu:** `VN-ALPR` (Nhận diện biển số xe Việt Nam tự động hoạt động offline)
- **Ngày tổng hợp & chuẩn hóa:** 20/12/2026

---

## 1. Tóm tắt điều hành (Executive Summary)

**Nhận diện biển số xe tự động (ALPR/ANPR)** là bài toán thị giác máy tính chuyển đổi ảnh tĩnh hoặc luồng video phương tiện ngoài thực tế thành chuỗi ký tự biển số chuẩn hóa kèm độ tin cậy và siêu dữ liệu nghiệp vụ (tọa độ, thời gian, loại biển, ảnh bằng chứng).

Tại Việt Nam, bài toán phức tạp hơn đáng kể so với kịch bản chuẩn ở phương Tây do: tồn tại đồng thời biển 1 dòng và 2 dòng với 3 kích thước chuẩn, 4 nhóm màu nền có cực tính tương phản ngược nhau, mật độ xe máy rất cao (biển nhỏ, dễ chồng lấn), đồng thời lưu hành song song biển định danh 5 số mới và biển 3–4 số cũ.

Các kết luận kỹ thuật cốt lõi rút ra từ quá trình tìm hiểu:
- **Kiến trúc hiệu quả nhất:** Học sâu nhiều giai đoạn (phát hiện biển → tiền xử lý/nắn thẳng → nhận dạng ký tự → hậu xử lý theo luật biển số VN → tổng hợp đa khung hình trên video).
- **Nút thắt hiệu năng nằm ở khâu OCR, không phải Detection:** Các công trình gần đây trên dữ liệu ô tô Việt Nam cho thấy phát hiện biển bằng YOLO đã đạt `mAP@0.5 = 99,3%`, trong khi độ chính xác khớp đúng toàn bộ chuỗi biển số mới đạt `89,21%` với PaddleOCR (chỉ cần sai 1 ký tự là tính sai cả biển).
- **Hai đòn bẩy nâng cao độ chính xác:** (1) Hậu xử lý dựa trên quy chuẩn hành chính Việt Nam dạng **cấu hình động** (tách khỏi mã nguồn để cập nhật theo thay đổi pháp lý), và (2) Theo dõi đối tượng kết hợp bỏ phiếu/hợp nhất đa khung hình trên video.
- **Định hướng triển khai của dự án `VN-ALPR`:** Tập trung siết chặt lõi ALPR offline (`YOLOv5s` phát hiện biển + `OpenCV` tiền xử lý + `YOLOv8` nhận dạng từng ký tự + `plate_utils`/`plate_rules`/`tracker` hậu xử lý & gộp đa khung hình), tách bạch rõ với các phân hệ nghiệp vụ mở rộng trên **nền tảng Web trình duyệt** (miễn phạt, cảnh báo vi phạm, Web Quản trị, duyệt thủ công, thống kê).

---

## 2. Đặc tả miền bài toán: Quy chuẩn biển số xe Việt Nam

Đây là **đặc tả đầu vào bắt buộc** chi phối trực tiếp thiết kế mô hình phát hiện, tách dòng, OCR và bộ luật hậu xử lý.

### 2.1. Căn cứ pháp lý hiện hành
- **Thông tư 79/2024/TT-BCA** (ban hành 15/11/2024, hiệu lực từ 01/01/2025, thay thế Thông tư 24/2023/TT-BCA): quy định cấp, thu hồi đăng ký và quy chuẩn ký hiệu, seri biển số tại **Điều 37**.
- **QCVN 08:2024/BCA** (ban hành kèm Thông tư 81/2024/TT-BCA): quy chuẩn kỹ thuật quốc gia về kích thước, kiểu chữ, màng phản quang.
- **Thông tư 13/2025/TT-BCA** và **Thông tư 51/2025/TT-BCA** (ban hành 30/06/2025, hiệu lực từ 01/07/2025): sửa đổi, bổ sung một số điều và cập nhật **Phụ lục 02** (bảng ký hiệu biển số theo địa phương sau sắp xếp đơn vị hành chính).

### 2.2. Kích thước vật lý và bố cục hiển thị

| Loại phương tiện | Số lượng & Kích thước chuẩn (Dài × Cao) | Tỷ lệ `H/W` (`W/H`) | Bố cục | Cấu trúc ký tự chuẩn |
|---|---|---|---|---|
| **Ô tô – biển dài** | 1 trong 2 biển, `520 × 110 mm` | `0,21` (`4,73`) | 1 dòng | `2 số địa phương` + `sê-ri chữ cái` + `5 số (000.01–999.99)` |
| **Ô tô, xe máy chuyên dùng – biển ngắn** | 1 trong 2 biển, `330 × 165 mm` | `0,50` (`2,00`) | 2 dòng | Dòng trên: mã địa phương + sê-ri; Dòng dưới: 5 số thứ tự |
| **Rơ-moóc, sơ-mi rơ-moóc** | 1 biển sau xe, `330 × 165 mm` | `0,50` (`2,00`) | 2 dòng | Tương tự ô tô trong nước, sê-ri riêng `RM` |
| **Mô tô, xe gắn máy** | 1 biển sau xe, `190 × 140 mm` | `0,74` (`1,36`) | 2 dòng | Dòng trên: mã địa phương + sê-ri; Dòng dưới: 5 số thứ tự |
| **Xe cơ giới nước ngoài** | Theo loại phương tiện (ô tô/mô tô) | Theo loại xe | 1 hoặc 2 dòng | Ô tô: `2 số địa phương` + `3 số mã nước/tổ chức` + `sê-ri` + `2 số (01–99)`. Mô tô: đuôi `3 số (001–999)` |

### 2.3. Phân nhóm màu nền – màu chữ và quy tắc ký tự sê-ri

| Màu nền – Màu chữ | Đối tượng áp dụng | Quy tắc sê-ri ký tự |
|---|---|---|
| **Trắng – Chữ đen** | Cá nhân, tổ chức trong nước (không kinh doanh vận tải) | **Ô tô:** 1 trong 20 chữ cái `A, B, C, D, E, F, G, H, K, L, M, N, P, S, T, U, V, X, Y, Z`.<br>**Mô tô (cấp mới):** 2 chữ cái trong 20 chữ trên (VD: `29-AA`). *Thực tế vẫn lưu hành song song biển cũ dạng chữ + số (VD: `29-B1`).* |
| **Vàng – Chữ đen** | Ô tô kinh doanh vận tải | 1 chữ cái trong tập 20 chữ cái dân sự nêu trên. |
| **Xanh – Chữ trắng** | Cơ quan Đảng, Nhà nước, tổ chức chính trị – xã hội, đơn vị sự nghiệp công lập | **Ô tô:** 1 trong 11 chữ cái `A, B, C, D, E, F, G, H, K, L, M`.<br>**Mô tô:** 1 chữ cái trong nhóm trên kết hợp 1 chữ số `1–9`. |
| **Đỏ – Chữ trắng** | Phương tiện quân sự (Bộ Quốc phòng) | Ký hiệu đơn vị quân đội theo quy định riêng. |
| **Trắng – Chữ đỏ/đen (Nước ngoài)** | Cơ quan đại diện ngoại giao, tổ chức quốc tế, người nước ngoài | Ký hiệu `NG`, `QT` (chữ đỏ; biển đại sứ/trưởng đại diện LHQ có gạch đỏ ngang), `CV`, `NN` (chữ đen). |

**Các sê-ri đặc thù và dấu hiệu bổ sung cần lưu ý:**
- Sê-ri chuyên biệt: `CD` (xe máy chuyên dùng), `RM` (rơ-moóc, sơ-mi rơ-moóc), `HC` (ô tô phạm vi hoạt động hạn chế), `KT` (doanh nghiệp quân đội), `LD` (liên doanh/vốn nước ngoài), và biển xe máy điện cũ có ký hiệu `MĐ` vẫn lưu hành theo điều khoản chuyển tiếp.
- Dấu hiệu nhận diện mới: xe năng lượng sạch gắn tem nhận diện **xanh lá**, biển trúng đấu giá gắn tem nền **đỏ–vàng**.

### 2.4. Bốn hệ quả thiết kế trực tiếp cho hệ thống AI
1. **Ngưỡng phân loại bố cục 1 dòng / 2 dòng phải tránh điểm biên `W/H = 2,0`:** Biển ô tô ngắn có tỷ lệ chuẩn đúng bằng `W/H = 2,0` (`H/W = 0,50`). Dùng điều kiện `W/H < 2,0` sẽ phân loại nhầm biển ô tô ngắn khi nghiêng nhẹ sang 1 dòng. Cần dùng ngưỡng an toàn `H/W > 0,45` (tương đương `W/H < 2,22`) hoặc bộ phân loại bố cục chuyên biệt.
2. **Không được loại cứng `Q`, `R`, `Đ` ở mức toàn cục:** Sáu chữ `I, J, O, Q, R, W` không thuộc tập 20 chữ cái **sê-ri dân sự thông thường**, nhưng `R` xuất hiện ở biển rơ-moóc (`RM`), `Q` xuất hiện ở biển tổ chức quốc tế (`QT`), và `Đ` còn tồn tại trên biển xe máy điện cũ (`MĐ`). Quy tắc lọc ký tự phải áp dụng **theo ngữ cảnh loại biển và vị trí**, thay vì cắt cứng một bảng duy nhất nếu mở rộng hỗ trợ đầy đủ mọi loại biển.
3. **Chấp nhận đa độ dài chuỗi số (3, 4 và 5 số):** Biển định danh mặc định 5 chữ số từ 15/08/2023, nhưng biển 3–4 số cấp trước đó vẫn lưu hành hợp pháp cho đến khi chủ xe làm thủ tục đổi/cấp lại.
4. **Cấu hình hóa quy tắc biển số (Configuration-driven):** Bảng mã địa phương (Phụ lục 02 đã thay đổi theo Thông tư 51/2025/TT-BCA) và tập mẫu regex phải đặt trong tệp cấu hình riêng (JSON/YAML/config) tách khỏi mã nguồn mô hình AI.

---

## 3. Các chức năng trọng tâm của hệ thống

Kiến trúc chức năng được phân tầng chặt chẽ để đảm bảo **lõi nhận diện biển số (Core ALPR)** độc lập hoàn toàn với giao diện và các nghiệp vụ mở rộng.

### 3.1. Sơ đồ luồng xử lý cốt lõi (Core ALPR Pipeline)

```mermaid
flowchart LR
    A["1. Thu nhận đầu vào\n(Ảnh tĩnh / Video / Webcam)"] --> B["2. Phát hiện biển số\n(Plate Detection - YOLO)"]
    B --> C["3. Tiền xử lý & Hiệu chỉnh\n(CLAHE, Sharpen, Deskew/Warp)"]
    C --> D["4. Phân loại bố cục & OCR\n(1/2 dòng · YOLO-Char / CRNN)"]
    D --> E["5. Hậu xử lý theo luật VN\n(Lọc ký tự, Regex, Sửa nhầm)"]
    E --> F{"Đầu vào là\nVideo?"}
    F -- "Có" --> G["6. Tổng hợp đa khung hình\n(Tracking / Levenshtein / Voting)"]
    F -- "Không" --> H["Kiểm tra ngưỡng tin cậy"]
    G --> H
    H -- "Đạt ngưỡng" --> I["Xuất sự kiện chuẩn hóa\n(Biển số, độ tin cậy, ảnh cắt)"]
    H -- "Thấp" --> J["Chuyển người duyệt\n(Human-in-the-loop)"]
```

### 3.2. Sáu khối chức năng trọng tâm của Lõi ALPR (Tầng 1 – Bắt buộc)

| STT | Khối chức năng trọng tâm | Đầu vào → Đầu ra | Yêu cầu kỹ thuật cốt lõi | Hiện trạng triển khai trong `VN-ALPR` | Hạng mục cần siết chặt |
|---|---|---|---|---|---|
| **1** | **Thu nhận & Chuẩn hóa đầu vào** | Ảnh (`PNG/JPG/JPEG`), Video (`MP4/AVI/MOV`), Webcam/RTSP → Khung hình chuẩn hóa | Kiểm tra định dạng/dung lượng an toàn; tách frame video ổn định tránh tràn RAM; lọc bỏ khung hình quá mờ trước khi suy luận. | Đã xây dựng tại `backend/web/services.py`, `backend/config.py` (giới hạn video `500 MB`, `frame_skip = 5`). | Bổ sung bộ lọc độ nét (phương sai Laplacian) loại bỏ frame nhòe chuyển động trước khi chạy YOLO. |
| **2** | **Phát hiện vùng biển số (Plate Detection)** | Khung hình RGB → Danh sách bounding box `(xmin, ymin, xmax, ymax, conf)` | Định vị chính xác biển ô tô và xe máy kích thước nhỏ trong nền phức tạp; lọc NMS; đảm bảo tọa độ cắt nằm trong biên ảnh; chạy hoàn toàn **offline**. | Đã cài đặt `PlateRecognizer.detect_plates()` trong `backend/core/recognizer.py` dùng **YOLOv5s** (`backend/models/lp_detector.pt`, nạp nội bộ qua `backend/vendor/yolov5/`), ngưỡng Web `0.60`. | Xử lý đồng thời **nhiều biển số** trên cùng khung hình và thêm lề đệm (padding) khi crop ROI. |
| **3** | **Tiền xử lý ROI & Hiệu chỉnh hình học** | Ảnh cắt vùng biển (ROI) → Ảnh biển rõ nét, thẳng trục | Cân bằng sáng cục bộ (khắc phục thiếu sáng/lóa đèn), tăng nét biên ký tự, nắn thẳng góc nghiêng hoặc méo phối cảnh trước khi OCR. | Đã có `enhance_plate_image()` (CLAHE + Sharpen), `enhance_contrast_lab()`, `compute_skew()`, `deskew()` (Canny + HoughLinesP) tại `backend/core/preprocessing.py`. | Kích hoạt và kiểm chứng thực nghiệm `deskew()` trong luồng `read_plate_text()`; nâng cấp lên **nắn phối cảnh 4 góc** (WPOD-NET / YOLO-Pose) cho camera góc cao. |
| **4** | **Nhận dạng ký tự (Character OCR)** | Ảnh biển đã chuẩn hóa → Danh sách `(ký tự, tọa độ cx/cy, conf)` hoặc chuỗi thô | Đọc chính xác các ký tự kể cả khi có bóng đổ, dính nét hoặc biển 2 dòng mà không làm đứt nét chữ như cách cắt đôi ảnh cứng `h // 2`. | Đã cài đặt `PlateRecognizer.read_plate_text()` dùng **YOLOv8** (`backend/models/ocr_characters.pt`, 31 lớp ký tự) định vị trực tiếp từng ký tự, ngưỡng Web `0.50`. | Bổ sung **Character-level NMS** loại các hộp ký tự chồng lấp trùng tâm `(cx, cy)` khi 1 ký tự nhận ra 2 nhãn khác nhau. |
| **5** | **Hậu xử lý theo luật VN & Hợp nhất đa khung hình** | Danh sách ký tự thô / chuỗi qua nhiều frame → Chuỗi biển số chuẩn hóa duy nhất | Phân dòng 1/2 dòng chính xác; áp ràng buộc vị trí (2 số đầu mã tỉnh, sê-ri hợp lệ, đuôi 3–5 số); sửa các cặp dễ nhầm (`0/O/D`, `1/I`, `8/B`, `5/S`, `2/Z`); khử nhiễu trùng lặp trên video. | Đã có `src/core/plate_utils.py`: lọc `VALID_PLATE_CHARS`, tách 2 dòng theo `H/W > 0.45`, sắp xếp theo `cx/cy`, chuẩn hóa chuỗi và gom nhóm video bằng khoảng cách **Levenshtein** (`find_canonical_plate`). | Bổ sung kiểm tra **Regex đa mẫu** (4–5 số, ô tô/xe máy) đọc từ cấu hình động, sửa nhầm theo vị trí, mở rộng cho ngoại lệ `RM`/`QT`, và nâng cấp lên **bỏ phiếu đa số có trọng số tin cậy** theo `track_id`. |
| **6** | **Kiểm thử tự động & Đánh giá định lượng** | Tập test có nhãn + bộ test đơn vị → Báo cáo chỉ số chất lượng | Tách biệt tầng lõi `src/core/` khỏi UI; kiểm thử tự động pipeline; đo riêng chỉ số Detection (`mAP`) và OCR (`CER`, `Plate Accuracy`) phân tầng theo điều kiện môi trường. | Đã có 20 test case `unittest` trong `tests/`, công cụ `scripts/check_pr_rules.py` và CI `.github/workflows/pr-quality-gate.yml`. | Xây dựng tập kiểm thử độc lập (tối thiểu 200–300 ảnh phân tầng ngày/đêm/nghiêng/xe máy/ô tô) để đo và công bố đầy đủ chỉ số định lượng. |

### 3.3. Các chức năng nghiệp vụ mở rộng (Tầng 2 – Đã tích hợp nền tảng & Tầng 3 – Định hướng)

- **Đã tích hợp nền tảng trong `VN-ALPR` (`backend/core/violation.py`, `backend/web/`, `frontend/`):**
  - *Đối chiếu danh sách xe ưu tiên / miễn phạt:* Tra cứu `data/xe_mien_phat.csv` và bảng `exempt_vehicles` (hỗ trợ khớp chính xác và khớp xấp xỉ ngưỡng `0.85` qua `find_exempt_note`).
  - *Phân tích ngữ cảnh vi phạm giao thông (mức thử nghiệm):* Sử dụng `backend/models/yolov5s.pt` (`detect_violations`) phát hiện tín hiệu đèn đỏ, vạch dừng/người đi bộ, đỗ sai quy định và lấn làn quanh vị trí xe.
  - *Ước lượng loại phương tiện cơ bản:* Phân loại sơ bộ `Xe máy` / `Ô tô` / `Xe bus` theo tỷ lệ và bề rộng khung biển (`classify_vehicle_by_plate_box`).
  - *Giao diện Web vận hành & Báo cáo:* Hệ thống **Web Quản trị (Flask)** chạy trực tiếp trên trình duyệt, hỗ trợ stream MJPEG realtime (`/realtime`), tải ảnh (`/upload_image`), phân tích video kèm overlay `<canvas>` (`/upload_video`), hàng đợi duyệt thủ công (`/api/review_queue`), quản lý lịch sử (`/history`), biểu đồ thống kê (`/stats`) và xuất Excel/CSV (`.xlsx`/`.csv`).
- **Định hướng mở rộng giai đoạn tiếp theo (Tầng 3):**
  - *Theo dõi đa đối tượng (Multi-Object Tracking):* Tích hợp `ByteTrack` hoặc `DeepSORT` gán `track_id` cho từng xe để bỏ phiếu OCR theo chuỗi thời gian, đếm lưu lượng và tránh ghi trùng bản ghi.
  - *Phân loại màu nền biển & nhận diện phương tiện chuyên biệt:* Phân loại 4 nhóm màu (trắng/vàng/xanh/đỏ) để kiểm tra chéo sê-ri (ví dụ biển xanh chỉ có `A–M`), kết hợp nhận diện loại xe/màu sơn (Vehicle Re-ID) chống biển số giả.
  - *Nghiệp vụ chuyên sâu:* Bãi đỗ xe thông minh (đối chiếu vào/ra, tính phí, whitelist), camera phạt nguội cấu hình vùng ROI/vạch dừng động, chuyển lưu trữ từ CSV sang `SQLite`/`PostgreSQL`.
  - *Xử lý ca cực khó:* Siêu phân giải (Super-Resolution) cho biển xa/nhỏ và tầng dự phòng dùng Mô hình Thị giác – Ngôn ngữ (VLM) cho ca mờ nhòe nặng.

---

## 4. Công nghệ sử dụng & Phân tích lựa chọn kỹ thuật

### 4.1. So sánh các hướng tiếp cận bài toán ALPR

| Hướng tiếp cận | Phát hiện biển số | Nhận dạng ký tự (OCR) | Ưu điểm | Nhược điểm | Phù hợp với VN-ALPR |
|---|---|---|---|---|---|
| **Xử lý ảnh truyền thống** | Cạnh Canny, Contour, màu sắc, tỷ lệ khung | Tách contour từng ký tự + KNN / SVM | Rất nhẹ, không cần GPU, dễ giải thích | Nhạy mạnh với ánh sáng, bóng đổ, góc nghiêng, nền phức tạp | Không phù hợp làm lõi chính; chỉ dùng làm bước tiền xử lý hỗ trợ |
| **Học máy cổ điển** | Haar Cascade, HOG + SVM | SVM / KNN trên đặc trưng HOG | Chạy nhanh trên CPU | Phải thiết kế đặc trưng thủ công, khái quát kém với biển 2 dòng & xe máy | Không đáp ứng độ chính xác thực tế |
| **Học sâu hai giai đoạn (Two-stage Deep Learning)** | Họ YOLO (`v5/v8/v11/v12`), WPOD-NET | `YOLOv8-Char`, `CRNN + CTC`, `PaddleOCR` | **Cân bằng tốt nhất giữa độ chính xác và tốc độ realtime; dễ đánh giá, sửa lỗi và nâng cấp từng tầng** | Cần dữ liệu gán nhãn cho cả hai pha; cần GPU khi huấn luyện | **Lựa chọn tối ưu (đang áp dụng)** |
| **Học sâu đầu–cuối (End-to-End)** | Một mạng duy nhất | Cùng mạng | Gọn, tối ưu hàm mất mát đồng thời | Rất khó huấn luyện, cần dữ liệu cực lớn, khó gỡ lỗi với biển 2 dòng VN | Chưa phù hợp ở quy mô dự án hiện tại |

### 4.2. So sánh 3 phương án nhận dạng ký tự (OCR) trọng tâm

| Phương án OCR | Cơ chế hoạt động | Điểm mạnh trên biển số Việt Nam | Điểm yếu / Lưu ý |
|---|---|---|---|
| **1. YOLO phát hiện từng ký tự (`YOLO-Char`)** *(Đang dùng trong `VN-ALPR`)* | Phát hiện trực tiếp tọa độ `(cx, cy)` và nhãn từng ký tự (`0–9`, chữ cái), sau đó sắp xếp theo dòng/cột. | **Xử lý tự nhiên cả biển 1 dòng và 2 dòng mà không cần cắt ảnh cứng**; dễ chạy offline nhẹ trên CPU/Edge; dễ kiểm soát tập lớp ký tự VN. | Cần dữ liệu gán nhãn khung bao ở mức từng ký tự; cần character-level NMS để tránh đọc đúp 1 ký tự. |
| **2. Kiến trúc chuỗi `CRNN + CTC` (+ Attention)** | CNN trích đặc trưng + Bi-LSTM đọc chuỗi + hàm mất mát CTC không cần tách ký tự. | Không phải gán nhãn tọa độ từng ký tự (chỉ cần nhãn chuỗi); đạt tỷ lệ lỗi rất thấp (WER `0,014` trên dữ liệu bãi xe – Dang và cs., 2024). | Với biển 2 dòng bắt buộc phải có khâu nắn thẳng + tách dòng (như CRAFT) rất chính xác trước khi đọc. |
| **3. Bộ OCR sẵn có (`PaddleOCR`, `EasyOCR`, `Tesseract`)** | Sử dụng mô hình nhận dạng văn bản đa năng (PP-OCRv4/SVTR...). | Triển khai mốc chuẩn (baseline) nhanh; trên ô tô VN, PaddleOCR đạt `89,21%` cả biển (vượt xa EasyOCR `25,97%` và Tesseract `12,77%`). | Chưa tối ưu cho font biển số VN, biển xe máy 2 dòng và ký tự đặc biệt (`Đ`); bộ cài nặng hơn khi triển khai offline hoàn toàn; cần fine-tune để đạt độ chính xác cao. |

### 4.3. Ngăn xếp công nghệ (Technology Stack) chuẩn của dự án `VN-ALPR`

Để thống nhất hoàn toàn giữa báo cáo và mã nguồn thực tế, dự án chốt ngăn xếp công nghệ sau:

| Lớp hệ thống | Công nghệ & Thư viện thực tế (`requirements.txt`) | Vai trò cụ thể trong dự án `VN-ALPR` | Hướng nâng cấp mục tiêu |
|---|---|---|---|
| **Ngôn ngữ & Môi trường** | `Python 3.10–3.12`, môi trường ảo `.venv` | Ngôn ngữ triển khai thống nhất toàn bộ hệ thống và kiểm thử. | Đóng gói Docker / chuẩn hóa triển khai biên. |
| **Phát hiện vùng biển số** | **YOLOv5s** (`torch`, `torchvision`, `vendor/yolov5/`, `models/lp_detector.pt`) | Phát hiện bounding box biển số hoàn toàn **offline**, tương thích nạp trọng số chéo Linux/Windows (`_windows_pathlib_compat`). | Nâng cấp/thử nghiệm `YOLOv8n`/`YOLO11n`/`YOLOv12n` và `WPOD-NET`/`YOLO-Pose` (4 góc). |
| **Nhận dạng ký tự (OCR)** | **YOLOv8** (`ultralytics>=8.0.0`, `models/ocr_characters.pt`) | Phát hiện trực tiếp **31 lớp ký tự** và tọa độ tâm `(cx, cy)` cho cả biển 1 dòng & 2 dòng. | Bổ sung đối chiếu chuẩn với `CRNN + CTC` / `PaddleOCR` fine-tuned trên cùng tập test VN. |
| **Xử lý ảnh & Tiền xử lý** | **OpenCV** (`opencv-python`), **NumPy**, **Pillow** | Chuyển không gian màu (GRAY/LAB), cân bằng sáng cục bộ **CLAHE**, lọc làm sắc nét (`filter2D`), phát hiện cạnh Canny, ước lượng góc nghiêng **HoughLinesP** & xoay ảnh (`deskew`). | Nắn phối cảnh 4 điểm (`cv2.getPerspectiveTransform`, `cv2.warpPerspective`) và lọc độ nét Laplacian. |
| **Hậu xử lý & Thuật toán chuỗi** | Python chuẩn (`re`, `difflib`) + `src/core/plate_utils.py` | Lọc tập ký tự VN, phân dòng theo `H/W > 0.45`, sắp xếp ký tự theo `(cx, cy)`, gom nhóm đa khung hình bằng khoảng cách **Levenshtein**. | Tệp cấu hình luật biển số (JSON/YAML) theo Thông tư 79/2024 & 51/2025, sửa lỗi theo vị trí, `ByteTrack` + Majority Voting. |
| **Ngữ cảnh vi phạm & Báo cáo** | **YOLOv5s COCO** (`models/yolov5s.pt`), `pandas`, `openpyxl` | Phát hiện đèn giao thông/vật thể quanh xe (mức thử nghiệm); xuất báo cáo thống kê Excel `.xlsx`. | Tách detector phương tiện chuyên biệt, cấu hình ROI/vạch dừng theo camera. |
| **Giao diện người dùng (Web)** | **Flask + HTML5 / Bootstrap / Chart.js / Canvas** (`frontend/`) | Giao diện Web chạy hoàn toàn trên trình duyệt: dashboard realtime MJPEG, upload ảnh/video, REST API, lịch sử & thống kê. | Offline hóa tài sản tĩnh UI, hiển thị đa biển số, giao diện duyệt ca mờ, xác thực người dùng và luồng camera IP `RTSP`. |
| **Tối ưu suy luận & Kiểm soát chất lượng** | `unittest` (20 test cases), `Ruff`, `scripts/check_pr_rules.py`, GitHub Actions CI | Đảm bảo tách tầng kiến trúc sạch, quy ước mã nguồn, tính toàn vẹn mô hình/dữ liệu trên mỗi PR. | Xuất mô hình sang **ONNX Runtime / TensorRT** (FP16/INT8) để chạy trên NVIDIA Jetson / Raspberry Pi. |

---

## 5. Chiến lược Dữ liệu (Data Strategy) & Bảo vệ Dữ liệu cá nhân

Chất lượng dữ liệu quyết định trực tiếp trần độ chính xác của hệ thống ALPR, đặc biệt với dữ liệu biển số Việt Nam vốn **chưa có một bộ chuẩn đánh giá công khai thống nhất (Public Benchmark)**.

### 5.1. Phân loại 4 lớp dữ liệu trong vòng đời hệ thống

| Lớp dữ liệu | Mục đích sử dụng | Định dạng & Cấu trúc nhãn | Nguồn & Quy mô đề xuất |
|---|---|---|---|
| **1. Dữ liệu huấn luyện Detection** | Huấn luyện mô hình phát hiện biển số (`lp_detector`) | Ảnh + tệp nhãn YOLO `.txt`: `class x_center y_center w h` (chuẩn hóa `[0, 1]`, lớp `license_plate`). *(Nếu nắn 4 góc: thêm 4 tọa độ keypoints góc biển).* | Kết hợp nguồn công khai (Roboflow Universe, Kaggle, GitHub – kiểm tra giấy phép & làm sạch nhãn) + ảnh tự chụp thực địa. Quy mô mục tiêu tối thiểu **2.000–3.000 ảnh** cân bằng ô tô/xe máy, ngày/đêm. |
| **2. Dữ liệu huấn luyện OCR** | Huấn luyện mô hình đọc ký tự (`ocr_characters` hoặc CRNN/PaddleOCR) | • **Hướng YOLO-Char:** Ảnh crop biển số + nhãn bbox từng ký tự (30–31+ lớp: `0–9` và chữ cái hợp lệ).<br>• **Hướng CRNN/PaddleOCR:** Ảnh crop biển (đã nắn thẳng/tách dòng) + chuỗi nhãn text ground-truth. | Trích cắt từ tập Detection + bổ sung **dữ liệu tổng hợp (Synthetic Data)** sinh theo font QCVN 08:2024/BCA cho các nhóm biển hiếm (vàng, xanh, đỏ, `NG/QT`, `RM`, chữ cái sê-ri ít gặp). |
| **3. Dữ liệu kiểm thử phân tầng độc lập (Benchmark nội bộ)** | Đánh giá khách quan cả 2 pha Detection và OCR trước khi công bố kết quả | Ảnh + nhãn khung biển + chuỗi biển chuẩn + thẻ điều kiện (`ngay/dem`, `oto/xemay`, `1dong/2dong`, `nghieng/mo/che`). | **Tối thiểu 200–300 ảnh độc lập hoàn toàn** (chưa từng xuất hiện xe/video đó trong tập huấn luyện), thu tại chính góc camera triển khai. |
| **4. Dữ liệu vận hành & mẫu trong `VN-ALPR`** | Chạy kiểm thử, demo offline, tra cứu miễn phạt và lưu nhật ký nghiệp vụ | • `data/samples/`: ảnh mẫu (`sample_car_plate.jpg`, `sample_multi_vehicles.jpg`, `sample_red_light.jpg`).<br>• `data/xe_mien_phat.csv`: `bien_so,ghi_chu`.<br>• `data/lich_su_vi_pham.csv`: `ThoiGian,BienSo,HanhDong,DoiTuong,GhiChu`. | Lưu quản lý trực tiếp trong repo (với dữ liệu mẫu nhỏ, `check_pr_rules.py` giới hạn tối đa 200 dòng lịch sử commit để tránh phình repo); khi vận hành thật chuyển sang SQLite/PostgreSQL. |

### 5.2. Quy trình chuẩn bị dữ liệu chặt chẽ (Chống sai lệch & rò rỉ)
1. **Tiêu chuẩn gán nhãn (LabelImg / CVAT / Roboflow):**
   - Khung bao biển số ôm sát 4 cạnh ngoài của biển, không thừa nền xe quá nhiều và không cắt lẹm ký tự biên.
   - Bỏ qua hoặc đánh dấu riêng các biển bị che khuất quá 50% hoặc quá mờ đến mức mắt người không đọc được để tránh làm nhiễu trọng số học.
   - Thống nhất chuẩn chuỗi ground-truth (chữ in hoa, quy ước rõ dấu gạch/dấu chấm khi tính `CER` và `Exact Match`).
2. **Chia tập chống rò rỉ dữ liệu (Zero Data Leakage):**
   - Chia theo tỷ lệ chuẩn **70% huấn luyện / 20% kiểm định (validation) / 10% kiểm thử (test)**.
   - **Nguyên tắc bắt buộc:** Phải nhóm theo **phương tiện / phiên quay video** trước khi chia. Tuyệt đối không tách ngẫu nhiên từng khung hình cắt từ cùng một đoạn video vào cả tập train và test (sẽ làm điểm đánh giá ảo cao hơn thực tế rất nhiều).
3. **Xử lý mất cân bằng lớp (Class Imbalance):**
   - Dữ liệu giao thông thực tế bị lệch nặng về biển nền trắng và một số mã tỉnh/sê-ri phổ biến. Cần lấy mẫu phân tầng (stratified sampling), bổ sung ảnh chụp thực địa các biển vàng/xanh/xe máy ban đêm, và kết hợp dữ liệu tổng hợp có điều chỉnh ánh sáng/nhiễu cho các lớp ký tự hiếm.
4. **Tăng cường dữ liệu (Data Augmentation) đúng bản chất ALPR:**
   - **Nên dùng:** Xoay nhẹ trong khoảng `±10°–15°`, biến đổi phối cảnh nhẹ, thay đổi độ sáng/tương phản/gamma (mô phỏng nắng gắt & ban đêm), thêm mờ chuyển động (`motion blur`) và nhiễu hạt (`Gaussian noise`), che khuất nhẹ ngoài vùng chữ cốt lõi.
   - **Cấm tuyệt đối:** Lật ngang (`Horizontal Flip`) và lật dọc (`Vertical Flip`) vì sẽ làm đảo ngược mặt chữ và phá hủy cấu trúc ký tự biển số.

### 5.3. Pháp lý và Bảo vệ dữ liệu cá nhân (Privacy by Design)
Theo **Luật Bảo vệ dữ liệu cá nhân số 91/2025/QH15** (hiệu lực từ 01/01/2026) và **Nghị định 356/2025/NĐ-CP**, hoạt động ghi hình nơi công cộng phục vụ an ninh, trật tự được thực hiện theo quy định nhưng dữ liệu chỉ được lưu trong thời gian cần thiết. Do biển số xe Việt Nam gắn với **mã định danh của chủ xe**, bộ dữ liệu `(biển số + thời gian + vị trí camera + ảnh)` có khả năng định danh trực tiếp cá nhân. Khi triển khai thực tế cần đảm bảo 5 nguyên tắc:
1. **Minh bạch và giới hạn mục đích:** Chỉ thu thập và xử lý đúng phạm vi nghiệp vụ (bãi xe, kiểm soát cổng, giám sát giao thông có thẩm quyền).
2. **Giới hạn thời gian lưu trữ (Data Retention):** Tự động xóa hoặc ẩn danh hóa bản ghi không vi phạm sau chu kỳ lưu trữ quy định.
3. **Phân quyền truy cập & Nhật ký kiểm toán:** Áp dụng phân quyền theo vai trò (RBAC) và ghi nhật ký mọi truy vấn tra cứu biển số.
4. **Mã hóa đầu–cuối:** Mã hóa dữ liệu khi truyền tải (HTTPS/TLS) và khi lưu trữ (Encryption at Rest).
5. **Tối thiểu hóa dữ liệu nhạy cảm:** Tự động làm mờ khuôn mặt người điều khiển và người đi đường không liên quan trong ảnh lưu trữ hoặc ảnh đưa vào tập huấn luyện.

---

## 6. Kết quả nghiên cứu tham khảo, Chỉ số đánh giá & Khó khăn – Giải pháp

### 6.1. Tổng hợp các công trình nghiên cứu tiêu biểu liên quan đến Việt Nam

> *Lưu ý học thuật:* Các công trình dưới đây sử dụng tập dữ liệu và thước đo khác nhau nên **không so sánh trực tiếp** trên cùng một mặt bằng; bảng này đóng vai trò tham chiếu phương pháp luận và mốc hiệu năng ngành.

| Nghiên cứu | Phạm vi dữ liệu | Phương pháp AI | Kết quả công bố & Nhận xét |
|---|---|---|---|
| **Nguyễn Hữu Tuân & Nguyễn Duy Trường Giang (2026)** | Ô tô VN (`25.364` ảnh train, `6.340` ảnh test) | `YOLOv12 (n, s, m)` + `PaddleOCR 3.3.2` | Phát hiện `mAP@0.5 = 99,3%` (bắt được `6.311/6.340` ảnh); khớp đúng cả biển `89,21%` (vs EasyOCR `25,97%`, Tesseract `12,77%`); `21 FPS` (YOLOv12m). Các bản n/s/m chỉ lệch ~`0,1%` mAP. Lỗi chính do biển nhỏ mờ, nghiêng lớn, bị che. |
| **Dang và cs. (2024)** | Bãi đỗ xe trong nhà, camera cố định | `YOLO` (xe) + `WPOD-NET` (biển) + `CRNN` cải tiến (`CTC + Attention`) | `WER = 0,014` ở bước OCR trong môi trường ánh sáng kiểm soát. |
| **Le và cs. (2023)** | Xe máy Việt Nam (biển 2 dòng kích thước nhỏ) | 3 tầng nối tiếp dùng `YOLOv8`: xe máy → biển → ký tự | `mAP` cao nhất đạt `93%` sau 300 epoch huấn luyện. |
| **Che và cs. (2023)** | Hệ ALPR Việt Nam & chuẩn quốc tế `UFPR-ALPR` | Phát hiện biển & ký tự + nắn biển thích ứng + ghép chuỗi theo thời gian | `96,7%` trên `UFPR-ALPR`; trên dữ liệu VN đạt `mAP@0.5 = 0,881` (biển) và `0,979` (ký tự). |
| **HCMIU (ĐHQG TP.HCM)** | Biển 1 dòng và nhiều dòng tại VN | `CRAFT` (tách dòng) + `Bi-LSTM + CTC` | Giải quyết trực tiếp cấu trúc biển nhiều dòng của Việt Nam (tóm tắt không công bố số đo định lượng). |

**Tham khảo thực tiễn triển khai tại Việt Nam (theo thông tin cơ quan chức năng & báo chí năm 2026, không phải đánh giá độc lập):** Cục CSGT đã triển khai mạng lưới camera AI phân tích tại biên (biển số, loại xe, tốc độ, mũ bảo hiểm, dây an toàn và hơn 20 hành vi vi phạm), tự động trích bằng chứng và đối soát cơ sở dữ liệu đăng ký xe tại Hà Nội, TP.HCM (PC08 hơn 1.000 camera) và Đồng Nai (762 camera). Với trường hợp biển mờ, việc đối soát chéo loại xe/màu sơn với dữ liệu đăng ký giúp suy luận khôi phục biển số với độ chính xác công bố khoảng 90%.

### 6.2. Bộ chỉ số đánh giá định lượng & Mục tiêu dự án `VN-ALPR`

Hệ thống phải được đo **phân tầng theo 6 điều kiện** (*ban ngày, ban đêm, trời mưa/lóa sáng, biển nghiêng, biển xa/nhỏ, bị che một phần*) thay vì chỉ báo cáo một con số trung bình:

| Pha đánh giá | Chỉ số | Công thức / Ý nghĩa | Mục tiêu đề xuất cho `VN-ALPR` |
|---|---|---|---|
| **Phát hiện biển (Detection)** | `IoU`, `Precision`, `Recall`, **`mAP@0.5`**, `mAP@0.5:0.95` | Độ chính xác định vị khung bao biển số (khớp khi `IoU ≥ 0,5`). | `mAP@0.5 ≥ 0,90` |
| **Nhận dạng ký tự (OCR)** | **`CER`** (Character Error Rate), `WER` | `CER = (S + D + I) / N` (thay thế, thiếu, thừa trên tổng số ký tự thật `N`). | `CER ≤ 5%` |
| **Toàn hệ thống (End-to-End)** | **`Plate-level Exact Match Accuracy`** | Tỷ lệ biển số đọc đúng hoàn toàn 100% ký tự và đúng thứ tự (sai 1 ký tự = sai cả biển). | `≥ 85%` (ảnh đơn); `≥ 92%` (video có gộp khung) |
| **Hiệu năng & Vận hành** | **`FPS`**, độ trễ (`ms/ảnh`), tỷ lệ chuyển duyệt thủ công | Tốc độ xử lý thời gian thực trên phần cứng mục tiêu và khối lượng ca tin cậy thấp. | `≥ 15 FPS` (GPU phổ thông/T4) hoặc ổn định với `frame_skip` trên CPU |

### 6.3. Ma trận khó khăn đặc thù tại Việt Nam và Giải pháp kỹ thuật

| Khó khăn đặc thù | Nguyên nhân & Tác động | Giải pháp kỹ thuật tương ứng |
|---|---|---|
| **Xe máy dày đặc, biển nhỏ (`140 × 190 mm`), chồng lấn** | Biển chiếm ít pixel trên khung hình rộng, dễ bỏ sót hoặc trộn ký tự giữa các xe sát nhau. | Phát hiện phương tiện trước (khi cần), giữ nguyên độ phân giải gốc vùng cắt ROI; chọn độ phân giải đầu vào phù hợp (`imgsz`). |
| **Biển nghiêng, mờ chuyển động, bị che một phần** | Nguyên nhân gây sai số lớn nhất ở khâu OCR do biến dạng hình học và mất cạnh nét chữ. | Lọc frame mờ (Laplacian); nắn thẳng (`deskew` / `WPOD-NET` / `YOLO-Pose` 4 góc); gộp đa khung hình trên video. |
| **Đa dạng bố cục (1 dòng/2 dòng, ngắn/dài)** | Bộ đọc chuỗi 1D lỗi khi gặp biển 2 dòng; cắt cứng `h // 2` dễ cắt đứt chữ. | Dùng `YOLO-Char` phân dòng theo tọa độ `cy` với ngưỡng `H/W > 0,45`, hoặc tách dòng thích ứng (CRAFT / chiếu ngang) trước khi đọc. |
| **4 nhóm màu nền có tương phản ngược nhau** | Chữ đen trên nền trắng/vàng và chữ trắng trên nền xanh/đỏ làm lệch phân phối độ sáng. | Huấn luyện cân bằng đủ 4 nhóm màu; tăng tương phản thích ứng cục bộ (`CLAHE`); phân loại màu nền để chuẩn hóa cực tính. |
| **Nhầm lẫn cặp ký tự đồng dạng (`0/O/D`, `1/I`, `8/B`, `5/S`, `2/Z`)** | Ảnh nhiễu/thiếu sáng làm mất nét phân biệt giữa chữ số và chữ cái. | Hậu xử lý dựa trên vị trí cú pháp theo Điều 37 Thông tư 79/2024/TT-BCA (2 ký tự đầu luôn là số, cụm cuối luôn là số, kiểm tra sê-ri theo loại biển). |
| **Biển cũ 3–4 số, `MĐ` đan xen biển định danh 5 số** | Ép cứng một mẫu regex 5 số sẽ loại bỏ nhầm biển hợp pháp đang lưu hành. | Khai báo đa mẫu biểu thức chính quy trong tệp cấu hình động, cập nhật được khi thông tư thay đổi. |
| **Biển bẩn, bong tróc, cố tình che dán hoặc làm giả** | Mất nét vật lý không thể khôi phục thuần túy từ một ảnh đơn. | Đặt ngưỡng tin cậy chuyển người duyệt (Human-in-the-loop); đối soát chéo loại xe/màu sơn với cơ sở dữ liệu đăng ký. |

---

## 7. Lộ trình hoàn thiện & Triển khai chuẩn (6 bước)

1. **Khóa phạm vi & bộ test phân tầng:** Thu thập và gán nhãn bộ kiểm thử độc lập (ô tô/xe máy, ngày/đêm, 1/2 dòng, biển nghiêng) tách biệt hoàn toàn với dữ liệu huấn luyện.
2. **Thiết lập đường cơ sở định lượng trên lõi `VN-ALPR` hiện tại:** Chạy đánh giá `mAP@0.5`, `CER`, `Plate Exact Match` và `FPS` của cặp `YOLOv5s + YOLOv8-Char` sẵn có.
3. **Siết chặt tiền xử lý & hậu xử lý:** Kích hoạt kiểm chứng `deskew()` (tiến tới nắn phối cảnh 4 góc), thêm `character-level NMS`, hỗ trợ đọc nhiều biển/khung hình, và bổ sung bộ luật hậu xử lý cấu hình động theo Thông tư 79/2024 & 51/2025/TT-BCA.
4. **Nâng cấp xử lý video:** Tích hợp theo dõi đối tượng (`ByteTrack`) kết hợp bỏ phiếu đa số có trọng số tin cậy thay cho chỉ gom nhóm chuỗi đơn thuần.
5. **Tối ưu triển khai thực tế:** Xuất mô hình sang `ONNX Runtime` / `TensorRT`, chuyển lưu trữ nhật ký sang `SQLite` / `PostgreSQL` khi mở rộng đa camera.
6. **Hoàn thiện tuân thủ bảo mật:** Áp dụng làm mờ khuôn mặt, giới hạn thời hạn lưu trữ, phân quyền truy cập và ghi nhật ký kiểm toán theo Luật 91/2025/QH15 trước khi đưa vào vận hành thực tế.

---

## 8. Tài liệu tham khảo

### A. Văn bản pháp luật và quy chuẩn kỹ thuật
1. Bộ Công an (2024), *Thông tư số 79/2024/TT-BCA ngày 15/11/2024 quy định về cấp, thu hồi chứng nhận đăng ký xe, biển số xe cơ giới, xe máy chuyên dùng* (hiệu lực từ 01/01/2025, thay thế Thông tư 24/2023/TT-BCA).
2. Bộ Công an (2024), *QCVN 08:2024/BCA – Quy chuẩn kỹ thuật quốc gia về biển số xe* (ban hành kèm Thông tư 81/2024/TT-BCA).
3. Bộ Công an (2025), *Thông tư số 13/2025/TT-BCA* và *Thông tư số 51/2025/TT-BCA ngày 30/06/2025* sửa đổi, bổ sung một số điều và Phụ lục 02 của Thông tư 79/2024/TT-BCA (hiệu lực từ 01/07/2025).
4. Quốc hội nước CHXHCN Việt Nam (2025), *Luật Bảo vệ dữ liệu cá nhân số 91/2025/QH15* (hiệu lực từ 01/01/2026) và *Nghị định số 356/2025/NĐ-CP* hướng dẫn thi hành.

### B. Công trình khoa học và nền tảng kỹ thuật AI
5. Redmon, J. et al. (2016), *You Only Look Once: Unified, Real-Time Object Detection*, CVPR 2016 (`arXiv:1506.02640`).
6. Shi, B., Bai, X., & Yao, C. (2017), *An End-to-End Trainable Neural Network for Image-based Sequence Recognition (CRNN)*, IEEE TPAMI (`arXiv:1507.05717`).
7. Graves, A. et al. (2006), *Connectionist Temporal Classification (CTC)*, ICML 2006.
8. Silva, S. M., & Jung, C. R. (2018), *License Plate Detection and Recognition in Unconstrained Scenarios (WPOD-NET)*, ECCV 2018.
9. Laroca, R. et al. (2021), *An Efficient and Layout-Independent Automatic License Plate Recognition System Based on the YOLO Detector*, IET Intelligent Transport Systems, DOI: `10.1049/itr2.12030`.
10. Zherzdev, S., & Gruzdev, A. (2018), *LPRNet: License Plate Recognition via Deep Neural Networks*.
11. Che, Q. H., Do Thanh, T., & Truong Van, C. (2023), *Character Time-series Matching For Robust License Plate Recognition* (`arXiv:2307.11336`).
12. Le, D. H., Mazumder, D., Quach, L. D., Banerjee, S., & Nguyen, V. D. (2023), *Robust Vietnam’s Motorcycle License Plate Detection and Recognition Using Deep Learning Model*, FDSE 2023, Springer CCIS 1925, DOI: `10.1007/978-981-99-8296-7_5`.
13. Dang, L. T. A. et al. (2024), *Vietnam Vehicle Number Recognition Based on an Improved CRNN with Attention Mechanism*, International Journal of Intelligent Transportation Systems Research.
14. Tian, Y., Ye, Q., & Doermann, D. (2025), *YOLOv12* (`arXiv:2502.12524`); Cui, C. et al. (2025), *PaddleOCR Technical Report* (`arXiv:2507.05595`).
15. Nguyễn Hữu Tuân & Nguyễn Duy Trường Giang (2026), *Ứng dụng các mô hình mạng học sâu nhận dạng biển số xe ô tô tự động*, Tạp chí Khoa học Công nghệ Hàng hải, số 87 (07-2026), DOI: `10.65154/jmst.1049`.
16. Đại học Quốc tế – ĐHQG TP.HCM (HCMIU), *Vietnamese License Plate Recognition Using CNN*, Kho học liệu số HCMIU.
17. *Advancing Multinational License Plate Recognition Through Synthetic and Real Data Fusion* (`arXiv:2601.07671`, 2026).

### C. Dữ liệu & Tài liệu kỹ thuật tham khảo
18. Tập dữ liệu tham khảo công khai: *Vietnamese Car License Plate Image Dataset* (Roboflow Universe, 2021) và các kho mã nguồn/hướng dẫn cộng đồng (`Ultralytics YOLO`, `PaddleOCR`).
19. Tư liệu tổng hợp thực tiễn triển khai Camera AI giao thông tại Hà Nội, TP.HCM (PC08) và Đồng Nai (Cục CSGT, VietNamNet, Tiền Phong, VOH, Thanh Niên, 2026).
