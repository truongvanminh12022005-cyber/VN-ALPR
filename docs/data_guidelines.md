# Hướng dẫn Dữ liệu: Bộ Benchmark, Gán nhãn & Chia tập (VN-ALPR)

Tài liệu quy định cách thu thập, gán nhãn và lưu **bộ kiểm thử độc lập 150–200 ảnh**, cách chia tập huấn luyện để không rò rỉ dữ liệu, và cách chạy [scripts/evaluate_alpr.py](../scripts/evaluate_alpr.py) để lấy chỉ số Baseline.

---

## 1. Cấu trúc bộ benchmark

```text
data/benchmark/              # Bị .gitignore, lưu trên Google Drive của nhóm
├── ground_truth.csv         # Mỗi dòng là một biển số
├── sources.csv              # Nguồn và giấy phép của từng ảnh lấy từ bộ công khai
├── images/bm_0001.jpg       # Ảnh đã làm mờ khuôn mặt
├── labels/bm_0001.txt       # Khung biển số, định dạng YOLO
└── results/                 # Script sinh ra: baseline.md, predictions.csv
```

`data/samples/` có sẵn `ground_truth.csv` và `labels/` cho 3 ảnh mẫu, dùng làm **ví dụ định dạng**. Ba ảnh này không thuộc bộ benchmark và số đo trên chúng không phải Baseline.

---

## 2. Thu thập ảnh

**Nguồn ảnh:** ưu tiên ảnh nhóm tự chụp. Không rõ `lp_detector.pt` và `ocr_characters.pt` đã được huấn luyện trên bộ dữ liệu nào, nên ảnh lấy từ các bộ công khai (Roboflow, Kaggle, GitHub) có thể đã nằm trong tập huấn luyện và làm điểm cao giả. Nếu buộc phải dùng, ghi lại nguồn và giấy phép vào `sources.csv`, đồng thời báo cáo riêng phần đó.

**Hiện trạng v2:** 199 ảnh, 248 biển (178 ảnh từ Kaggle, 21 ảnh đêm từ Wikimedia Commons), đạt các chỉ tiêu dưới đây, trừ biển mờ còn thiếu 1. Chi tiết và kết quả đo: [baseline_benchmark_v2.md](baseline_benchmark_v2.md).

**Chỉ tiêu tối thiểu cho 150–200 ảnh** (một ảnh được tính vào nhiều hàng):

| Điều kiện | Số biển tối thiểu | Điều kiện | Số biển tối thiểu |
|---|---:|---|---:|
| Ô tô | 70 | Ban ngày | 80 |
| Xe máy | 70 | Ban đêm | 50 |
| Biển 1 dòng | 40 | Nghiêng | 30 |
| Biển 2 dòng | 80 | Mờ | 30 |

Nhóm dưới 30 biển thì mỗi biển sai làm lệch hơn 3 điểm phần trăm, chỉ nên xem để tham khảo.

**Yêu cầu:**
- Mỗi xe chỉ xuất hiện trong **một** ảnh. Nếu trích từ video, lấy một khung hình cho mỗi xe.
- Giữ nguyên độ phân giải, không cắt sát biển, không chỉnh sáng hay làm nét.
- Không chọn ảnh theo việc mô hình đọc đúng hay sai.

---

## 3. Lọc trùng và làm mờ khuôn mặt

Để ảnh gốc ở một thư mục **ngoài repo**, rồi chạy:

```powershell
python scripts/prepare_benchmark.py "D:\anh_goc"
```

Script giữ nguyên ảnh gốc và ghi ảnh đã xử lý vào `data/benchmark/images/`: bỏ ảnh gần trùng (dHash), làm mờ phần đầu của người phát hiện được, đổi tên thành `bm_XXXX.jpg`, bỏ EXIF (vị trí GPS, thời gian chụp). Có thể chạy thêm nhiều đợt, số thứ tự được nối tiếp.

**Bắt buộc xem lại từng ảnh**, vì bước tự động có thể bỏ sót người ở xa, sau kính xe hoặc trên biển quảng cáo:
- Che nốt khuôn mặt còn nhận ra được.
- Bỏ ảnh có biển số cần đọc bị che nhầm.
- Xem lại danh sách `Trùng: ...` để chắc chắn không bỏ nhầm ảnh khác xe.

---

## 4. Gán nhãn

### 4.1. `ground_truth.csv`

Mã hóa UTF-8, header đúng thứ tự sau:

```csv
filename,plate_text,vehicle_type,lines,lighting,difficulty
bm_0001.jpg,51G-486.60,oto,2,ngay,thuong
bm_0002.jpg,59-P1 547.02,xemay,2,dem,nghieng|mo
```

| Cột | Giá trị | Quy tắc |
|---|---|---|
| `filename` | Tên file trong `images/` | Ảnh có nhiều biển thì ghi nhiều dòng, **theo thứ tự trái sang phải** (tâm biển). |
| `plate_text` | `A–Z`, `0–9`, dấu `-`, `.`, khoảng trắng | Chữ in hoa, dòng trên trước dòng dưới. Dấu phân cách được bỏ khi chấm điểm. Chữ `Đ` ghi là `D` (`MĐ` → `MD`). |
| `vehicle_type` | `oto`, `xemay` | Xe tải, xe khách, rơ-moóc tính là `oto`. |
| `lines` | `1`, `2` | Số dòng chữ trên biển. |
| `lighting` | `ngay`, `dem` | Theo ánh sáng trời; hầm hoặc bãi xe trong nhà thiếu sáng ghi `dem`. |
| `difficulty` | `thuong` hoặc các thẻ bên dưới | Nhiều thẻ nối bằng `\|`, ví dụ `nghieng\|mo`. Không ghép `thuong` với thẻ khác. |

| Thẻ `difficulty` | Khi nào dùng |
|---|---|
| `nghieng` | Biển xoay hoặc lệch phối cảnh khoảng trên 10° |
| `mo` | Nhòe chuyển động hoặc mất nét, vẫn đọc được bằng mắt |
| `xa` | Chiều rộng biển dưới khoảng 80 px |
| `che` | Bị che hoặc bẩn một phần, vẫn suy ra được đủ ký tự |
| `loa` | Lóa đèn, phản quang, mưa |

Gán nhãn **mọi biển đọc được bằng mắt**, kể cả xe ở nền. Biển không đọc chắc chắn được thì bỏ qua, không đoán.

### 4.2. Khung biển số `labels/<tên ảnh>.txt`

Mỗi biển trong CSV cần một khung ôm sát bốn cạnh ngoài của biển. Dùng LabelImg, CVAT hoặc Roboflow và xuất định dạng YOLO: `class x_center y_center width height`, chuẩn hóa 0–1. Thứ tự dòng trong file không quan trọng vì script tự sắp khung từ trái sang phải để ghép với CSV.

Ảnh thiếu file khung vẫn chạy được, nhưng Detection Recall khi đó chỉ đếm số biển nên một khung sai vị trí vẫn được tính là đúng. Số đo đưa vào báo cáo cần có đủ khung.

### 4.3. Kiểm tra nhãn

Hai người kiểm tra chéo: người thứ hai đọc lại `plate_text` mà không nhìn nhãn cũ. Sau đó chạy:

```powershell
python scripts/evaluate_alpr.py --check-only
```

Lệnh này báo lỗi sai cột, sai giá trị, thiếu ảnh, lệch số khung, cảnh báo xe lặp lại và đếm số biển theo từng nhóm để đối chiếu chỉ tiêu ở mục 2.

---

## 5. Quy tắc chia tập chống data leakage

Áp dụng cho dữ liệu **huấn luyện** (khác với bộ benchmark ở trên): **70% train / 20% validation / 10% test**.

1. **Gom nhóm trước, chia sau.** Mọi ảnh của cùng một xe (cùng `plate_text`) hoặc cùng một video/phiên quay thuộc về một nhóm. Hai nhóm có chung xe thì gộp làm một.
2. **Chia theo nhóm, không chia theo ảnh.** Cả nhóm nằm trọn trong một tập. Tỷ lệ 70/20/10 tính gần đúng theo số ảnh.
3. **Giữ tỷ lệ điều kiện** (ô tô/xe máy, 1/2 dòng, ngày/đêm) tương đương giữa ba tập.
4. **Tăng cường dữ liệu sau khi chia**, chỉ trên tập train. Không lật ngang hoặc lật dọc.
5. **Benchmark đứng ngoài hoàn toàn.** Xe hoặc video đã có trong benchmark thì không được đưa vào train/validation/test, và không chỉnh ngưỡng hay siêu tham số dựa trên benchmark.
6. **Cố định và lưu lại cách chia** (danh sách file của từng tập) để các lần huấn luyện so sánh được với nhau.

---

## 6. Lưu trữ và bảo vệ dữ liệu cá nhân

Biển số và khuôn mặt có thể dùng để nhận ra một người, nên bộ dữ liệu được xử lý theo **Luật Bảo vệ dữ liệu cá nhân 91/2025/QH15** (xem mục 5.3 trong [báo cáo đề tài](bao_cao_tim_hieu_de_tai_VN_ALPR.md)).

- **Không commit** `data/benchmark/` lên Git, gồm cả `ground_truth.csv` và `predictions.csv`: repo đang công khai và hai file này chứa biển số thật.
- Nén `images/`, `labels/`, `ground_truth.csv`, `sources.csv` thành `benchmark_v2.zip` (có thể chia thành nhiều file `benchmark_v2_phanXX_tren_YY.zip`), tải lên thư mục Drive **chỉ chia sẻ cho thành viên nhóm** (không bật "bất kỳ ai có đường liên kết"). Sửa nhãn thì tăng phiên bản `v3`, `v4`, không ghi đè.
- Ghi phiên bản benchmark cạnh mọi số đo được công bố. Khi cần quản lý nhiều phiên bản có thể chuyển sang DVC với cùng cấu trúc thư mục.
- Ảnh gốc chưa làm mờ chỉ người thu thập giữ và xóa sau khi kiểm tra xong. Xóa bộ dữ liệu khi đề tài kết thúc và không còn cần dùng.

---

## 7. Chạy đánh giá Baseline

Tải mọi file `benchmark_v2*.zip`, giải nén tất cả vào `data/benchmark/`, rồi chạy:

```powershell
python scripts/evaluate_alpr.py
```

Script dùng ngưỡng của luồng web trong `src/config.py` (`plate_conf = 0,60`, `ocr_conf = 0,50`), đổi được bằng `--plate-conf` và `--ocr-conf`. Kết quả ghi vào `data/benchmark/results/`: `baseline.md` là bảng chỉ số phân tầng, `predictions.csv` là kết quả từng biển để phân tích lỗi.

| Chỉ số | Cách tính |
|---|---|
| **Detection Precision** | Số khung phát hiện khớp đúng (IoU ≥ 0,5) / tổng số khung dự đoán (`TP / (TP + FP)`) |
| **Detection Recall** | Số biển được phát hiện (IoU ≥ 0,5) / tổng số biển |
| **mAP@0.5** | Diện tích dưới đường cong Precision–Recall nội suy toàn điểm tại IoU ≥ 0,5 |
| **CER (OCR)** | `(S + D + I) / N`, chỉ trên các biển đã phát hiện được |
| **CER (e2e)** | Như trên nhưng trên mọi biển; biển bỏ sót tính là sai toàn bộ ký tự |
| **Exact Match** | Số biển đọc đúng 100% ký tự / tổng số biển (gồm cả biển bỏ sót) |
| **FPS** | Số ảnh / tổng thời gian phát hiện + OCR, không tính đọc file và nạp mô hình |

Lưu ý khi đọc kết quả:
- Có thể truyền `--no-vn-rules` để đo OCR thô nhằm so sánh tác động của bộ hậu xử lý luật biển số VN.
- FPS phụ thuộc máy; chỉ so sánh các lần chạy trên cùng thiết bị.
