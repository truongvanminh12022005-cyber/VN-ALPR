# Baseline VN-ALPR trên benchmark v2 (22/12/2026)

Kết quả đo hai mô hình hiện có (`lp_detector.pt`, `ocr_characters.pt`) bằng [scripts/evaluate_alpr.py](../scripts/evaluate_alpr.py), ngưỡng của luồng web (`plate_conf = 0,60`, `ocr_conf = 0,50`), chạy trên CPU AMD, torch 2.16.0. Cách tính từng chỉ số nằm ở mục 7 của [data_guidelines.md](data_guidelines.md).

## 1. Kết quả

| Nhóm | Ảnh | Biển | Detection Recall | CER (OCR) | CER (e2e) | Exact Match | FPS |
|---|---:|---:|---:|---:|---:|---:|---:|
| Tất cả | 199 | 248 | 75.4% | 18.7% | 39.2% | 26.2% | 8.8 |
| vehicle_type=oto | 94 | 111 | 84.7% | 14.6% | 27.8% | 37.8% | 9.2 |
| vehicle_type=xemay | 110 | 137 | 67.9% | 22.4% | 47.5% | 16.8% | 8.4 |
| lines=1 | 55 | 62 | 87.1% | 18.1% | 28.6% | 35.5% | 9.5 |
| lines=2 | 150 | 186 | 71.5% | 18.9% | 42.4% | 23.1% | 8.5 |
| lighting=ngay | 163 | 198 | 78.3% | 18.9% | 37.0% | 26.3% | 8.8 |
| lighting=dem | 36 | 50 | 64.0% | 17.9% | 47.6% | 26.0% | 8.8 |
| difficulty=thuong | 90 | 94 | 95.7% | 8.0% | 12.0% | 48.9% | 8.6 |
| difficulty=nghieng | 72 | 78 | 56.4% | 42.0% | 67.6% | 5.1% | 9.0 |
| difficulty=mo | 24 | 29 | 55.2% | 36.6% | 65.4% | 3.4% | 8.6 |
| difficulty=xa | 52 | 75 | 74.7% | 20.0% | 40.5% | 20.0% | 8.2 |
| difficulty=loa | 9 | 9 | 55.6% | 7.1% | 50.0% | 33.3% | 8.9 |

- **CER (OCR)** chỉ tính trên biển đã phát hiện được. **CER (e2e)** và **Exact Match** tính trên mọi biển, biển bỏ sót coi như sai toàn bộ.
- Một biển có thể thuộc nhiều nhóm `difficulty`.
- Nhóm `mo` (29 biển) và `loa` (9) có dưới 30 biển, chỉ nên xem để tham khảo.
- FPS thay đổi khoảng 10% giữa các lần chạy, tùy tải của máy.

## 2. Bộ dữ liệu

- **199 ảnh, 248 biển**, đủ khung YOLO cho mọi biển được gán nhãn. Mỗi xe được gán nhãn trong một ảnh. Biển quá nhỏ, bị che hoặc không đọc chắc chắn thì không gán.
- **178 ảnh từ Kaggle:** [Vietnamese license plates](https://www.kaggle.com/datasets/tanhphp/vietnamese-license-plates) (tác giả `tanhphp`, giấy phép ghi trên trang là Apache 2.0). Tác giả cho biết ảnh được gom từ Google Images, nên chỉ dùng cho học tập và không phát tán lại công khai.
- **21 ảnh ban đêm từ [Wikimedia Commons](https://commons.wikimedia.org/wiki/Category:Night_in_Vietnam)** (CC BY-SA 4.0), cắt lấy vùng quanh xe từ ảnh đường phố khổ lớn. Tác giả và link gốc của từng ảnh nằm trong `sources.csv`; khi chia sẻ phải giữ file này và giữ nguyên giấy phép.
- **Xử lý:** chỉ lấy ảnh gốc, bỏ bản tăng cường (`_aug`); lọc trùng, làm mờ đầu người (tự động, rồi xem lại từng ảnh), bỏ ảnh bị vùng làm mờ che mất biển.
- **Nhãn:** khung biển của ảnh Kaggle lấy từ bộ gốc, bổ sung vài biển bị thiếu; khung của ảnh Commons được đo trên ảnh phóng to, không lấy từ mô hình của nhóm. Khung bổ sung, chữ trên biển và các thẻ điều kiện được gán nháp với sự hỗ trợ của AI, sau đó AI đọc lại lần hai toàn bộ biển mà không nhìn nhãn cũ: hai lần đọc khớp 247/249 biển. Trong hai biển lệch, một biển được giữ sau khi so nét chữ, một biển không đọc chắc chắn được nên đã bỏ cùng ảnh. Đây chưa phải kiểm tra chéo bởi người, nên **vẫn cần một thành viên đọc lại** trước khi coi là số chính thức.

| Điều kiện | Có | Chỉ tiêu | Điều kiện | Có | Chỉ tiêu |
|---|---:|---:|---|---:|---:|
| Ô tô | 111 | 70 | Ban ngày | 198 | 80 |
| Xe máy | 137 | 70 | Ban đêm | 50 | 50 |
| Biển 1 dòng | 62 | 40 | Nghiêng | 78 | 30 |
| Biển 2 dòng | 186 | 80 | **Mờ** | **29** | **30** |

**Khác với v1 (196 ảnh, 237 biển):** thêm 21 ảnh đêm (29 biển) và bỏ 17 ảnh ban ngày có độ phân giải thấp nhất để không vượt 200 ảnh; không bỏ ảnh có biển mờ hoặc lóa. Bỏ thêm 1 ảnh có biển không đọc chắc chắn được. Việc chọn không dựa vào kết quả của mô hình. Vì bộ ảnh khác nhau, không so trực tiếp số của v1 và v2.

**Hạn chế:**
- Ban đêm chỉ vừa đủ chỉ tiêu, mờ còn thiếu 1 biển. 21 ảnh đêm bổ sung phần lớn chụp ở Hà Nội bằng điện thoại, xe đa số đang đỗ, nên chưa đại diện cho camera giao thông ban đêm.
- Bản hiện tại của bộ Kaggle cập nhật 04/05/2026, sau khi hai mô hình được huấn luyện (24/12/2025). Tuy vậy ảnh gốc đã có trên mạng từ trước, nên **chưa loại trừ được** việc một số ảnh từng nằm trong tập huấn luyện. 20/21 ảnh Commons được chụp từ 30/12/2025 trở đi nên không thể nằm trong tập huấn luyện đó. Phần còn lại cần đối chiếu với danh sách ảnh huấn luyện.
- 22 ảnh có cạnh dài không quá 350 px (ảnh thu nhỏ), khó hơn ảnh camera thực tế.

## 3. Nhận xét

### 3.1. Bảng chữ cái của mô hình OCR bị lệch

Trên các biển đọc gần đúng, chữ số và các chữ `A`–`H` hầu như luôn đúng, còn mọi chữ từ `K` trở đi **hầu như luôn sai theo một quy luật**: `K→M`, `L→N`, `M→P`, `P→T`, `R→V`, `S→X`, `T→Y`, `U→Z`.

Số mẫu của mỗi chữ còn ít (1–9 lần, gộp cả v1), nhưng các lỗi khớp với giả thuyết sau: nhãn huấn luyện đánh số theo bảng 36 ký tự (`0–9`, `A–Z`), nhưng tên lớp lưu trong mô hình dùng bảng 31 ký tự (bỏ `I`, `J`, `O`, `Q`, `W`). Ví dụ lớp số 20 là `K` ở bảng 36 nhưng được ghi tên là `M`. `N` bị đọc thành `R`, rồi bị xóa vì `VALID_PLATE_CHARS` trong `src/config.py` thiếu `R`.

Thử đọc lại bằng bảng 36 ký tự (chỉ thay trong bộ nhớ, **không sửa mã nguồn hay mô hình**):

| | Hiện tại | Thử bảng 36 ký tự |
|---|---:|---:|
| Exact Match, tất cả | 26,2% | **33,5%** |
| Exact Match, nhóm `thuong` | 48,9% | **62,8%** |
| CER (OCR), tất cả | 18,7% | 17,0% |

Cách này không cứu được `V`, `X`, `Y`, `Z`: số thứ tự của chúng ở bảng 36 vượt quá 31 lớp của mô hình, nên cần sửa nhãn và huấn luyện lại.

### 3.2. Các điểm yếu khác

- **Biển nghiêng là nhóm yếu nhất:** Recall 56,4%, Exact Match 5,1%. Nên thử nắn phẳng biển trước khi đọc.
- **Ban đêm bị bỏ sót nhiều hơn ban ngày:** Recall 64,0% so với 78,3%. Khi đã phát hiện được biển thì CER hai nhóm gần nhau (17,9% và 18,9%), nên cần cải thiện bước phát hiện trước.
- **Xe máy kém ô tô:** Recall 67,9% so với 84,7%, một phần do ảnh xe máy có nhiều biển nghiêng hơn.
- **Nhầm `8` thành `B`** là lỗi chữ số thường gặp nhất. Có thể giảm bằng ràng buộc vị trí: hai ký tự đầu và phần số thứ tự luôn là chữ số.

## 4. Chạy lại

Tải cả 12 file `benchmark_v2_phanXX_tren_12.zip` từ Drive của nhóm, giải nén tất cả vào `data/benchmark/`, rồi chạy:

```powershell
python scripts/evaluate_alpr.py
```

Ảnh, nhãn và `predictions.csv` chứa biển số thật nên không đưa lên Git.
