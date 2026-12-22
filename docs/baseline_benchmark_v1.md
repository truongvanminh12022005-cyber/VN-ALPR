# Baseline VN-ALPR trên benchmark v1 (22/12/2026)

Kết quả đo hai mô hình hiện có (`lp_detector.pt`, `ocr_characters.pt`) bằng [scripts/evaluate_alpr.py](../scripts/evaluate_alpr.py), ngưỡng của luồng web (`plate_conf = 0,60`, `ocr_conf = 0,50`), chạy trên CPU AMD, torch 2.16.0. Cách tính từng chỉ số nằm ở mục 7 của [data_guidelines.md](data_guidelines.md).

## 1. Kết quả

| Nhóm | Ảnh | Biển | Detection Recall | CER (OCR) | CER (e2e) | Exact Match | FPS |
|---|---:|---:|---:|---:|---:|---:|---:|
| Tất cả | 196 | 237 | 78.1% | 19.5% | 37.6% | 25.7% | 9.5 |
| vehicle_type=oto | 93 | 110 | 87.3% | 16.7% | 27.4% | 36.4% | 10.0 |
| vehicle_type=xemay | 108 | 127 | 70.1% | 22.3% | 45.8% | 16.5% | 9.0 |
| lines=1 | 55 | 62 | 90.3% | 19.4% | 27.2% | 35.5% | 10.4 |
| lines=2 | 147 | 175 | 73.7% | 19.5% | 41.1% | 22.3% | 9.2 |
| lighting=ngay | 181 | 216 | 79.6% | 19.7% | 36.6% | 25.5% | 9.5 |
| lighting=dem | 15 | 21 | 61.9% | 17.0% | 48.3% | 28.6% | 8.9 |
| difficulty=thuong | 79 | 82 | 96.3% | 7.7% | 11.1% | 48.8% | 9.2 |
| difficulty=nghieng | 72 | 78 | 56.4% | 42.3% | 67.9% | 5.1% | 9.8 |
| difficulty=mo | 21 | 26 | 61.5% | 38.9% | 62.8% | 3.8% | 8.9 |
| difficulty=xa | 65 | 83 | 81.9% | 22.4% | 36.6% | 20.5% | 9.0 |
| difficulty=loa | 9 | 9 | 55.6% | 7.1% | 50.0% | 33.3% | 9.8 |

- **CER (OCR)** chỉ tính trên biển đã phát hiện được. **CER (e2e)** và **Exact Match** tính trên mọi biển, biển bỏ sót coi như sai toàn bộ.
- Một biển có thể thuộc nhiều nhóm `difficulty`.
- Nhóm `dem` (21 biển), `mo` (26) và `loa` (9) có dưới 30 biển, chỉ nên xem để tham khảo.

## 2. Bộ dữ liệu

- **196 ảnh, 237 biển**, đủ khung YOLO cho mọi biển. Mỗi xe chỉ xuất hiện trong một ảnh.
- **Nguồn:** [Vietnamese license plates](https://www.kaggle.com/datasets/tanhphp/vietnamese-license-plates) trên Kaggle (tác giả `tanhphp`, giấy phép ghi trên trang là Apache 2.0). Tác giả cho biết ảnh được gom từ Google Images, nên chỉ dùng cho học tập và không phát tán lại công khai.
- **Xử lý:** chỉ lấy ảnh gốc, bỏ bản tăng cường (`_aug`); lọc trùng, làm mờ đầu người, bỏ ảnh bị vùng làm mờ che mất biển.
- **Nhãn:** khung biển lấy từ bộ gốc, bổ sung 7 biển bị thiếu. Chữ trên biển và các thẻ điều kiện được gán nháp với sự hỗ trợ của AI, **cần một thành viên đọc lại** trước khi coi là số chính thức.

| Điều kiện | Có | Chỉ tiêu | Điều kiện | Có | Chỉ tiêu |
|---|---:|---:|---|---:|---:|
| Ô tô | 110 | 70 | Ban ngày | 216 | 80 |
| Xe máy | 127 | 70 | **Ban đêm** | **21** | **50** |
| Biển 1 dòng | 62 | 40 | Nghiêng | 78 | 30 |
| Biển 2 dòng | 175 | 80 | **Mờ** | **26** | **30** |

**Hạn chế:**
- Còn thiếu 29 biển ban đêm và 4 biển mờ, nên bổ sung bằng ảnh nhóm tự chụp.
- Bản hiện tại của bộ Kaggle cập nhật 04/05/2026, sau khi hai mô hình được huấn luyện (24/12/2025). Tuy vậy ảnh gốc đã có trên mạng từ trước, nên **chưa loại trừ được** việc một số ảnh từng nằm trong tập huấn luyện. Cần đối chiếu với danh sách ảnh huấn luyện.
- 40 ảnh có cạnh dài không quá 350 px (ảnh thu nhỏ), khó hơn ảnh camera thực tế.

## 3. Nhận xét

### 3.1. Bảng chữ cái của mô hình OCR bị lệch

Trên các biển đọc gần đúng, chữ số và các chữ `A`–`H` hầu như luôn đúng, còn mọi chữ từ `K` trở đi **đều sai theo một quy luật**: `K→M`, `L→N`, `M→P`, `P→T`, `R→V`, `S→X`, `T→Y`, `U→Z`.

Số mẫu của mỗi chữ còn ít (1–9 lần), nhưng cả tám chữ đều lệch đúng như giả thuyết sau: nhãn huấn luyện đánh số theo bảng 36 ký tự (`0–9`, `A–Z`), nhưng tên lớp lưu trong mô hình dùng bảng 31 ký tự (bỏ `I`, `J`, `O`, `Q`, `W`). Ví dụ lớp số 20 là `K` ở bảng 36 nhưng được ghi tên là `M`. `N` bị đọc thành `R`, rồi bị xóa vì `VALID_PLATE_CHARS` trong `src/config.py` thiếu `R`.

Thử đọc lại bằng bảng 36 ký tự (chỉ thay trong bộ nhớ, **không sửa mã nguồn hay mô hình**):

| | Hiện tại | Thử bảng 36 ký tự |
|---|---:|---:|
| Exact Match, tất cả | 25,7% | **33,3%** |
| Exact Match, nhóm `thuong` | 48,8% | **62,2%** |
| CER (OCR), tất cả | 19,5% | 17,7% |

Cách này không cứu được `V`, `X`, `Y`, `Z`: số thứ tự của chúng ở bảng 36 vượt quá 31 lớp của mô hình, nên cần sửa nhãn và huấn luyện lại.

### 3.2. Các điểm yếu khác

- **Biển nghiêng là nhóm yếu nhất:** Recall 56,4%, Exact Match 5,1%. Nên thử nắn phẳng biển trước khi đọc.
- **Xe máy kém ô tô:** Recall 70,1% so với 87,3%, một phần do ảnh xe máy có nhiều biển nghiêng hơn.
- **Nhầm `8` thành `B`** là lỗi chữ số thường gặp nhất. Có thể giảm bằng ràng buộc vị trí: hai ký tự đầu và phần số thứ tự luôn là chữ số.

## 4. Chạy lại

Tải `benchmark_v1.zip` từ Drive của nhóm, giải nén vào `data/benchmark/`, rồi chạy:

```powershell
python scripts/evaluate_alpr.py
```

Ảnh, nhãn và `predictions.csv` chứa biển số thật nên không đưa lên Git.
