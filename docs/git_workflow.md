# Quy Tắc Làm Việc Git & GitHub (VN-ALPR)

Tài liệu quy định luồng quản lý mã nguồn **`feat -> develop -> main`**, quy tắc `pull / commit / push / Pull Request` và các tiêu chuẩn kiểm tra tự động (CI) áp dụng cho toàn bộ thành viên dự án **VN-ALPR**.

---

## 1. Mô hình nhánh `feat -> develop -> main`

```mermaid
flowchart LR
    M0["main\n(Bản ổn định / Demo / Release)"]
    D0["develop\n(Nhánh tích hợp chung)"]
    F1["feat/ocr-deskew\n(Tính năng mới)"]
    F2["fix/web-upload-video\n(Sửa lỗi)"]
    HF["hotfix/crash-camera\n(Sửa lỗi khẩn từ main)"]

    D0 -->|"Tách nhánh mới"| F1
    D0 -->|"Tách nhánh mới"| F2
    F1 -->|"PR + CI xanh + Review\n(Squash & Merge)"| D0
    F2 -->|"PR + CI xanh + Review\n(Squash & Merge)"| D0
    D0 -->|"PR Release + CI xanh\n(Merge Commit + Tag)"| M0
    M0 -.->|"Tách khi có lỗi khẩn"| HF
    HF -.->|"PR vào main & đồng bộ về develop"| M0
```

### Vai trò và quyền hạn từng nhánh

| Nhánh | Vai trò | Quy tắc bắt buộc |
|---|---|---|
| **`main`** | Mã nguồn ổn định nhất, dùng cho thuyết trình, demo và phát hành (release). | **Cấm push trực tiếp.** Chỉ nhận code qua PR từ `develop` (hoặc `hotfix/*` khi khẩn cấp), bắt buộc CI xanh và trưởng nhóm duyệt. |
| **`develop`** | Nhánh tích hợp chung cho mọi tính năng mới của cả nhóm. | **Cấm push trực tiếp.** Chỉ nhận code qua PR từ các nhánh `feat/*`, `fix/*`, `docs/*`, `refactor/*`, `chore/*`. |
| **`feat/*`** *(và `fix/*`, `docs/*`, ...)* | Nhánh làm việc cá nhân/nhóm nhỏ cho từng đầu việc cụ thể. | Luôn tách từ `develop` mới nhất; push thoải mái trên nhánh riêng; xóa nhánh sau khi đã merge vào `develop`. |
| **`hotfix/*`** | Sửa lỗi nghiêm trọng phát sinh trực tiếp trên `main`. | Tách từ `main`, merge qua PR vào `main`, sau đó merge ngược lại `develop` để không mất bản vá. |

---

## 2. Quy ước đặt tên nhánh, Commit & Tiêu đề Pull Request

### 2.1. Quy ước đặt tên nhánh
- Định dạng: `<type>/<scope>-<mo-ta-ngan>` (chữ thường, không dấu tiếng Việt, phân cách bằng dấu `-`).
- Ví dụ hợp lệ:
  - `feat/ocr-deskew` — thêm hiệu chỉnh góc nghiêng cho OCR
  - `feat/fe-roi-canvas` — vẽ vùng ROI trên giao diện Web
  - `fix/be-video-memory` — sửa lỗi rò bộ nhớ khi đọc video
  - `docs/git-workflow` — bổ sung tài liệu quy tắc Git
  - `chore/docker-compose` — cấu hình Docker Compose

### 2.2. Quy ước Commit & Tiêu đề PR (Khuyến nghị — không chặn CI)
Khuyến nghị đặt tiêu đề commit/PR rõ ràng theo mẫu Conventional Commits để dễ tra cứu lịch sử *(CI không chặn tiêu đề PR, chỉ kiểm tra cấu trúc thư mục, dữ liệu và logic xử lý)*:

```text
<type>(<scope>): <mô tả ngắn tối thiểu 5 ký tự>
```

- **Các `type` hợp lệ:** `feat`, `fix`, `docs`, `refactor`, `test`, `chore`, `style`, `ci`, `perf`.
- **Các `scope` khuyến nghị trong `VN-ALPR`:** `core`, `ocr`, `detect`, `be`, `fe`, `data`, `docker`, `docs`, `ci`.
- **Ví dụ ĐÚNG:**
  - `feat(ocr): bo sung loc ky tu bien so VN theo TT 79/2024`
  - `fix(fe): sua loi khong cap nhat trang thai camera realtime`
  - `chore(docker): them Dockerfile cho backend CPU va GPU`
- **Ví dụ nên tránh:** `update code`, `fix bug`, `sua file readme`.

---

## 3. Quy trình Push / Pull hàng ngày (`feat -> develop`)

### Bước 1 — Đồng bộ `develop` mới nhất trước khi làm việc
```powershell
git checkout develop
git pull --ff-only origin develop
```

### Bước 2 — Tạo nhánh tính năng từ `develop`
```powershell
git checkout -b feat/ocr-deskew
```

### Bước 3 — Viết code và commit gọn theo từng phần logic
```powershell
git status
git add <cac-file-da-sua>
git commit -m "feat(ocr): kich hoat deskew cho anh bien so nghieng"
```
*(Tránh dùng `git add .` bừa bãi để không đưa nhầm file tạm, ảnh upload hoặc cấu hình cá nhân vào commit.)*

### Bước 4 — Cập nhật code mới nhất từ `develop` & xử lý xung đột (Conflict) tại máy
Trước khi push hoặc khi `develop` có commit mới từ thành viên khác:
```powershell
git fetch origin
git merge origin/develop
```
- Nếu xảy ra **conflict**: mở các file báo xung đột, giữ lại đúng logic hai bên, lưu file rồi chạy:
  ```powershell
  git add <cac-file-da-xu-ly-conflict>
  git commit -m "chore(core): dong bo develop vao nhanh feat/ocr-deskew"
  ```
- *(Tùy chọn cho người quen Git)*: có thể dùng `git rebase origin/develop` thay cho `git merge` để lịch sử thẳng; nếu đã push nhánh cá nhân trước đó thì dùng `git push --force-with-lease` — **tuyệt đối không dùng `--force` trên `develop` hoặc `main`**.

### Bước 5 — Chạy kiểm tra cục bộ bắt buộc trước khi Push
Mọi PR đều chạy qua 3 build test chính trên GitHub Actions, vì vậy cần tự kiểm tra đạt chuẩn trước khi push:
```powershell
python -m unittest discover -s backend/tests -t . -v
python scripts/check_pr_rules.py --mode all
ruff check backend scripts
```

### Bước 6 — Push nhánh và tạo Pull Request vào `develop`
```powershell
git push -u origin feat/ocr-deskew
```
Trên GitHub:
1. Chọn **Base branch:** `develop` ← **Compare branch:** `feat/ocr-deskew`.
2. Đặt **Tiêu đề PR** ngắn gọn, rõ nội dung thay đổi.
3. Điền **Mô tả PR** nêu mục tiêu thay đổi và cách đã test, khuyến nghị dùng mẫu sau:
   ```markdown
   ### Mục tiêu thay đổi
   - Bổ sung bước hiệu chỉnh góc nghiêng `deskew()` trong luồng đọc ký tự OCR.

   ### Phạm vi ảnh hưởng
   - `src/core/recognizer.py`, `tests/test_plate_utils.py`

   ### Cách đã kiểm thử
   - Đã chạy `python -m unittest discover -s tests -v` (20/20 passed).
   - Đã chạy `python scripts/check_pr_rules.py --mode all` (đạt chuẩn).
   ```
4. Chờ 3 job CI (`Structure, Security & Data/Models`, `Backend, Core AI & Unit Tests`, `Frontend Templates & JS Rules`) báo xanh ✅ và có ít nhất **1 thành viên review duyệt (Approve)**.

### Bước 7 — Merge vào `develop` và dọn nhánh
- Chọn **Squash and merge** để mỗi tính năng gọn thành 1 commit sạch trên `develop`.
- Bấm **Delete branch** trên GitHub sau khi merge, và xóa nhánh cũ ở máy cá nhân:
  ```powershell
  git checkout develop
  git pull --ff-only origin develop
  git branch -d feat/ocr-deskew
  ```

---

## 4. Quy trình Release (`develop -> main`)

Chỉ thực hiện khi `develop` đã tích hợp ổn định (cuối tuần / mốc demo / bàn giao):

1. Đảm bảo toàn bộ CI trên nhánh `develop` đang xanh và đã chạy thử thực tế hệ thống Web (trình duyệt / Docker).
2. Tạo Pull Request trên GitHub: **Base:** `main` ← **Compare:** `develop`.
   - Tiêu đề ví dụ: `chore(ci): release phien ban v1.1.0 len main`
   - Mô tả liệt kê tóm tắt các tính năng/bản sửa lỗi có trong đợt release.
3. Sau khi CI xanh và trưởng nhóm duyệt, chọn **Create a merge commit** *(không chọn Squash and merge cho `develop -> main` để tránh lệch lịch sử và phát sinh conflict giả ở các đợt release sau)*.
4. Gắn thẻ phiên bản (Tag) trên `main`:
   ```powershell
   git checkout main
   git pull --ff-only origin main
   git tag -a v1.1.0 -m "Release v1.1.0"
   git push origin v1.1.0
   ```

---

## 5. Quy tắc CẤM & Checklist tránh lỗi CI Quality Gate

Các quy tắc sau được thực thi tự động bởi [scripts/check_pr_rules.py](../scripts/check_pr_rules.py) và [.github/workflows/pr-quality-gate.yml](../.github/workflows/pr-quality-gate.yml):

| Hạng mục | Quy tắc BẮT BUỘC / CẤM | Cách xử lý nếu bị báo lỗi |
|---|---|---|
| **Cấu trúc & Bảo mật** | • Cấm commit file `.log`, `.env`, `frontend/static/uploads/*`, file > 5 MB nằm ngoài `backend/models/`.<br>• Cấm viết cứng đường dẫn máy cá nhân (`C:\Users\...`) hoặc `api_key`/`password`/`secret_key` trong code.<br>• Tên file `.py` trong `backend/`, `scripts/` phải theo `snake_case`. | Xóa file rác khỏi staging (`git rm --cached`), dùng `pathlib` / biến môi trường `.env` và đổi tên file về `snake_case`. |
| **Backend & Core AI** | • `backend/core/` **không được import** Flask, Tkinter hay module giao diện Web.<br>• Code phải đạt chuẩn PEP 8 (`ruff check`, tối đa 100 ký tự/dòng) và vượt qua toàn bộ `unittest`. | Chạy `ruff check --fix backend scripts` và kiểm tra lại phụ thuộc giữa `backend/core/` và `backend/web/` / `frontend/`. |
| **Frontend** | • HTML5 hợp lệ, cú pháp Jinja2 đúng.<br>• Mọi `getElementById('...')` trong JS phải tồn tại `id="..."` tương ứng trong HTML.<br>• **Cấm** hardcode `http://localhost` hoặc `127.0.0.1` trong `fetch()`. | Dùng đường dẫn tương đối `fetch('/api/...')` và kiểm tra khớp ID giữa HTML và JS. |
| **Data & Models** | • Toàn bộ file trọng số `.pt` chỉ đặt trong `backend/models/` và không rỗng.<br>• Giữ đúng header của `data/xe_mien_phat.csv` (`bien_so,ghi_chu`, không trùng biển) và `data/lich_su_vi_pham.csv` (không commit quá `200` dòng lịch sử chạy thử). | Không commit log chạy thử dài lên Git; chỉ giữ dữ liệu mẫu gọn đúng schema. |

---

## 6. Khuyến nghị cấu hình Branch Protection trên GitHub (Dành cho Trưởng nhóm)

Vào **Repository Settings → Branches → Add branch protection rule** áp dụng cho cả `main` và `develop`:

- [x] **Require a pull request before merging**
  - `main`: tối thiểu **1–2 approvals** (ưu tiên trưởng nhóm duyệt).
  - `develop`: tối thiểu **1 approval** từ thành viên khác.
- [x] **Require status checks to pass before merging** — chọn đủ 3 job bắt buộc:
  - `Structure, Security & Data/Models`
  - `Backend, Core AI & Unit Tests`
  - `Frontend Templates & JS Rules`
- [x] **Require conversation resolution before merging** (giải quyết hết comment review trước khi merge).
- [x] **Do not allow bypassing the above settings** (với `main`) và **không cho phép force push / xóa nhánh**.
