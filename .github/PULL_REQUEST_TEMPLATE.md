## Mô tả thay đổi
<!-- Trình bày ngắn gọn PR này giải quyết vấn đề gì hoặc thêm tính năng gì -->

## Phạm vi mảng ảnh hưởng
- [ ] **Core AI / CV** (`backend/core/`)
- [ ] **Backend Web** (`backend/web/`, `backend/config.py`, `backend/main.py`)
- [ ] **Frontend Web** (`frontend/templates/`, `frontend/static/`)
- [ ] **Data / Models** (`data/`, `backend/models/`)
- [ ] **Tests / Docs / CI** (`backend/tests/`, `docs/`, `.github/`)

## Cách đã kiểm thử
<!-- Nêu rõ lệnh hoặc kịch bản đã chạy thử trên máy cá nhân -->
- [ ] Đã chạy `python scripts/check_pr_rules.py --mode all`
- [ ] Đã chạy `python -m unittest discover -s backend/tests -t . -v`

## Checklist quy tắc nhóm
- [ ] Không commit file `.log`, ảnh/video upload tạm, hay đường dẫn máy cá nhân (`C:\Users\...`)
- [ ] Giữ tách tầng: `backend/core/` không import ngược từ `backend/web/` hoặc `frontend/`
- [ ] Nếu sửa HTML/JS: đã kiểm tra cú pháp Jinja2 và các `id` khớp với `getElementById`
