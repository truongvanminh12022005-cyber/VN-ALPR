## Mô tả thay đổi
<!-- Trình bày ngắn gọn PR này giải quyết vấn đề gì hoặc thêm tính năng gì -->

## Phạm vi mảng ảnh hưởng
- [ ] **Core AI / CV** (`src/core/`)
- [ ] **Backend** (`src/web/`, `src/desktop/`, `src/config.py`, `main.py`)
- [ ] **Frontend** (`src/web/templates/`, `src/web/static/`)
- [ ] **Data / Models** (`data/`, `models/`)
- [ ] **Tests / Docs / CI** (`tests/`, `docs/`, `.github/`)

## Cách đã kiểm thử
<!-- Nêu rõ lệnh hoặc kịch bản đã chạy thử trên máy cá nhân -->
- [ ] Đã chạy `python scripts/check_pr_rules.py --mode all`
- [ ] Đã chạy `python -m unittest discover -s tests -v`

## Checklist quy tắc nhóm
- [ ] Tiêu đề PR đúng chuẩn Conventional Commits (`feat:`, `fix:`, `refactor:`, `docs:`, `test:`, `chore:`)
- [ ] Không commit file `.log`, ảnh/video upload tạm, hay đường dẫn máy cá nhân (`C:\Users\...`)
- [ ] Giữ tách tầng: `src/core/` không import ngược từ `src/web/` hoặc `src/desktop/`
- [ ] Nếu sửa HTML/JS: đã kiểm tra cú pháp Jinja2 và các `id` khớp với `getElementById`
