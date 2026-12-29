"""Kiểm tra tự động các quy tắc chất lượng dự án cho Pull Request.

Hỗ trợ kiểm tra độc lập từng mảng (structure, backend, frontend, data) hoặc toàn bộ (all),
dùng chung giữa máy cá nhân thành viên và GitHub Actions CI.
"""

from __future__ import annotations

import argparse
import ast
import csv
import py_compile
import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

IGNORED_DIRS = {
    ".git",
    ".venv",
    "venv",
    "env",
    "__pycache__",
    "vendor",
    "logs",
    "outputs",
    ".github",
    "benchmark",
}
SNAKE_CASE_PY_RE = re.compile(r"^[a-z][a-z0-9_]*\.py$|^__init__\.py$")
PERSONAL_PATH_RE = re.compile(r"""(?:[A-Za-z]:\\Users\\|/Users/|/home/)[^\s"'`]+""")
SECRET_ASSIGN_RE = re.compile(
    r"""(?i)\b(?:api_key|secret_key|password|access_token)\s*=\s*["'][^"']{8,}["']"""
)
HARDCODED_LOCALHOST_FETCH_RE = re.compile(r"""fetch\(\s*["']https?://(?:localhost|127\.0\.0\.1)""")

MAX_NON_MODEL_FILE_BYTES = 5 * 1024 * 1024  # 5 MB
MAX_COMMITTED_HISTORY_ROWS = 200

EXPECTED_EXEMPT_HEADER = ["bien_so", "ghi_chu"]
EXPECTED_HISTORY_HEADER = ["ThoiGian", "BienSo", "HanhDong", "DoiTuong", "GhiChu"]
REQUIRED_MODELS = ("lp_detector.pt", "ocr_characters.pt", "yolov5s.pt")


def _iter_project_files(root: Path) -> list[Path]:
    """Liệt kê các file trong dự án (bỏ qua thư mục ảo, cache, vendor và .git)."""
    results: list[Path] = []
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        rel_parts = path.relative_to(root).parts
        if any(part in IGNORED_DIRS for part in rel_parts):
            continue
        results.append(path)
    return sorted(results)


def check_structure_and_security(root: Path = PROJECT_ROOT) -> list[str]:
    """Kiểm tra quy tắc cấu trúc thư mục, đặt tên file, dung lượng và bảo mật cơ bản."""
    errors: list[str] = []

    for path in _iter_project_files(root):
        rel = path.relative_to(root)
        rel_posix = rel.as_posix()

        # 1. Chặn file log, file rác hệ điều hành và ảnh tải lên tạm thời
        if path.suffix.lower() == ".log" or path.name in {".DS_Store", "Thumbs.db"}:
            errors.append(f"[Structure] Không được commit file tạm/log: {rel_posix}")
        if rel_posix.startswith("frontend/static/uploads/") and path.name != ".gitkeep":
            errors.append(f"[Structure] Không được commit file upload tạm: {rel_posix}")

        # 2. Quy ước đặt tên file Python (snake_case)
        if path.suffix == ".py" and rel.parts[0] in {"backend", "scripts"}:
            if not SNAKE_CASE_PY_RE.match(path.name):
                errors.append(
                    f"[Naming] File Python phải đặt theo chuẩn snake_case: {rel_posix}"
                )

        # 3. Chặn file nhị phân dung lượng lớn ngoài thư mục backend/models/
        if (
            not rel_posix.startswith("backend/models/")
            and path.stat().st_size > MAX_NON_MODEL_FILE_BYTES
        ):
            size_mb = path.stat().st_size / (1024 * 1024)
            errors.append(
                f"[Structure] File vượt quá 5MB nằm ngoài backend/models/ "
                f"({size_mb:.1f}MB): {rel_posix}"
            )

        # 4. Quét đường dẫn cá nhân viết cứng & thông tin nhạy cảm trong mã nguồn
        if path.suffix == ".py" and rel_posix != "scripts/check_pr_rules.py":
            text = path.read_text(encoding="utf-8", errors="replace")
            for idx, line in enumerate(text.splitlines(), start=1):
                if PERSONAL_PATH_RE.search(line):
                    errors.append(
                        "[Security] Phát hiện đường dẫn máy cá nhân viết cứng tại "
                        f"{rel_posix}:{idx}"
                    )
                if SECRET_ASSIGN_RE.search(line):
                    errors.append(
                        f"[Security] Nghi ngờ mật khẩu/API key viết cứng tại {rel_posix}:{idx}"
                    )

    return errors


def check_backend(root: Path = PROJECT_ROOT) -> list[str]:
    """Kiểm tra cú pháp Python, phân tầng kiến trúc core/web và lỗi thực thi nguy hiểm."""
    errors: list[str] = []
    py_files: list[Path] = []
    for folder in ("backend", "scripts"):
        target = root / folder
        if target.is_dir():
            for path in sorted(target.rglob("*.py")):
                rel_parts = path.relative_to(root).parts
                if any(part in IGNORED_DIRS for part in rel_parts):
                    continue
                py_files.append(path)

    for path in py_files:
        rel_posix = path.relative_to(root).as_posix()
        try:
            py_compile.compile(str(path), doraise=True)
        except py_compile.PyCompileError as exc:
            errors.append(f"[Backend] Lỗi cú pháp Python tại {rel_posix}: {exc.msg}")
            continue

        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=rel_posix)

        for node in ast.walk(tree):
            # Chặn bare `except:` làm nuốt lỗi im lặng
            if isinstance(node, ast.ExceptHandler) and node.type is None:
                errors.append(
                    "[Backend] Không dùng 'except:' trần (hãy bắt lỗi cụ thể) tại "
                    f"{rel_posix}:{node.lineno}"
                )

            # Kiểm tra kiến trúc: backend/core không được phụ thuộc ngược vào tầng web/UI
            if rel_posix.startswith("backend/core/"):
                imported_modules: list[str] = []
                if isinstance(node, ast.Import):
                    imported_modules = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom) and node.module:
                    imported_modules = [node.module]
                for mod in imported_modules:
                    if mod.startswith(("backend.web", "frontend", "flask", "tkinter")):
                        errors.append(
                            f"[Backend] Vi phạm tách tầng: {rel_posix}:{node.lineno} "
                            f"không được import '{mod}'"
                        )

            # Không để cứng debug=True trong app.run() của Web server
            if rel_posix.startswith("backend/web/") and isinstance(node, ast.Call):
                if isinstance(node.func, ast.Attribute) and node.func.attr == "run":
                    for kw in node.keywords:
                        if (
                            kw.arg == "debug"
                            and isinstance(kw.value, ast.Constant)
                            and kw.value.value is True
                        ):
                            errors.append(
                                "[Backend] Không đặt cứng debug=True trong "
                                f"{rel_posix}:{node.lineno}"
                            )

    return errors


def check_frontend(root: Path = PROJECT_ROOT) -> list[str]:
    """Kiểm tra cú pháp Jinja2, chuẩn HTML5, khớp DOM ID và đường dẫn API trong templates."""
    errors: list[str] = []
    templates_dir = root / "frontend" / "templates"
    if not templates_dir.is_dir():
        return ["[Frontend] Không tìm thấy thư mục templates: frontend/templates"]

    try:
        from jinja2 import Environment, TemplateSyntaxError
    except ImportError:
        Environment = None
        TemplateSyntaxError = Exception  # type: ignore[misc, assignment]

    jinja_env = Environment() if Environment is not None else None
    html_files = sorted(templates_dir.glob("*.html"))
    if not html_files:
        return ["[Frontend] Không có file HTML nào trong frontend/templates"]

    for path in html_files:
        rel_posix = path.relative_to(root).as_posix()
        text = path.read_text(encoding="utf-8")
        stripped = text.strip()

        # 1. Chặn file template bị comment chết toàn bộ
        if stripped.startswith("<!--") and stripped.endswith("-->"):
            errors.append(f"[Frontend] Template bị comment bỏ hoang toàn bộ: {rel_posix}")
            continue

        # 2. Kiểm tra khung HTML5 chuẩn
        lower_text = text.lower()
        if "<!doctype html>" not in lower_text:
            errors.append(f"[Frontend] Thiếu khai báo '<!DOCTYPE html>' tại {rel_posix}")
        if "<meta charset=" not in lower_text:
            errors.append(f"[Frontend] Thiếu khai báo '<meta charset=\"UTF-8\">' tại {rel_posix}")
        if "<title>" not in lower_text:
            errors.append(f"[Frontend] Thiếu thẻ '<title>' tại {rel_posix}")

        # 3. Kiểm tra cú pháp Jinja2
        if jinja_env is not None:
            try:
                jinja_env.parse(text)
            except TemplateSyntaxError as exc:
                errors.append(f"[Frontend] Lỗi cú pháp Jinja2 tại {rel_posix}: {exc}")

        # 4. Kiểm tra các getElementById('...') có tồn tại thẻ id="..." trong cùng template
        declared_ids = set(re.findall(r"""\bid=["']([^"']+)["']""", text))
        js_id_refs = set(re.findall(r"""getElementById\(\s*["']([^"']+)["']\s*\)""", text))
        missing_ids = sorted(js_id_refs - declared_ids)
        for missing_id in missing_ids:
            errors.append(
                f"[Frontend] JS gọi getElementById('{missing_id}') nhưng HTML thiếu id này "
                f"tại {rel_posix}"
            )

        # 5. Chặn URL localhost/127.0.0.1 viết cứng trong fetch()
        if HARDCODED_LOCALHOST_FETCH_RE.search(text):
            errors.append(
                f"[Frontend] Không viết cứng http://localhost trong fetch() tại {rel_posix} "
                "(hãy dùng đường dẫn tương đối '/api/...')"
            )

    return errors


def check_data_and_models(root: Path = PROJECT_ROOT) -> list[str]:
    """Kiểm tra schema file CSV, dữ liệu mẫu và tính duy nhất/toàn vẹn trọng số mô hình."""
    errors: list[str] = []

    # 1. Kiểm tra schema data/xe_mien_phat.csv
    exempt_csv = root / "data" / "xe_mien_phat.csv"
    if not exempt_csv.is_file():
        errors.append("[Data] Thiếu file cấu hình xe miễn phạt: data/xe_mien_phat.csv")
    else:
        with exempt_csv.open("r", encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.reader(handle))
        if not rows or [col.strip() for col in rows[0]] != EXPECTED_EXEMPT_HEADER:
            errors.append(
                f"[Data] Header data/xe_mien_phat.csv phải là {EXPECTED_EXEMPT_HEADER}"
            )
        else:
            seen_plates: set[str] = set()
            for row_idx, row in enumerate(rows[1:], start=2):
                if not any(cell.strip() for cell in row):
                    continue
                if len(row) != 2 or not row[0].strip() or not row[1].strip():
                    errors.append(
                        f"[Data] Dòng {row_idx} trong data/xe_mien_phat.csv thiếu cột hoặc để trống"
                    )
                    continue
                normalized = re.sub(r"[^A-Z0-9]", "", row[0].upper())
                if normalized in seen_plates:
                    errors.append(
                        f"[Data] Biển số bị trùng lặp '{row[0]}' tại dòng {row_idx} "
                        "trong data/xe_mien_phat.csv"
                    )
                seen_plates.add(normalized)

    # 2. Kiểm tra schema data/lich_su_vi_pham.csv
    history_csv = root / "data" / "lich_su_vi_pham.csv"
    if not history_csv.is_file():
        errors.append("[Data] Thiếu file lịch sử: data/lich_su_vi_pham.csv")
    else:
        with history_csv.open("r", encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.reader(handle))
        if not rows or [col.strip() for col in rows[0]] != EXPECTED_HISTORY_HEADER:
            errors.append(
                f"[Data] Header data/lich_su_vi_pham.csv phải là {EXPECTED_HISTORY_HEADER}"
            )
        elif len(rows) - 1 > MAX_COMMITTED_HISTORY_ROWS:
            errors.append(
                f"[Data] data/lich_su_vi_pham.csv có {len(rows) - 1} dòng "
                f"(> {MAX_COMMITTED_HISTORY_ROWS}); không nên commit log chạy thử lớn lên Git"
            )

    # 3. Kiểm tra ảnh mẫu trong data/samples/
    samples_dir = root / "data" / "samples"
    if not samples_dir.is_dir():
        errors.append("[Data] Thiếu thư mục ảnh mẫu: data/samples/")
    else:
        sample_files = [p for p in samples_dir.iterdir() if p.is_file()]
        if not sample_files:
            errors.append("[Data] Thư mục data/samples/ không có ảnh mẫu kiểm thử")
        for sample in sample_files:
            if sample.stat().st_size == 0:
                errors.append(f"[Data] Ảnh mẫu bị rỗng 0 byte: data/samples/{sample.name}")

    # 4. Kiểm tra các file trọng số AI (.pt) chỉ tập trung tại backend/models/ và không bị rỗng
    models_dir = root / "backend" / "models"
    for model_name in REQUIRED_MODELS:
        model_path = models_dir / model_name
        if not model_path.is_file():
            errors.append(f"[Models] Thiếu file trọng số bắt buộc: backend/models/{model_name}")
        elif model_path.stat().st_size == 0:
            errors.append(f"[Models] File trọng số bị rỗng 0 byte: backend/models/{model_name}")

    for pt_file in _iter_project_files(root):
        if pt_file.suffix.lower() == ".pt":
            rel_posix = pt_file.relative_to(root).as_posix()
            if not rel_posix.startswith("backend/models/"):
                errors.append(
                    "[Models] Phát hiện file mô hình (.pt) nằm ngoài thư mục backend/models/: "
                    f"{rel_posix}"
                )

    return errors


def run_checks(mode: str, root: Path = PROJECT_ROOT) -> list[str]:
    """Chạy nhóm kiểm tra theo `mode` và trả về danh sách toàn bộ lỗi phát hiện được."""
    mode_map = {
        "structure": [check_structure_and_security],
        "backend": [check_backend],
        "frontend": [check_frontend],
        "data": [check_data_and_models],
        "all": [
            check_structure_and_security,
            check_backend,
            check_frontend,
            check_data_and_models,
        ],
    }
    errors: list[str] = []
    for checker in mode_map[mode]:
        errors.extend(checker(root))
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description="Kiểm tra quy tắc chất lượng PR của dự án.")
    parser.add_argument(
        "--mode",
        choices=("all", "structure", "backend", "frontend", "data"),
        default="all",
        help="Nhóm quy tắc cần kiểm tra (mặc định: all).",
    )
    args = parser.parse_args()

    errors = run_checks(args.mode)
    if errors:
        print(f"❌ Phát hiện {len(errors)} vi phạm quy tắc (mode={args.mode}):")
        for err in errors:
            print(f"  - {err}")
        return 1

    print(f"✅ Tất cả quy tắc (mode={args.mode}) đều đạt chuẩn!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
