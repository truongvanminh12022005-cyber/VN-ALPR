"""Hậu xử lý biển số xe Việt Nam theo bộ luật cấu hình động (TT 79/2024 & TT 51/2025/TT-BCA).

Đọc tập quy tắc từ `data/vn_plate_rules.json` (tách khỏi mã nguồn AI) để:
- Kiểm tra tính hợp lệ đa mẫu (3/4/5 số, ô tô, xe máy, biển chuyên biệt RM/CD/HC/KT/LD/MĐ,
  biển ngoại giao NG/QT/CV/NN và quân đội) kèm đối chiếu mã địa phương.
- Sửa lỗi nhầm lẫn ký tự theo ràng buộc vị trí (`0/O/D`, `1/I/L`, `8/B`, `5/S`, `2/Z`, `6/G`).
- Chuẩn hóa hiển thị biển số theo đúng bố cục Việt Nam.
"""

from __future__ import annotations

import functools
import json
import re
from pathlib import Path
from typing import Any

from backend.config import VN_PLATE_RULES_JSON


@functools.lru_cache(maxsize=8)
def _load_rules_cached(resolved_path: str) -> dict[str, Any]:
    data = json.loads(Path(resolved_path).read_text(encoding="utf-8"))
    data["_province_set"] = frozenset(data.get("province_codes", ()))
    data["_civil_set"] = frozenset(data.get("civil_series_letters", ""))
    compiled_formats = []
    for fmt in data.get("formats", ()):
        if not fmt.get("enabled", True):
            continue
        entry = dict(fmt)
        entry["_regex"] = re.compile(fmt["pattern"])
        entry["_display_regex"] = re.compile(fmt["display_regex"])
        compiled_formats.append(entry)
    data["_compiled_formats"] = compiled_formats
    return data


def load_plate_rules(rules_path: Path = VN_PLATE_RULES_JSON) -> dict[str, Any]:
    """Nạp bộ quy tắc biển số Việt Nam từ tệp JSON (có cache theo đường dẫn)."""
    return _load_rules_cached(str(rules_path.resolve()))


def normalize_vn_plate_text(plate_text: str) -> str:
    """Chuẩn hóa chuỗi biển số về ASCII in hoa (`Đ` -> `D`, chỉ giữ `A-Z` và `0-9`)."""
    if not plate_text:
        return ""
    ascii_text = plate_text.upper().replace("Đ", "D")
    return re.sub(r"[^A-Z0-9]", "", ascii_text)


def _infer_prefix_length(raw_plate: str) -> int | None:
    """Suy ra độ dài phần đầu (dòng trên) nếu chuỗi thô có dấu phân cách `-` hoặc khoảng trắng."""
    if not raw_plate:
        return None
    cleaned = raw_plate.strip().upper().replace("Đ", "D")
    parts = [re.sub(r"[^A-Z0-9]", "", p) for p in re.split(r"[\s\-]+", cleaned) if p]
    if len(parts) == 2 and parts[0] and parts[1]:
        return len(parts[0])
    if len(parts) >= 3 and len(parts[0]) == 2 and len(parts[1]) == 2:
        # Ví dụ "59-P1 547.02" -> phần đầu mã tỉnh + sê-ri là 4 ký tự
        return 4
    return None


def _matches_format(clean: str, fmt: dict[str, Any], province_set: frozenset[str]) -> bool:
    if len(clean) != fmt["length"]:
        return False
    if fmt.get("has_province") and clean[:2] not in province_set:
        return False
    return bool(fmt["_regex"].fullmatch(clean))


def validate_vn_plate(
    plate_text: str,
    rules: dict[str, Any] | None = None,
) -> tuple[bool, str | None]:
    """Kiểm tra chuỗi biển số có khớp hợp lệ với bộ luật Việt Nam hay không."""
    active_rules = rules or load_plate_rules()
    clean = normalize_vn_plate_text(plate_text)
    if not clean:
        return False, None

    province_set: frozenset[str] = active_rules["_province_set"]
    hint_prefix = _infer_prefix_length(plate_text)

    matches = [
        fmt
        for fmt in active_rules["_compiled_formats"]
        if _matches_format(clean, fmt, province_set)
    ]
    if not matches:
        return False, None

    if hint_prefix is not None:
        for fmt in matches:
            if fmt.get("prefix_length") == hint_prefix:
                return True, str(fmt["name"])
    return True, str(matches[0]["name"])


def _repair_slot_char(
    ch: str,
    slot_code: str,
    civil_set: frozenset[str],
    to_digit: dict[str, str],
    to_letter: dict[str, str],
) -> tuple[str, int] | None:
    """Sửa một ký tự tại vị trí có kiểu quy định (`D`, `N`, `C`, `A`)."""
    if slot_code == "D":
        if ch.isdigit():
            return ch, 0
        mapped = to_digit.get(ch)
        return (mapped, 1) if mapped is not None else None

    if slot_code == "N":
        if ch in "123456789":
            return ch, 0
        mapped = to_digit.get(ch)
        return (mapped, 1) if mapped in {"1", "2", "3", "4", "5", "6", "7", "8", "9"} else None

    if slot_code == "C":
        if ch in civil_set:
            return ch, 0
        mapped = to_letter.get(ch)
        return (mapped, 1) if mapped in civil_set else None

    if slot_code == "A":
        if "A" <= ch <= "Z":
            return ch, 0
        mapped = to_letter.get(ch)
        return (mapped, 1) if mapped is not None else None

    return None


def _repair_fixed_slice(
    raw_slice: str,
    allowed_values: list[str],
    to_letter: dict[str, str],
) -> tuple[str, int] | None:
    """Sửa cụm ký tự đặc thù cố định (VD: `RM`, `QT`, `NG`, `MD`) bằng bảng nhầm lẫn."""
    if raw_slice in allowed_values:
        return raw_slice, 0

    best: tuple[int, str] | None = None
    for target in allowed_values:
        if len(target) != len(raw_slice):
            continue
        edits = 0
        possible = True
        for src_ch, dst_ch in zip(raw_slice, target, strict=True):
            if src_ch == dst_ch:
                continue
            if to_letter.get(src_ch) == dst_ch:
                edits += 1
            else:
                possible = False
                break
        if possible and (best is None or edits < best[0]):
            best = (edits, target)
    return (best[1], best[0]) if best is not None else None


def _try_repair_for_format(
    clean: str,
    fmt: dict[str, Any],
    active_rules: dict[str, Any],
    max_edits: int,
) -> tuple[str, int] | None:
    if len(clean) != fmt["length"]:
        return None

    slot_pattern: str = fmt["slot_pattern"]
    fixed_slice = fmt.get("fixed_slice")
    fixed_start = fixed_slice["start"] if fixed_slice else -1
    fixed_end = fixed_slice["end"] if fixed_slice else -1

    chars = list(clean)
    edits = 0

    if fixed_slice is not None:
        repaired_token = _repair_fixed_slice(
            clean[fixed_start:fixed_end],
            fixed_slice["values"],
            active_rules["confusion_to_letter"],
        )
        if repaired_token is None:
            return None
        token_text, token_edits = repaired_token
        edits += token_edits
        if edits > max_edits:
            return None
        chars[fixed_start:fixed_end] = list(token_text)

    for idx, slot_code in enumerate(slot_pattern):
        if fixed_start <= idx < fixed_end:
            continue
        repaired = _repair_slot_char(
            chars[idx],
            slot_code,
            active_rules["_civil_set"],
            active_rules["confusion_to_digit"],
            active_rules["confusion_to_letter"],
        )
        if repaired is None:
            return None
        new_ch, cost = repaired
        chars[idx] = new_ch
        edits += cost
        if edits > max_edits:
            return None

    candidate = "".join(chars)
    if not _matches_format(candidate, fmt, active_rules["_province_set"]):
        return None
    return candidate, edits


def repair_vn_plate(
    plate_text: str,
    rules: dict[str, Any] | None = None,
    max_edits: int = 2,
) -> tuple[str, bool, str | None, int]:
    """Sửa lỗi nhầm ký tự theo vị trí dựa trên cấu hình luật biển số Việt Nam.

    Trả về `(bien_chuan_hoa, hop_le, ten_mau, so_ky_tu_da_sua)`.
    Nếu không khớp mẫu nào trong giới hạn `max_edits`, giữ nguyên chuỗi gốc để tránh bịa ký tự.
    """
    active_rules = rules or load_plate_rules()
    clean = normalize_vn_plate_text(plate_text)
    if not clean:
        return "", False, None, 0

    is_valid, fmt_name = validate_vn_plate(plate_text, rules=active_rules)
    if is_valid:
        return clean, True, fmt_name, 0

    hint_prefix = _infer_prefix_length(plate_text)
    best: tuple[int, int, int, str, str] | None = None
    for priority, fmt in enumerate(active_rules["_compiled_formats"]):
        attempt = _try_repair_for_format(clean, fmt, active_rules, max_edits=max_edits)
        if attempt is None:
            continue
        candidate, edits = attempt
        prefix_penalty = (
            0 if (hint_prefix is None or fmt.get("prefix_length") == hint_prefix) else 1
        )
        rank = (edits, prefix_penalty, priority, candidate, str(fmt["name"]))
        if best is None or rank < best:
            best = rank

    if best is None:
        return clean, False, None, 0
    return best[3], True, best[4], best[0]


def format_vn_plate(
    plate_text: str,
    format_name: str | None = None,
    rules: dict[str, Any] | None = None,
) -> str:
    """Định dạng chuỗi biển số hợp lệ về dạng hiển thị chuẩn (VD: `51G-486.60`, `59-P1 547.02`)."""
    active_rules = rules or load_plate_rules()
    clean = normalize_vn_plate_text(plate_text)
    if not clean:
        return ""

    target_name = format_name
    if target_name is None:
        is_valid, target_name = validate_vn_plate(plate_text, rules=active_rules)
        if not is_valid:
            return plate_text.strip()

    for fmt in active_rules["_compiled_formats"]:
        if fmt["name"] == target_name:
            return fmt["_display_regex"].sub(fmt["display_format"], clean)
    return clean


def postprocess_plate(
    raw_plate: str,
    rules: dict[str, Any] | None = None,
    max_edits: int = 2,
) -> dict[str, Any]:
    """Chạy trọn bộ hậu xử lý luật biển số VN trên kết quả OCR thô."""
    active_rules = rules or load_plate_rules()
    raw_clean = normalize_vn_plate_text(raw_plate)
    repaired, is_valid, format_name, corrections = repair_vn_plate(
        raw_plate,
        rules=active_rules,
        max_edits=max_edits,
    )
    formatted = (
        format_vn_plate(repaired, format_name=format_name, rules=active_rules)
        if is_valid
        else (raw_plate or "").strip()
    )
    return {
        "raw": (raw_plate or "").strip(),
        "raw_clean": raw_clean,
        "clean": repaired,
        "formatted": formatted,
        "is_valid": is_valid,
        "format_name": format_name,
        "corrections": corrections,
    }
