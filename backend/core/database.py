"""Tầng lưu trữ CSDL dùng SQLAlchemy 2.0 (SQLite mặc định, hỗ trợ PostgreSQL qua DATABASE_URL).

Quản lý 2 bảng chính `detection_history` và `exempt_vehicles`, đồng thời giữ tương thích
nhập/xuất định dạng CSV và Excel (`.xlsx`) với dữ liệu lịch sử cũ.
"""

from __future__ import annotations

import csv
import datetime
import io
import logging
import os
from pathlib import Path

from sqlalchemy import Boolean, DateTime, Float, Integer, String, Text, create_engine, select
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker
from sqlalchemy.pool import NullPool, StaticPool

from backend.config import DEFAULT_DATABASE_URL, EXEMPT_VEHICLES_CSV, VIOLATION_HISTORY_CSV
from backend.core.plate_utils import normalize_plate
from backend.core.violation import HISTORY_COLUMNS, find_exempt_note

logger = logging.getLogger(__name__)

TIMESTAMP_FMT = "%Y-%m-%d %H:%M:%S"


class Base(DeclarativeBase):
    """Lớp cơ sở cho các ORM model SQLAlchemy 2.0 của VN-ALPR."""


class ExemptVehicle(Base):
    """Bảng danh sách phương tiện ưu tiên / miễn phạt (`exempt_vehicles`)."""

    __tablename__ = "exempt_vehicles"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    plate_number: Mapped[str] = mapped_column(String(32), unique=True, index=True, nullable=False)
    raw_plate: Mapped[str] = mapped_column(String(32), nullable=False)
    note: Mapped[str] = mapped_column(String(255), nullable=False, default="Xe miễn phạt")
    created_at: Mapped[datetime.datetime] = mapped_column(
        DateTime,
        nullable=False,
        default=datetime.datetime.now,
    )

    def to_dict(self) -> dict[str, object]:
        return {
            "id": self.id,
            "plate_number": self.plate_number,
            "raw_plate": self.raw_plate,
            "note": self.note,
            "created_at": self.created_at.strftime(TIMESTAMP_FMT),
        }


class DetectionHistory(Base):
    """Bảng nhật ký nhận diện biển số, vi phạm và hàng đợi duyệt thủ công (`detection_history`)."""

    __tablename__ = "detection_history"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    timestamp: Mapped[datetime.datetime] = mapped_column(
        DateTime,
        index=True,
        nullable=False,
        default=datetime.datetime.now,
    )
    plate_number: Mapped[str] = mapped_column(String(64), index=True, nullable=False, default="")
    normalized_plate: Mapped[str] = mapped_column(
        String(64), index=True, nullable=False, default=""
    )
    action: Mapped[str] = mapped_column(String(128), nullable=False, default="NHẬN DIỆN")
    target: Mapped[str] = mapped_column(String(255), nullable=False, default="")
    note: Mapped[str] = mapped_column(Text, nullable=False, default="")
    confidence: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    clarity: Mapped[str] = mapped_column(String(32), nullable=False, default="Rõ")
    vehicle_type: Mapped[str] = mapped_column(
        String(64), nullable=False, default="Không xác định"
    )
    source: Mapped[str] = mapped_column(String(32), nullable=False, default="image")
    crop_filename: Mapped[str | None] = mapped_column(String(255), nullable=True, default=None)
    needs_review: Mapped[bool] = mapped_column(Boolean, index=True, nullable=False, default=False)
    review_status: Mapped[str] = mapped_column(String(32), nullable=False, default="auto")
    reviewed_plate: Mapped[str | None] = mapped_column(String(64), nullable=True, default=None)
    reviewed_at: Mapped[datetime.datetime | None] = mapped_column(
        DateTime, nullable=True, default=None
    )

    def to_legacy_record(self) -> dict[str, str]:
        """Chuyển bản ghi sang đúng 5 cột chuẩn cũ để tương thích template, CSV và Excel."""
        display_plate = self.reviewed_plate or self.plate_number or "Không rõ"
        return {
            "ThoiGian": self.timestamp.strftime(TIMESTAMP_FMT),
            "BienSo": display_plate,
            "HanhDong": self.action,
            "DoiTuong": self.target,
            "GhiChu": self.note,
        }

    def to_dict(self) -> dict[str, object]:
        """Xuất JSON đầy đủ phục vụ các REST API và hàng đợi duyệt thủ công."""
        return {
            "id": self.id,
            "timestamp": self.timestamp.strftime(TIMESTAMP_FMT),
            "plate_number": self.plate_number,
            "normalized_plate": self.normalized_plate,
            "action": self.action,
            "target": self.target,
            "note": self.note,
            "confidence": round(float(self.confidence), 4),
            "clarity": self.clarity,
            "vehicle_type": self.vehicle_type,
            "source": self.source,
            "crop_filename": self.crop_filename,
            "needs_review": bool(self.needs_review),
            "review_status": self.review_status,
            "reviewed_plate": self.reviewed_plate,
            "reviewed_at": (
                self.reviewed_at.strftime(TIMESTAMP_FMT) if self.reviewed_at is not None else None
            ),
        }


def resolve_database_url(database_url: str | None = None) -> str:
    """Xác định chuỗi kết nối CSDL (ưu tiên tham số truyền vào -> `DATABASE_URL` -> SQLite)."""
    raw_url = (database_url or os.environ.get("DATABASE_URL") or DEFAULT_DATABASE_URL).strip()
    if raw_url.startswith("postgres://"):
        raw_url = "postgresql://" + raw_url[len("postgres://") :]
    return raw_url


def _ensure_sqlite_parent_dir(database_url: str) -> None:
    """Tạo thư mục cha nếu đường dẫn SQLite là file cục bộ."""
    prefix = "sqlite:///"
    if not database_url.startswith(prefix):
        return
    file_part = database_url[len(prefix) :].split("?", 1)[0]
    if not file_part or file_part == ":memory:":
        return
    Path(file_part).parent.mkdir(parents=True, exist_ok=True)


def create_db_engine(database_url: str | None = None) -> Engine:
    """Khởi tạo SQLAlchemy 2.0 Engine tương thích cả SQLite lẫn PostgreSQL."""
    resolved = resolve_database_url(database_url)
    _ensure_sqlite_parent_dir(resolved)
    engine_kwargs: dict[str, object] = {"pool_pre_ping": True}
    if resolved.startswith("sqlite"):
        engine_kwargs["connect_args"] = {"check_same_thread": False}
        if ":memory:" in resolved:
            engine_kwargs["poolclass"] = StaticPool
        else:
            engine_kwargs["poolclass"] = NullPool
    return create_engine(resolved, **engine_kwargs)


def _parse_timestamp(value: str | None) -> datetime.datetime:
    """Phân tích chuỗi thời gian từ CSV lịch sử cũ, trả về thời điểm hiện tại nếu không hợp lệ."""
    text = (value or "").strip()
    if not text:
        return datetime.datetime.now()
    for fmt in (TIMESTAMP_FMT, "%Y/%m/%d %H:%M:%S", "%d/%m/%Y %H:%M:%S"):
        try:
            return datetime.datetime.strptime(text, fmt)
        except ValueError:
            continue
    return datetime.datetime.now()


class DatabaseManager:
    """Lớp quản lý kết nối và thao tác nghiệp vụ cho `detection_history` và `exempt_vehicles`."""

    def __init__(self, database_url: str | None = None) -> None:
        self.database_url = resolve_database_url(database_url)
        self.engine = create_db_engine(self.database_url)
        self.session_factory: sessionmaker[Session] = sessionmaker(
            bind=self.engine,
            expire_on_commit=False,
        )

    def init_db(self) -> None:
        """Khởi tạo toàn bộ bảng CSDL nếu chưa tồn tại."""
        Base.metadata.create_all(self.engine)

    def dispose(self) -> None:
        """Đóng toàn bộ pool kết nối (hữu ích khi dọn dẹp SQLite trong kiểm thử)."""
        self.engine.dispose()

    # ------------------------------------------------------------------
    # Bảng exempt_vehicles
    # ------------------------------------------------------------------
    def upsert_exempt_vehicle(self, plate: str, note: str = "Xe miễn phạt") -> ExemptVehicle:
        """Thêm mới hoặc cập nhật ghi chú cho một biển số xe miễn phạt."""
        normalized = normalize_plate(plate)
        if not normalized:
            raise ValueError("Biển số xe miễn phạt không hợp lệ hoặc bị rỗng.")
        cleaned_raw = plate.strip().upper()
        cleaned_note = (note or "Xe miễn phạt").strip()

        with self.session_factory() as session:
            stmt = select(ExemptVehicle).where(ExemptVehicle.plate_number == normalized)
            existing = session.scalar(stmt)
            if existing is not None:
                existing.raw_plate = cleaned_raw
                existing.note = cleaned_note
                session.commit()
                session.refresh(existing)
                return existing

            record = ExemptVehicle(
                plate_number=normalized,
                raw_plate=cleaned_raw,
                note=cleaned_note,
            )
            session.add(record)
            session.commit()
            session.refresh(record)
            return record

    def seed_exempt_from_csv(self, csv_path: Path = EXEMPT_VEHICLES_CSV) -> int:
        """Nạp danh sách xe miễn phạt từ file CSV cũ vào bảng `exempt_vehicles` (idempotent)."""
        if not csv_path.is_file():
            return 0

        inserted = 0
        try:
            with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
                reader = csv.DictReader(handle)
                rows = list(reader)
        except OSError as exc:
            logger.warning("Không thể đọc file xe miễn phạt %s: %s", csv_path, exc)
            return 0

        with self.session_factory() as session:
            existing_plates = set(session.scalars(select(ExemptVehicle.plate_number)).all())
            for row in rows:
                raw_plate = (row.get("bien_so") or "").strip()
                normalized = normalize_plate(raw_plate)
                if not normalized or normalized in existing_plates:
                    continue
                note = (row.get("ghi_chu") or "Xe miễn phạt").strip()
                session.add(
                    ExemptVehicle(
                        plate_number=normalized,
                        raw_plate=raw_plate.upper(),
                        note=note,
                    )
                )
                existing_plates.add(normalized)
                inserted += 1
            if inserted:
                session.commit()
        return inserted

    def list_exempt_vehicles(self) -> dict[str, str]:
        """Trả về từ điển `{bien_so_chuan: ghi_chu}` tương thích với `load_exempt_vehicles()`."""
        with self.session_factory() as session:
            rows = session.scalars(select(ExemptVehicle).order_by(ExemptVehicle.id.asc())).all()
            return {row.plate_number: row.note for row in rows}

    def export_exempt_to_csv_text(self) -> str:
        """Xuất bảng `exempt_vehicles` ra chuỗi CSV đúng chuẩn header `bien_so,ghi_chu`."""
        buffer = io.StringIO()
        writer = csv.writer(buffer)
        writer.writerow(["bien_so", "ghi_chu"])
        with self.session_factory() as session:
            rows = session.scalars(select(ExemptVehicle).order_by(ExemptVehicle.id.asc())).all()
            for row in rows:
                writer.writerow([row.raw_plate, row.note])
        return buffer.getvalue()

    # ------------------------------------------------------------------
    # Bảng detection_history
    # ------------------------------------------------------------------
    def seed_history_from_csv(
        self,
        csv_path: Path = VIOLATION_HISTORY_CSV,
        only_if_empty: bool = True,
    ) -> int:
        """Nhập lịch sử cũ từ file CSV vào bảng `detection_history` để tránh mất dữ liệu nền."""
        if not csv_path.is_file() or csv_path.stat().st_size == 0:
            return 0

        with self.session_factory() as session:
            if only_if_empty:
                first_id = session.scalar(select(DetectionHistory.id).limit(1))
                if first_id is not None:
                    return 0

            try:
                with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
                    rows = list(csv.DictReader(handle))
            except OSError as exc:
                logger.warning("Không thể đọc file lịch sử CSV %s: %s", csv_path, exc)
                return 0

            inserted = 0
            for row in rows:
                if not row:
                    continue
                plate = (row.get("BienSo") or "").strip()
                action = (row.get("HanhDong") or "NHẬN DIỆN").strip()
                target = (row.get("DoiTuong") or "").strip()
                note = (row.get("GhiChu") or "").strip()
                if not any((plate, action, target, note)):
                    continue
                session.add(
                    DetectionHistory(
                        timestamp=_parse_timestamp(row.get("ThoiGian")),
                        plate_number=plate,
                        normalized_plate=normalize_plate(plate),
                        action=action,
                        target=target,
                        note=note,
                        confidence=1.0 if plate else 0.0,
                        clarity="Rõ" if plate else "Mờ",
                        vehicle_type="Không xác định",
                        source="csv_import",
                        needs_review=False,
                        review_status="auto",
                    )
                )
                inserted += 1
            if inserted:
                session.commit()
            return inserted

    def add_detection(
        self,
        plate: str,
        action: str,
        target: str,
        note: str = "",
        confidence: float = 0.0,
        clarity: str = "Rõ",
        vehicle_type: str = "Không xác định",
        source: str = "image",
        crop_filename: str | None = None,
        needs_review: bool = False,
        timestamp: datetime.datetime | None = None,
    ) -> DetectionHistory:
        """Thêm một bản ghi nhận diện mới vào bảng `detection_history`."""
        cleaned_plate = (plate or "").strip()
        record = DetectionHistory(
            timestamp=timestamp or datetime.datetime.now(),
            plate_number=cleaned_plate,
            normalized_plate=normalize_plate(cleaned_plate),
            action=(action or "NHẬN DIỆN").strip(),
            target=(target or "").strip(),
            note=(note or "").strip(),
            confidence=float(confidence),
            clarity=(clarity or "Rõ").strip(),
            vehicle_type=(vehicle_type or "Không xác định").strip(),
            source=(source or "image").strip(),
            crop_filename=crop_filename,
            needs_review=bool(needs_review),
            review_status="pending" if needs_review else "auto",
        )
        with self.session_factory() as session:
            session.add(record)
            session.commit()
            session.refresh(record)
            return record

    def get_detection_by_id(self, record_id: int) -> DetectionHistory | None:
        """Truy vấn một bản ghi lịch sử theo khóa chính `id`."""
        with self.session_factory() as session:
            return session.get(DetectionHistory, record_id)

    def list_history(
        self,
        limit: int | None = None,
        newest_first: bool = False,
    ) -> list[DetectionHistory]:
        """Liệt kê các bản ghi trong bảng `detection_history`."""
        order_cols = (
            (DetectionHistory.timestamp.desc(), DetectionHistory.id.desc())
            if newest_first
            else (DetectionHistory.timestamp.asc(), DetectionHistory.id.asc())
        )
        stmt = select(DetectionHistory).order_by(*order_cols)
        if limit is not None and limit > 0:
            stmt = stmt.limit(limit)
        with self.session_factory() as session:
            return list(session.scalars(stmt).all())

    def list_history_records(self, limit: int | None = None) -> list[dict[str, str]]:
        """Trả về lịch sử dạng dict 5 cột tương thích với `read_history_records()`."""
        return [item.to_legacy_record() for item in self.list_history(limit=limit)]

    # ------------------------------------------------------------------
    # Hàng đợi duyệt thủ công (Human-in-the-loop)
    # ------------------------------------------------------------------
    def list_review_queue(
        self,
        status: str = "pending",
        limit: int = 100,
    ) -> list[DetectionHistory]:
        """Lấy hàng đợi duyệt thủ công (`pending`, `approved`, `rejected`, hoặc `all`)."""
        stmt = select(DetectionHistory)
        normalized_status = (status or "pending").strip().lower()
        if normalized_status == "pending":
            stmt = stmt.where(DetectionHistory.needs_review.is_(True))
        elif normalized_status == "approved":
            stmt = stmt.where(DetectionHistory.review_status == "approved")
        elif normalized_status == "rejected":
            stmt = stmt.where(DetectionHistory.review_status == "rejected")
        elif normalized_status == "all":
            stmt = stmt.where(
                DetectionHistory.needs_review.is_(True)
                | DetectionHistory.review_status.in_(("approved", "rejected"))
            )
        else:
            stmt = stmt.where(DetectionHistory.needs_review.is_(True))

        stmt = stmt.order_by(DetectionHistory.timestamp.desc(), DetectionHistory.id.desc())
        if limit > 0:
            stmt = stmt.limit(limit)

        with self.session_factory() as session:
            return list(session.scalars(stmt).all())

    def reject_review_item(
        self,
        record_id: int,
        reason: str | None = None,
    ) -> DetectionHistory | None:
        """Đóng cờ `needs_review` với trạng thái `rejected` cho ca nhiễu / phát hiện nhầm."""
        with self.session_factory() as session:
            record = session.get(DetectionHistory, record_id)
            if record is None:
                return None

            record.needs_review = False
            record.review_status = "rejected"
            record.reviewed_at = datetime.datetime.now()
            if record.action == "CẦN DUYỆT THỦ CÔNG":
                record.action = "ĐÃ TỪ CHỐI DUYỆT"

            cleaned_reason = (reason or "").strip()
            suffix = f"Từ chối: {cleaned_reason}" if cleaned_reason else "Đã từ chối (không hợp lệ)"
            if suffix not in record.note:
                record.note = f"{record.note} | {suffix}" if record.note else suffix

            session.commit()
            session.refresh(record)
            return record

    def approve_review_item(
        self,
        record_id: int,
        approved_plate: str,
        note: str | None = None,
    ) -> DetectionHistory | None:
        """Cập nhật chuỗi biển chuẩn sau khi người dùng xác nhận và đóng cờ `needs_review`."""
        cleaned_plate = (approved_plate or "").strip().upper()
        normalized = normalize_plate(cleaned_plate)
        if not normalized:
            raise ValueError("Chuỗi biển số xác nhận không hợp lệ hoặc bị rỗng.")

        with self.session_factory() as session:
            record = session.get(DetectionHistory, record_id)
            if record is None:
                return None

            exempt_rows = session.scalars(select(ExemptVehicle)).all()
            exempt_db = {row.plate_number: row.note for row in exempt_rows}
            exempt_note = find_exempt_note(normalized, exempt_db)

            record.plate_number = cleaned_plate
            record.normalized_plate = normalized
            record.reviewed_plate = cleaned_plate
            record.needs_review = False
            record.review_status = "approved"
            record.clarity = "Rõ"
            record.reviewed_at = datetime.datetime.now()

            if record.action == "CẦN DUYỆT THỦ CÔNG":
                record.action = "ĐÃ DUYỆT THỦ CÔNG"

            if exempt_note:
                record.target = f"{record.vehicle_type} - {cleaned_plate} - {exempt_note}"
            elif "(Mờ)" in record.target or not record.target:
                record.target = f"{record.vehicle_type} - {cleaned_plate} - Đã duyệt thủ công"

            extra_note = (note or "").strip()
            if extra_note:
                suffix = f"Duyệt: {extra_note}"
                record.note = f"{record.note} | {suffix}" if record.note else suffix
            elif "Đã duyệt thủ công" not in record.note:
                suffix = "Đã duyệt thủ công"
                record.note = f"{record.note} | {suffix}" if record.note else suffix

            session.commit()
            session.refresh(record)
            return record

    # ------------------------------------------------------------------
    # Xuất báo cáo tương thích CSV & Excel (.xlsx)
    # ------------------------------------------------------------------
    def export_history_to_csv_text(self) -> str:
        """Xuất toàn bộ bảng `detection_history` ra chuỗi CSV đúng chuẩn 5 cột cũ."""
        buffer = io.StringIO()
        writer = csv.DictWriter(buffer, fieldnames=HISTORY_COLUMNS)
        writer.writeheader()
        for record in self.list_history_records():
            writer.writerow(record)
        return buffer.getvalue()

    def export_history_to_csv_file(self, csv_path: Path) -> Path:
        """Xuất toàn bộ bảng `detection_history` ra file CSV UTF-8."""
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        csv_path.write_text(self.export_history_to_csv_text(), encoding="utf-8-sig")
        return csv_path

    def export_history_to_excel_bytes(self) -> bytes:
        """Xuất toàn bộ bảng `detection_history` ra bytes file Excel `.xlsx` (sheet `LichSu`)."""
        import pandas as pd

        records = self.list_history_records()
        df = pd.DataFrame(records, columns=HISTORY_COLUMNS)
        output = io.BytesIO()
        with pd.ExcelWriter(output, engine="openpyxl") as writer:
            df.to_excel(writer, sheet_name="LichSu", index=False)
        return output.getvalue()
