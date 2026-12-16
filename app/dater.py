"""Event-based photo date grouping, lossless EXIF date writing, and Windows file-time updates."""

from __future__ import annotations

import ctypes
import os
import re
import sys
import threading
import time
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PyQt6.QtCore import QThread, pyqtSignal

from db import Database, DateItemRecord, ImageRecord
from matcher import _UnionFind

# Windows FILETIME epoch: Jan 1, 1601 UTC
_FILETIME_EPOCH = datetime(1601, 1, 1, tzinfo=timezone.utc)
_TICKS_PER_SECOND = 10_000_000


class _FILETIME(ctypes.Structure):
    _fields_ = [("dwLowDateTime", ctypes.c_uint32), ("dwHighDateTime", ctypes.c_uint32)]


def _filetime_to_int(ft: _FILETIME) -> int:
    return (int(ft.dwHighDateTime) << 32) | int(ft.dwLowDateTime)


def _int_to_filetime(val: int) -> _FILETIME:
    return _FILETIME(val & 0xFFFFFFFF, (val >> 32) & 0xFFFFFFFF)


def _datetime_to_filetime_int(dt: datetime) -> int:
    """Convert a naive local datetime to Windows FILETIME 100-ns UTC ticks (works for 1601–3000+)."""
    if dt.tzinfo is None:
        # Compute local UTC offset safely (even for pre-1970 dates where astimezone may fail on Win32)
        try:
            local_offset = datetime.now().astimezone().utcoffset()
        except Exception:
            local_offset = timezone.utc.utcoffset(None)
        dt_utc = dt.replace(tzinfo=timezone.utc) - (local_offset or timezone.utc.utcoffset(None))
    else:
        dt_utc = dt.astimezone(timezone.utc)
    delta = dt_utc - _FILETIME_EPOCH
    total_sec = delta.days * 86400 + delta.seconds
    return total_sec * _TICKS_PER_SECOND + delta.microseconds * 10


def get_file_times_raw(path: str) -> Tuple[int, int, int]:
    """Return raw (ctime, mtime, atime) as Windows FILETIME ints (or Unix ns on non-Windows)."""
    if sys.platform == "win32":
        kernel32 = ctypes.windll.kernel32
        GENERIC_READ = 0x80000000
        FILE_SHARE_READ = 0x00000001
        FILE_SHARE_WRITE = 0x00000002
        OPEN_EXISTING = 3
        FILE_ATTRIBUTE_NORMAL = 0x80
        INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value

        handle = kernel32.CreateFileW(
            str(path),
            GENERIC_READ,
            FILE_SHARE_READ | FILE_SHARE_WRITE,
            None,
            OPEN_EXISTING,
            FILE_ATTRIBUTE_NORMAL,
            None,
        )
        if handle == INVALID_HANDLE_VALUE:
            raise OSError(f"CreateFileW failed for {path}")
        try:
            ct, at, mt = _FILETIME(), _FILETIME(), _FILETIME()
            if not kernel32.GetFileTime(handle, ctypes.byref(ct), ctypes.byref(at), ctypes.byref(mt)):
                raise OSError(f"GetFileTime failed for {path}")
            return _filetime_to_int(ct), _filetime_to_int(mt), _filetime_to_int(at)
        finally:
            kernel32.CloseHandle(handle)

    st = os.stat(path)
    return int(st.st_ctime_ns), int(st.st_mtime_ns), int(st.st_atime_ns)


def set_file_times_raw(path: str, ctime_raw: int, mtime_raw: int, atime_raw: int) -> None:
    """Set raw (ctime, mtime, atime) using Windows SetFileTime (or os.utime on non-Windows)."""
    if sys.platform == "win32":
        kernel32 = ctypes.windll.kernel32
        FILE_WRITE_ATTRIBUTES = 0x0100
        FILE_SHARE_READ = 0x00000001
        FILE_SHARE_WRITE = 0x00000002
        OPEN_EXISTING = 3
        FILE_ATTRIBUTE_NORMAL = 0x80
        INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value

        handle = kernel32.CreateFileW(
            str(path),
            FILE_WRITE_ATTRIBUTES,
            FILE_SHARE_READ | FILE_SHARE_WRITE,
            None,
            OPEN_EXISTING,
            FILE_ATTRIBUTE_NORMAL,
            None,
        )
        if handle == INVALID_HANDLE_VALUE:
            raise OSError(f"CreateFileW (write attributes) failed for {path}")
        try:
            ct = _int_to_filetime(ctime_raw)
            at = _int_to_filetime(atime_raw)
            mt = _int_to_filetime(mtime_raw)
            if not kernel32.SetFileTime(handle, ctypes.byref(ct), ctypes.byref(at), ctypes.byref(mt)):
                raise OSError(f"SetFileTime failed for {path}")
        finally:
            kernel32.CloseHandle(handle)
        return

    os.utime(path, ns=(atime_raw, mtime_raw))


def set_file_created_and_modified(path: str, dt: datetime) -> None:
    """Set both Created and Modified timestamps of a file to dt."""
    if sys.platform == "win32":
        ft_val = _datetime_to_filetime_int(dt)
        _, _, prev_at = get_file_times_raw(path)
        set_file_times_raw(path, ft_val, ft_val, prev_at or ft_val)
    else:
        ts = dt.timestamp()
        os.utime(path, (ts, ts))


# ---------------------------------------------------------------------------
# Flexible date parsing & EXIF helpers
# ---------------------------------------------------------------------------

_EXIF_YEAR_RE = re.compile(r"^\s*(\d{4})[:\-/](\d{1,2})[:\-/](\d{1,2})")


def parse_exif_year(exif_date: str) -> Optional[int]:
    """Extract the 4-digit year from an EXIF date string, or None."""
    if not exif_date:
        return None
    m = _EXIF_YEAR_RE.match(exif_date.strip())
    if m:
        yr = int(m.group(1))
        if 1800 <= yr <= 2200:
            return yr
    m4 = re.match(r"^\s*(\d{4})\b", exif_date.strip())
    if m4:
        yr = int(m4.group(1))
        if 1800 <= yr <= 2200:
            return yr
    return None


def format_short_date(exif_date: str) -> str:
    """Normalize '1971:07:04 14:30:00' -> '1971-07-04' for display and grouping."""
    if not exif_date:
        return ""
    m = _EXIF_YEAR_RE.match(exif_date.strip())
    if m:
        return f"{int(m.group(1)):04d}-{int(m.group(2)):02d}-{int(m.group(3)):02d}"
    yr = parse_exif_year(exif_date)
    return f"{yr:04d}-01-01" if yr else exif_date.strip()


def parse_flexible_date(text: str) -> datetime:
    """Parse user-entered date strings into a datetime (defaulting partial dates to Jan 1 12:00).

    Supported formats:
        '1970s'               -> 1970-01-01 12:00:00
        '1974'                -> 1974-01-01 12:00:00
        '1974-06' / '1974/06' -> 1974-06-01 12:00:00
        '1974-06-15'          -> 1974-06-15 12:00:00
        '1974:06:15 14:30:00' -> 1974-06-15 14:30:00
    """
    s = text.strip()
    if not s:
        raise ValueError("Date cannot be empty.")

    # Decade: e.g. 1970s or 70s
    m_dec = re.fullmatch(r"(\d{4})s", s, re.IGNORECASE)
    if m_dec:
        year = int(m_dec.group(1))
        return datetime(year, 1, 1, 12, 0, 0)

    # Year only: e.g. 1974
    m_yr = re.fullmatch(r"(\d{4})", s)
    if m_yr:
        return datetime(int(m_yr.group(1)), 1, 1, 12, 0, 0)

    # Year-Month: e.g. 1974-06 or 1974/06
    m_ym = re.fullmatch(r"(\d{4})[:\-/](\d{1,2})", s)
    if m_ym:
        return datetime(int(m_ym.group(1)), int(m_ym.group(2)), 1, 12, 0, 0)

    # Year-Month-Day with optional HH:MM(:SS)
    m_ymd = re.fullmatch(
        r"(\d{4})[:\-/](\d{1,2})[:\-/](\d{1,2})(?:\s+(\d{1,2}):(\d{2})(?::(\d{2}))?)?",
        s,
    )
    if m_ymd:
        y, mo, d = int(m_ymd.group(1)), int(m_ymd.group(2)), int(m_ymd.group(3))
        hh = int(m_ymd.group(4)) if m_ymd.group(4) is not None else 12
        mm = int(m_ymd.group(5)) if m_ymd.group(5) is not None else 0
        ss = int(m_ymd.group(6)) if m_ymd.group(6) is not None else 0
        return datetime(y, mo, d, hh, mm, ss)

    raise ValueError(
        f"Unrecognized date format: '{text}'. Use e.g. '1970s', '1974', '1974-06', or '1974-06-15'."
    )


def format_exif_datetime(dt: datetime) -> str:
    return dt.strftime("%Y:%m:%d %H:%M:%S")


def is_record_undated(record: ImageRecord, bogus_year_min: int) -> bool:
    """Return True if the record has no EXIF date or its year is >= bogus_year_min."""
    yr = parse_exif_year(record.exif_date)
    if yr is None:
        return True
    return yr >= bogus_year_min


# ---------------------------------------------------------------------------
# Lossless EXIF writer (pyexiv2 -> piexif fallback)
# ---------------------------------------------------------------------------


def _write_exif_date_lossless(path: str, exif_str: str) -> Tuple[bool, str]:
    """Write EXIF DateTimeOriginal/Digitized/DateTime without re-encoding image pixels.

    If exif_str is empty, clears those EXIF tags (used during Undo if previously empty).
    """
    ext = os.path.splitext(path)[1].lower()
    exif_capable = {".jpg", ".jpeg", ".tif", ".tiff", ".webp", ".png"}
    if ext not in exif_capable:
        return False, f"Format {ext} does not support EXIF; updated file timestamps only."

    # 1. Try pyexiv2 (supports JPEG, TIFF, PNG, WebP losslessly)
    try:
        import pyexiv2  # type: ignore

        with pyexiv2.Image(path) as img:
            if exif_str:
                img.modify_exif(
                    {
                        "Exif.Photo.DateTimeOriginal": exif_str,
                        "Exif.Photo.DateTimeDigitized": exif_str,
                        "Exif.Image.DateTime": exif_str,
                    }
                )
            else:
                img.modify_exif(
                    {
                        "Exif.Photo.DateTimeOriginal": None,
                        "Exif.Photo.DateTimeDigitized": None,
                        "Exif.Image.DateTime": None,
                    }
                )
        return True, ""
    except ImportError:
        pass
    except Exception as exc:
        # Fall through to piexif for JPEGs if pyexiv2 fails on a specific file
        pyexiv2_err = str(exc)
    else:
        pyexiv2_err = ""

    # 2. Try piexif (pure-Python lossless EXIF injection for JPEG / WebP)
    if ext in (".jpg", ".jpeg", ".webp"):
        try:
            import piexif  # type: ignore

            try:
                exif_dict = piexif.load(path)
            except Exception:
                exif_dict = {"0th": {}, "Exif": {}, "GPS": {}, "1st": {}, "thumbnail": None}

            if exif_str:
                b_val = exif_str.encode("ascii")
                exif_dict["Exif"][piexif.ExifIFD.DateTimeOriginal] = b_val
                exif_dict["Exif"][piexif.ExifIFD.DateTimeDigitized] = b_val
                exif_dict["0th"][piexif.ImageIFD.DateTime] = b_val
            else:
                exif_dict["Exif"].pop(piexif.ExifIFD.DateTimeOriginal, None)
                exif_dict["Exif"].pop(piexif.ExifIFD.DateTimeDigitized, None)
                exif_dict["0th"].pop(piexif.ImageIFD.DateTime, None)

            exif_bytes = piexif.dump(exif_dict)
            piexif.insert(exif_bytes, path)
            return True, ""
        except ImportError:
            pass
        except Exception as exc:
            return False, f"EXIF write failed ({exc}); updated file timestamps only."

    detail = f" ({pyexiv2_err})" if pyexiv2_err else ""
    return False, f"Install piexif or pyexiv2 for EXIF writing on {ext}{detail}; updated file timestamps only."


# ---------------------------------------------------------------------------
# Batch Apply & Undo for Date Tagging
# ---------------------------------------------------------------------------


@dataclass
class DateApplyResult:
    batch_id: Optional[int]
    updated_count: int
    exif_written_count: int
    applied_exif_str: str
    warnings: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)


@dataclass
class DateUndoResult:
    success: bool
    restored_count: int
    message: str
    errors: List[str] = field(default_factory=list)


def apply_date_to_records(
    db: Database,
    records: Sequence[ImageRecord],
    target_dt: datetime,
    label: str = "",
) -> DateApplyResult:
    """Losslessly write EXIF Date Taken + Windows Created & Modified dates to selected records."""
    exif_str = format_exif_datetime(target_dt)
    now_iso = datetime.now().isoformat(timespec="seconds")

    items: List[DateItemRecord] = []
    warnings: List[str] = []
    errors: List[str] = []
    updated = 0
    exif_ok_count = 0

    for rec in records:
        path = rec.path
        if not os.path.isfile(path):
            errors.append(f"File not found: {path}")
            continue
        try:
            prev_ct, prev_mt, prev_at = get_file_times_raw(path)
            prev_size = os.path.getsize(path)
            prev_exif = rec.exif_date or ""

            exif_ok, warn = _write_exif_date_lossless(path, exif_str)
            if exif_ok:
                exif_ok_count += 1
            elif warn:
                warnings.append(f"{rec.filename}: {warn}")

            # Always set Created + Modified AFTER EXIF write so EXIF save doesn't clobber mtime
            set_file_created_and_modified(path, target_dt)

            new_st = os.stat(path)
            rec.exif_date = exif_str
            rec.file_size = int(new_st.st_size)
            rec.mtime = float(new_st.st_mtime)
            db.update_image_date_cache(path, exif_str, rec.file_size, rec.mtime)

            items.append(
                DateItemRecord(
                    path=path,
                    prev_exif_date=prev_exif,
                    new_exif_date=exif_str,
                    prev_ctime_ft=prev_ct,
                    prev_mtime_ft=prev_mt,
                    prev_atime_ft=prev_at,
                    prev_file_size=prev_size,
                )
            )
            updated += 1
        except Exception as exc:
            errors.append(f"{rec.filename}: {type(exc).__name__}: {exc}")

    batch_id = None
    if items:
        batch_id = db.record_date_batch(
            timestamp=now_iso,
            applied_date_label=label or exif_str,
            items=items,
        )

    return DateApplyResult(
        batch_id=batch_id,
        updated_count=updated,
        exif_written_count=exif_ok_count,
        applied_exif_str=exif_str,
        warnings=warnings,
        errors=errors,
    )


def undo_last_date_batch(db: Database) -> DateUndoResult:
    """Restore previous EXIF date and Created/Modified timestamps for the last date batch."""
    batch = db.get_last_undoable_date_batch()
    if batch is None:
        return DateUndoResult(
            success=False,
            restored_count=0,
            message="No previous date change available to undo.",
        )

    restored = 0
    errors: List[str] = []
    for item in reversed(batch.items):
        if not os.path.isfile(item.path):
            errors.append(f"File missing: {item.path}")
            continue
        try:
            _write_exif_date_lossless(item.path, item.prev_exif_date)
            if item.prev_ctime_ft or item.prev_mtime_ft:
                set_file_times_raw(
                    item.path,
                    item.prev_ctime_ft,
                    item.prev_mtime_ft,
                    item.prev_atime_ft or item.prev_mtime_ft,
                )
            st = os.stat(item.path)
            db.update_image_date_cache(
                item.path, item.prev_exif_date, int(st.st_size), float(st.st_mtime)
            )
            restored += 1
        except Exception as exc:
            errors.append(f"{os.path.basename(item.path)}: {exc}")

    if restored > 0 or not errors:
        db.mark_date_batch_undone(batch.id)

    msg = (
        f"Undid Date Batch #{batch.id} ({batch.applied_date_label}): "
        f"restored {restored} file(s)."
    )
    if errors:
        msg += f" ({len(errors)} error(s))"
    return DateUndoResult(
        success=(len(errors) == 0),
        restored_count=restored,
        message=msg,
        errors=errors,
    )


# ---------------------------------------------------------------------------
# Event / Date-Propagation Clustering
# ---------------------------------------------------------------------------


@dataclass
class DateCandidate:
    record: ImageRecord
    needs_date: bool
    selected: bool
    short_date: str = ""
    year_str: str = ""
    is_date_outlier: bool = False

    @property
    def path(self) -> str:
        return self.record.path

    @property
    def filename(self) -> str:
        return self.record.filename


@dataclass
class DateGroup:
    """A cluster of visually related photos (same event/roll) for batch or neighbor dating."""

    group_id: int
    members: List[DateCandidate] = field(default_factory=list)
    suggested_dates: List[Tuple[str, int]] = field(default_factory=list)  # (YYYY-MM-DD, count)
    year_counts: List[Tuple[str, int]] = field(default_factory=list)  # (YYYY, count)
    done: bool = False

    @property
    def undated_count(self) -> int:
        return sum(1 for m in self.members if m.needs_date)

    @property
    def dated_count(self) -> int:
        return sum(1 for m in self.members if not m.needs_date)

    @property
    def outlier_count(self) -> int:
        return sum(1 for m in self.members if m.is_date_outlier)

    @property
    def has_suggestion(self) -> bool:
        return len(self.suggested_dates) > 0

    @property
    def has_date_conflict(self) -> bool:
        return len(self.year_counts) > 1 or len(self.suggested_dates) > 1

    @property
    def dominant_year(self) -> str:
        return self.year_counts[0][0] if self.year_counts else ""

    @property
    def display_title(self) -> str:
        if len(self.year_counts) > 1:
            yr_summary = " vs ".join(f"{yr} ({cnt})" for yr, cnt in self.year_counts[:3])
            extra = f", {self.undated_count} undated" if self.undated_count else ""
            return f"Event {self.group_id} ({len(self.members)} photos{extra}) — {yr_summary}"
        if len(self.suggested_dates) > 1:
            d_summary = " vs ".join(f"{d} ({cnt})" for d, cnt in self.suggested_dates[:2])
            extra = f", {self.undated_count} undated" if self.undated_count else ""
            return f"Event {self.group_id} ({len(self.members)} photos{extra}) — {d_summary}"
        top = self.suggested_dates[0][0] if self.suggested_dates else "No date yet"
        return (
            f"Event {self.group_id} ({len(self.members)} photos, {self.undated_count} undated) "
            f"— {top}"
        )


def recompute_group_date_stats(grp: DateGroup) -> None:
    """Recompute suggested_dates, year_counts, and is_date_outlier flags for a DateGroup."""
    date_counter: Counter = Counter()
    year_counter: Counter = Counter()

    for m in grp.members:
        if not m.needs_date and m.short_date:
            date_counter[m.short_date] += 1
            m.year_str = m.short_date[:4]
            year_counter[m.year_str] += 1
        else:
            m.year_str = ""

    grp.suggested_dates = date_counter.most_common(6)
    grp.year_counts = year_counter.most_common(6)

    dom_year = grp.year_counts[0][0] if grp.year_counts else ""
    dom_date = grp.suggested_dates[0][0] if grp.suggested_dates else ""
    multi_years = len(grp.year_counts) > 1
    multi_dates = len(grp.suggested_dates) > 1

    for m in grp.members:
        if m.needs_date or not m.short_date:
            m.is_date_outlier = False
        elif multi_years:
            m.is_date_outlier = m.year_str != dom_year
        elif multi_dates:
            m.is_date_outlier = m.short_date != dom_date
        else:
            m.is_date_outlier = False


def build_date_clusters(
    records: Sequence[ImageRecord],
    threshold: float = 0.76,
    bogus_year_min: int = 2026,
    mixed_only: bool = False,
    include_all_dated: bool = False,
    block_size: int = 1024,
    cancel_event: Optional[threading.Event] = None,
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
) -> Tuple[List[DateGroup], Dict[str, int]]:
    """Cluster visually related photos for date propagation and batch event dating.

    Returns (groups, diagnostics_dict) so the UI can always explain why 0 groups were returned.
    """
    valid = [r for r in records if r.embedding is not None]
    n = len(valid)
    stats = {
        "total_images": n,
        "total_undated": sum(1 for r in valid if is_record_undated(r, bogus_year_min)),
        "raw_clusters": 0,
        "skipped_all_dated": 0,
        "skipped_no_suggestion": 0,
    }
    if n < 2:
        return [], stats

    first_emb = valid[0].embedding
    rot_mode = first_emb.ndim == 2
    dim = first_emb.shape[-1]

    if not rot_mode:
        mat = np.stack([r.embedding.astype(np.float32) for r in valid], axis=0)
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        mat = mat / norms
    else:
        mat4 = np.stack([r.embedding.astype(np.float32) for r in valid], axis=0)
        norms = np.linalg.norm(mat4, axis=2, keepdims=True)
        norms[norms == 0] = 1.0
        mat4 = mat4 / norms
        mat0 = mat4[:, 0, :]
        mat_flat = mat4.reshape((n * 4, dim))

    uf = _UnionFind(n)
    for i0 in range(0, n, block_size):
        if cancel_event and cancel_event.is_set():
            return [], stats
        i1 = min(n, i0 + block_size)
        if progress_cb:
            progress_cb(i0, n, f"Grouping events {i0 + 1}–{i1} of {n}...")

        if not rot_mode:
            sims = mat[i0:i1] @ mat[i0:].T
        else:
            tail_flat = mat_flat[i0 * 4 :]
            raw = mat0[i0:i1] @ tail_flat.T
            sims = raw.reshape((i1 - i0, n - i0, 4)).max(axis=2)

        rows_idx, cols_idx = np.where(sims >= threshold)
        for r_local, c_local in zip(rows_idx.tolist(), cols_idx.tolist()):
            gi = i0 + r_local
            gj = i0 + c_local
            if gj > gi:
                uf.union(gi, gj)

    components: Dict[int, List[int]] = {}
    for idx in range(n):
        components.setdefault(uf.find(idx), []).append(idx)

    raw_groups: List[DateGroup] = []
    for member_indices in components.values():
        if len(member_indices) < 2:
            continue
        stats["raw_clusters"] += 1
        members: List[DateCandidate] = []
        for idx in member_indices:
            rec = valid[idx]
            undated = is_record_undated(rec, bogus_year_min)
            s_date = "" if undated else format_short_date(rec.exif_date)
            members.append(
                DateCandidate(
                    record=rec,
                    needs_date=undated,
                    selected=undated,
                    short_date=s_date,
                    year_str=s_date[:4] if s_date else "",
                )
            )

        grp = DateGroup(group_id=0, members=members)
        recompute_group_date_stats(grp)

        # Pre-select date outliers too so fixing e.g. 2 '1984' outliers in a '1986' event is 1 click
        for m in grp.members:
            if m.is_date_outlier:
                m.selected = True

        undated_n = grp.undated_count
        has_conflict = grp.has_date_conflict
        if undated_n == 0 and not has_conflict and not include_all_dated:
            stats["skipped_all_dated"] += 1
            continue
        if mixed_only and not grp.suggested_dates:
            stats["skipped_no_suggestion"] += 1
            continue

        # Sort: undated first, then date outliers, then majority-dated photos
        grp.members.sort(
            key=lambda m: (
                0 if m.needs_date else (1 if m.is_date_outlier else 2),
                m.short_date,
                m.filename.lower(),
            )
        )
        raw_groups.append(grp)

    # Sort groups: date conflicts & suggested dates first, then largest undated/outlier count
    raw_groups.sort(
        key=lambda g: (
            1 if g.has_date_conflict else 0,
            1 if g.has_suggestion else 0,
            g.undated_count + g.outlier_count,
            len(g.members),
        ),
        reverse=True,
    )
    for gid, grp in enumerate(raw_groups, start=1):
        grp.group_id = gid

    return raw_groups, stats


class DateClusterWorker(QThread):
    """Background worker that builds event/date-propagation clusters from SQLite embeddings."""

    progress = pyqtSignal(int, int, str)
    log_message = pyqtSignal(str)
    finished_date_clustering = pyqtSignal(list, str)  # List[DateGroup], summary

    def __init__(
        self,
        db: Database,
        root_folders: Sequence[str],
        model_key: str,
        rot_invariant: bool,
        threshold: float,
        bogus_year_min: int,
        mixed_only: bool,
        include_all_dated: bool = False,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.db = db
        self.root_folders = list(root_folders)
        self.model_key = model_key
        self.rot_invariant = rot_invariant
        self.threshold = threshold
        self.bogus_year_min = bogus_year_min
        self.mixed_only = mixed_only
        self.include_all_dated = include_all_dated
        self._cancel_event = threading.Event()

    def cancel(self) -> None:
        self._cancel_event.set()

    def run(self) -> None:
        t0 = time.time()
        try:
            self.progress.emit(0, 100, "Loading cached embeddings for dating...")
            records = self.db.get_valid_images(
                self.root_folders,
                self.model_key,
                self.rot_invariant,
                verify_exists=True,
            )
            if self._cancel_event.is_set():
                self.finished_date_clustering.emit([], "Date grouping cancelled.")
                return
            if len(records) < 2:
                msg = (
                    f"Found {len(records)} cached image(s) for {self.model_key}. "
                    "Click 'Scan & Find Duplicates' on the top bar first."
                )
                self.log_message.emit(msg)
                self.finished_date_clustering.emit([], msg)
                return

            groups, diag = build_date_clusters(
                records=records,
                threshold=self.threshold,
                bogus_year_min=self.bogus_year_min,
                mixed_only=self.mixed_only,
                include_all_dated=self.include_all_dated,
                cancel_event=self._cancel_event,
                progress_cb=lambda d, tot, lbl: self.progress.emit(d, tot, lbl),
            )
            if self._cancel_event.is_set():
                self.finished_date_clustering.emit([], "Date grouping cancelled.")
                return

            elapsed = time.time() - t0
            if groups:
                with_sugg = sum(1 for g in groups if g.has_suggestion)
                total_undated = sum(g.undated_count for g in groups)
                msg = (
                    f"Built {len(groups)} event group(s) ({with_sugg} with date suggestions, "
                    f"{total_undated} undated photo(s)) from {diag['total_images']} images ({elapsed:.2f}s)."
                )
            else:
                if diag["raw_clusters"] == 0:
                    msg = (
                        f"Scanned {diag['total_images']} photos, but no visual event clusters formed "
                        f"at similarity {self.threshold:.2f}. Try 'Loose (0.70)' or 'Very Loose (0.64)'."
                    )
                elif diag["skipped_all_dated"] > 0 and diag["total_undated"] == 0:
                    msg = (
                        f"Found {diag['raw_clusters']} event cluster(s), but 0 of {diag['total_images']} photos "
                        f"were flagged undated (year ≥ {self.bogus_year_min}). "
                        "Lower 'Undated if year ≥' or switch Grouping to 'All Visual Events (Include Already Dated)'."
                    )
                else:
                    msg = (
                        f"Found {diag['raw_clusters']} visual cluster(s) ({diag['total_undated']} undated photos), "
                        f"but 0 matched the current Grouping filter. Try switching Grouping to 'All Event Groups'."
                    )
            self.log_message.emit(msg)
            self.finished_date_clustering.emit(groups, msg)
        except Exception as exc:
            err = f"Date grouping failed: {type(exc).__name__}: {exc}"
            self.log_message.emit(err)
            self.finished_date_clustering.emit([], err)
