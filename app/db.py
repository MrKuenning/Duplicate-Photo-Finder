"""SQLite caching and action-history database for Photo Duplicate Finder."""

from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


def normalize_path(path: str | os.PathLike) -> str:
    """Return a canonical normalized absolute path string."""
    return os.path.normcase(os.path.normpath(os.path.abspath(os.fspath(path))))


@dataclass
class ImageRecord:
    """Metadata, quality metrics, and CLIP embedding for one indexed image."""

    path: str
    root_folder: str
    file_size: int
    mtime: float
    width: int = 0
    height: int = 0
    megapixels: float = 0.0
    format: str = ""
    exif_date: str = ""
    sharpness: float = 0.0
    mean_luminance: float = 0.0
    shadow_clip_pct: float = 0.0
    highlight_clip_pct: float = 0.0
    exposure_warning: str = ""
    blur_warning: bool = False
    model_name: str = ""
    rot_invariant: bool = False
    embedding: Optional[np.ndarray] = field(default=None, repr=False)
    status: str = "ok"
    error_message: str = ""
    indexed_at: float = 0.0
    id: Optional[int] = None

    @property
    def filename(self) -> str:
        return os.path.basename(self.path)

    @property
    def has_warning(self) -> bool:
        return bool(self.exposure_warning or self.blur_warning)


@dataclass
class ActionItemRecord:
    """Single file decision recorded in an action batch."""

    src_path: str
    dst_path: str
    action: str  # "removed" | "kept"
    group_id: int
    similarity: float
    kept_paths: List[str] = field(default_factory=list)
    file_size: int = 0


@dataclass
class ActionBatchRecord:
    """A batch of file operations that can be audited and undone."""

    id: int
    timestamp: str
    action_type: str  # "quarantine" | "trash"
    quarantine_root: str
    undone: bool
    log_file: str
    items: List[ActionItemRecord] = field(default_factory=list)


@dataclass
class DateItemRecord:
    """Single file date-write operation for Undo."""

    path: str
    prev_exif_date: str
    new_exif_date: str
    prev_ctime_ft: int  # Windows FILETIME 100-ns ticks (or Unix ns on non-Windows)
    prev_mtime_ft: int
    prev_atime_ft: int
    prev_file_size: int = 0


@dataclass
class DateBatchRecord:
    """A batch of applied date changes that can be undone."""

    id: int
    timestamp: str
    applied_date_label: str
    undone: bool
    items: List[DateItemRecord] = field(default_factory=list)


class Database:
    """Thread-safe SQLite store for image metadata, embeddings, and audit logs."""

    SCHEMA_SQL = """
    CREATE TABLE IF NOT EXISTS images (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        path TEXT UNIQUE NOT NULL,
        norm_path TEXT UNIQUE NOT NULL,
        root_folder TEXT NOT NULL,
        norm_root TEXT NOT NULL,
        file_size INTEGER NOT NULL,
        mtime REAL NOT NULL,
        width INTEGER DEFAULT 0,
        height INTEGER DEFAULT 0,
        megapixels REAL DEFAULT 0.0,
        format TEXT DEFAULT '',
        exif_date TEXT DEFAULT '',
        sharpness REAL DEFAULT 0.0,
        mean_luminance REAL DEFAULT 0.0,
        shadow_clip_pct REAL DEFAULT 0.0,
        highlight_clip_pct REAL DEFAULT 0.0,
        exposure_warning TEXT DEFAULT '',
        blur_warning INTEGER DEFAULT 0,
        model_name TEXT NOT NULL DEFAULT '',
        rot_invariant INTEGER NOT NULL DEFAULT 0,
        embedding_dim INTEGER NOT NULL DEFAULT 0,
        embedding_count INTEGER NOT NULL DEFAULT 1,
        embedding BLOB,
        status TEXT NOT NULL DEFAULT 'ok',
        error_message TEXT DEFAULT '',
        indexed_at REAL NOT NULL
    );

    CREATE INDEX IF NOT EXISTS idx_images_root_model
        ON images (norm_root, model_name, rot_invariant, status);

    CREATE INDEX IF NOT EXISTS idx_images_norm_path
        ON images (norm_path);

    CREATE TABLE IF NOT EXISTS action_batches (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        timestamp TEXT NOT NULL,
        action_type TEXT NOT NULL,
        quarantine_root TEXT DEFAULT '',
        undone INTEGER NOT NULL DEFAULT 0,
        log_file TEXT DEFAULT ''
    );

    CREATE TABLE IF NOT EXISTS action_items (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        batch_id INTEGER NOT NULL REFERENCES action_batches(id) ON DELETE CASCADE,
        group_id INTEGER NOT NULL DEFAULT 0,
        src_path TEXT NOT NULL,
        dst_path TEXT DEFAULT '',
        action TEXT NOT NULL,
        similarity REAL DEFAULT 0.0,
        kept_paths_json TEXT DEFAULT '[]',
        file_size INTEGER DEFAULT 0
    );

    CREATE INDEX IF NOT EXISTS idx_action_items_batch
        ON action_items (batch_id);

    CREATE TABLE IF NOT EXISTS date_batches (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        timestamp TEXT NOT NULL,
        applied_date_label TEXT NOT NULL,
        undone INTEGER NOT NULL DEFAULT 0
    );

    CREATE TABLE IF NOT EXISTS date_items (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        batch_id INTEGER NOT NULL REFERENCES date_batches(id) ON DELETE CASCADE,
        path TEXT NOT NULL,
        prev_exif_date TEXT DEFAULT '',
        new_exif_date TEXT DEFAULT '',
        prev_ctime_ft INTEGER DEFAULT 0,
        prev_mtime_ft INTEGER DEFAULT 0,
        prev_atime_ft INTEGER DEFAULT 0,
        prev_file_size INTEGER DEFAULT 0
    );

    CREATE INDEX IF NOT EXISTS idx_date_items_batch
        ON date_items (batch_id);
    """

    def __init__(self, db_path: str | os.PathLike) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(
            str(self.db_path),
            check_same_thread=False,
            timeout=30.0,
        )
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.execute("PRAGMA foreign_keys=ON;")
            self._conn.executescript(self.SCHEMA_SQL)
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    @staticmethod
    def _serialize_embedding(emb: Optional[np.ndarray]) -> Tuple[Optional[bytes], int, int]:
        if emb is None:
            return None, 0, 0
        arr = np.ascontiguousarray(emb, dtype=np.float32)
        if arr.ndim == 1:
            return arr.tobytes(), int(arr.shape[0]), 1
        if arr.ndim == 2:
            return arr.tobytes(), int(arr.shape[1]), int(arr.shape[0])
        raise ValueError(f"Unsupported embedding shape: {arr.shape}")

    @staticmethod
    def _deserialize_embedding(
        blob: Optional[bytes], dim: int, count: int
    ) -> Optional[np.ndarray]:
        if not blob or dim <= 0 or count <= 0:
            return None
        arr = np.frombuffer(blob, dtype=np.float32)
        if count == 1:
            return arr.reshape((dim,)).copy()
        return arr.reshape((count, dim)).copy()

    def _row_to_image(self, row: sqlite3.Row) -> ImageRecord:
        emb = self._deserialize_embedding(
            row["embedding"], row["embedding_dim"], row["embedding_count"]
        )
        return ImageRecord(
            id=row["id"],
            path=row["path"],
            root_folder=row["root_folder"],
            file_size=row["file_size"],
            mtime=row["mtime"],
            width=row["width"],
            height=row["height"],
            megapixels=row["megapixels"],
            format=row["format"] or "",
            exif_date=row["exif_date"] or "",
            sharpness=row["sharpness"],
            mean_luminance=row["mean_luminance"],
            shadow_clip_pct=row["shadow_clip_pct"],
            highlight_clip_pct=row["highlight_clip_pct"],
            exposure_warning=row["exposure_warning"] or "",
            blur_warning=bool(row["blur_warning"]),
            model_name=row["model_name"] or "",
            rot_invariant=bool(row["rot_invariant"]),
            embedding=emb,
            status=row["status"],
            error_message=row["error_message"] or "",
            indexed_at=row["indexed_at"],
        )

    def get_cached_index_map(
        self,
        root_folders: Sequence[str],
        model_name: str,
        rot_invariant: bool,
    ) -> Dict[str, Tuple[int, float, str]]:
        """Return {norm_path: (file_size, mtime, status)} for already-indexed files."""
        if not root_folders:
            return {}
        norm_roots = [normalize_path(r) for r in root_folders]
        placeholders = ",".join("?" for _ in norm_roots)
        sql = f"""
            SELECT norm_path, file_size, mtime, status
            FROM images
            WHERE norm_root IN ({placeholders})
              AND model_name = ?
              AND rot_invariant = ?
        """
        params = [*norm_roots, model_name, int(rot_invariant)]
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
        return {
            row["norm_path"]: (int(row["file_size"]), float(row["mtime"]), str(row["status"]))
            for row in rows
        }

    def upsert_images_batch(self, records: Sequence[ImageRecord]) -> None:
        """Insert or update a batch of ImageRecord entries atomically."""
        if not records:
            return
        sql = """
            INSERT INTO images (
                path, norm_path, root_folder, norm_root,
                file_size, mtime, width, height, megapixels,
                format, exif_date, sharpness, mean_luminance,
                shadow_clip_pct, highlight_clip_pct, exposure_warning,
                blur_warning, model_name, rot_invariant,
                embedding_dim, embedding_count, embedding,
                status, error_message, indexed_at
            ) VALUES (
                ?, ?, ?, ?,
                ?, ?, ?, ?, ?,
                ?, ?, ?, ?,
                ?, ?, ?,
                ?, ?, ?,
                ?, ?, ?,
                ?, ?, ?
            )
            ON CONFLICT(norm_path) DO UPDATE SET
                path = excluded.path,
                root_folder = excluded.root_folder,
                norm_root = excluded.norm_root,
                file_size = excluded.file_size,
                mtime = excluded.mtime,
                width = excluded.width,
                height = excluded.height,
                megapixels = excluded.megapixels,
                format = excluded.format,
                exif_date = excluded.exif_date,
                sharpness = excluded.sharpness,
                mean_luminance = excluded.mean_luminance,
                shadow_clip_pct = excluded.shadow_clip_pct,
                highlight_clip_pct = excluded.highlight_clip_pct,
                exposure_warning = excluded.exposure_warning,
                blur_warning = excluded.blur_warning,
                model_name = excluded.model_name,
                rot_invariant = excluded.rot_invariant,
                embedding_dim = excluded.embedding_dim,
                embedding_count = excluded.embedding_count,
                embedding = excluded.embedding,
                status = excluded.status,
                error_message = excluded.error_message,
                indexed_at = excluded.indexed_at
        """
        now = time.time()
        payload = []
        for rec in records:
            blob, dim, count = self._serialize_embedding(rec.embedding)
            payload.append(
                (
                    os.path.abspath(rec.path),
                    normalize_path(rec.path),
                    os.path.abspath(rec.root_folder),
                    normalize_path(rec.root_folder),
                    int(rec.file_size),
                    float(rec.mtime),
                    int(rec.width),
                    int(rec.height),
                    float(rec.megapixels),
                    rec.format,
                    rec.exif_date,
                    float(rec.sharpness),
                    float(rec.mean_luminance),
                    float(rec.shadow_clip_pct),
                    float(rec.highlight_clip_pct),
                    rec.exposure_warning,
                    int(rec.blur_warning),
                    rec.model_name,
                    int(rec.rot_invariant),
                    dim,
                    count,
                    blob,
                    rec.status,
                    rec.error_message,
                    rec.indexed_at or now,
                )
            )
        with self._lock:
            self._conn.executemany(sql, payload)
            self._conn.commit()

    def get_valid_images(
        self,
        root_folders: Sequence[str],
        model_name: str,
        rot_invariant: bool,
        verify_exists: bool = True,
    ) -> List[ImageRecord]:
        """Load all successfully indexed images with embeddings for the given roots."""
        if not root_folders:
            return []
        norm_roots = [normalize_path(r) for r in root_folders]
        placeholders = ",".join("?" for _ in norm_roots)
        sql = f"""
            SELECT * FROM images
            WHERE norm_root IN ({placeholders})
              AND model_name = ?
              AND rot_invariant = ?
              AND status = 'ok'
              AND embedding IS NOT NULL
            ORDER BY path ASC
        """
        params = [*norm_roots, model_name, int(rot_invariant)]
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
        results: List[ImageRecord] = []
        for row in rows:
            rec = self._row_to_image(row)
            if verify_exists and not os.path.isfile(rec.path):
                continue
            if rec.embedding is not None:
                results.append(rec)
        return results

    def get_error_images(self, root_folders: Sequence[str]) -> List[ImageRecord]:
        """Return records of corrupted/unreadable files encountered during scans."""
        if not root_folders:
            return []
        norm_roots = [normalize_path(r) for r in root_folders]
        placeholders = ",".join("?" for _ in norm_roots)
        sql = f"""
            SELECT * FROM images
            WHERE norm_root IN ({placeholders})
              AND status != 'ok'
            ORDER BY path ASC
        """
        with self._lock:
            rows = self._conn.execute(sql, norm_roots).fetchall()
        return [self._row_to_image(r) for r in rows]

    def remove_paths(self, paths: Iterable[str]) -> int:
        """Delete records for moved/removed files from the cache."""
        norm_paths = [normalize_path(p) for p in paths]
        if not norm_paths:
            return 0
        placeholders = ",".join("?" for _ in norm_paths)
        sql = f"DELETE FROM images WHERE norm_path IN ({placeholders})"
        with self._lock:
            cur = self._conn.execute(sql, norm_paths)
            self._conn.commit()
            return cur.rowcount

    def prune_missing_files(self, root_folders: Sequence[str]) -> int:
        """Remove database entries whose files no longer exist on disk."""
        if not root_folders:
            return 0
        norm_roots = [normalize_path(r) for r in root_folders]
        placeholders = ",".join("?" for _ in norm_roots)
        sql = f"SELECT id, path FROM images WHERE norm_root IN ({placeholders})"
        with self._lock:
            rows = self._conn.execute(sql, norm_roots).fetchall()
            missing_ids = [row["id"] for row in rows if not os.path.isfile(row["path"])]
            if not missing_ids:
                return 0
            del_placeholders = ",".join("?" for _ in missing_ids)
            cur = self._conn.execute(
                f"DELETE FROM images WHERE id IN ({del_placeholders})",
                missing_ids,
            )
            self._conn.commit()
            return cur.rowcount

    def record_action_batch(
        self,
        timestamp: str,
        action_type: str,
        quarantine_root: str,
        log_file: str,
        items: Sequence[ActionItemRecord],
    ) -> int:
        """Persist an applied batch of file decisions for auditing and Undo."""
        with self._lock:
            cur = self._conn.execute(
                """
                INSERT INTO action_batches (timestamp, action_type, quarantine_root, undone, log_file)
                VALUES (?, ?, ?, 0, ?)
                """,
                (timestamp, action_type, quarantine_root, log_file),
            )
            batch_id = int(cur.lastrowid)
            item_rows = [
                (
                    batch_id,
                    int(item.group_id),
                    item.src_path,
                    item.dst_path,
                    item.action,
                    float(item.similarity),
                    json.dumps(item.kept_paths),
                    int(item.file_size),
                )
                for item in items
            ]
            self._conn.executemany(
                """
                INSERT INTO action_items (
                    batch_id, group_id, src_path, dst_path, action,
                    similarity, kept_paths_json, file_size
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                item_rows,
            )
            self._conn.commit()
            return batch_id

    def get_last_undoable_batch(self) -> Optional[ActionBatchRecord]:
        """Return the most recent non-undone action batch (with its items)."""
        with self._lock:
            row = self._conn.execute(
                """
                SELECT * FROM action_batches
                WHERE undone = 0
                ORDER BY id DESC
                LIMIT 1
                """
            ).fetchone()
            if row is None:
                return None
            item_rows = self._conn.execute(
                "SELECT * FROM action_items WHERE batch_id = ? ORDER BY id ASC",
                (row["id"],),
            ).fetchall()
        items = [
            ActionItemRecord(
                src_path=r["src_path"],
                dst_path=r["dst_path"] or "",
                action=r["action"],
                group_id=r["group_id"],
                similarity=r["similarity"],
                kept_paths=json.loads(r["kept_paths_json"] or "[]"),
                file_size=r["file_size"],
            )
            for r in item_rows
        ]
        return ActionBatchRecord(
            id=row["id"],
            timestamp=row["timestamp"],
            action_type=row["action_type"],
            quarantine_root=row["quarantine_root"] or "",
            undone=bool(row["undone"]),
            log_file=row["log_file"] or "",
            items=items,
        )

    def mark_batch_undone(self, batch_id: int) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE action_batches SET undone = 1 WHERE id = ?",
                (batch_id,),
            )
            self._conn.commit()

    def get_all_action_batches(self) -> List[ActionBatchRecord]:
        """Return all recorded action batches for audit export."""
        with self._lock:
            batches = self._conn.execute(
                "SELECT * FROM action_batches ORDER BY id DESC"
            ).fetchall()
            result: List[ActionBatchRecord] = []
            for row in batches:
                item_rows = self._conn.execute(
                    "SELECT * FROM action_items WHERE batch_id = ? ORDER BY id ASC",
                    (row["id"],),
                ).fetchall()
                items = [
                    ActionItemRecord(
                        src_path=r["src_path"],
                        dst_path=r["dst_path"] or "",
                        action=r["action"],
                        group_id=r["group_id"],
                        similarity=r["similarity"],
                        kept_paths=json.loads(r["kept_paths_json"] or "[]"),
                        file_size=r["file_size"],
                    )
                    for r in item_rows
                ]
                result.append(
                    ActionBatchRecord(
                        id=row["id"],
                        timestamp=row["timestamp"],
                        action_type=row["action_type"],
                        quarantine_root=row["quarantine_root"] or "",
                        undone=bool(row["undone"]),
                        log_file=row["log_file"] or "",
                        items=items,
                    )
                )
            return result

    # ------------------------------------------------------------------
    # Date-tagging cache updates & Undo history
    # ------------------------------------------------------------------

    def update_image_date_cache(
        self,
        path: str,
        exif_date: str,
        file_size: int,
        mtime: float,
    ) -> None:
        """Keep SQLite cache in sync after writing EXIF/timestamps so re-scans skip the file."""
        with self._lock:
            self._conn.execute(
                """
                UPDATE images
                SET exif_date = ?, file_size = ?, mtime = ?
                WHERE norm_path = ?
                """,
                (exif_date, int(file_size), float(mtime), normalize_path(path)),
            )
            self._conn.commit()

    def record_date_batch(
        self,
        timestamp: str,
        applied_date_label: str,
        items: Sequence[DateItemRecord],
    ) -> int:
        """Persist a batch of date changes for Undo."""
        with self._lock:
            cur = self._conn.execute(
                """
                INSERT INTO date_batches (timestamp, applied_date_label, undone)
                VALUES (?, ?, 0)
                """,
                (timestamp, applied_date_label),
            )
            batch_id = int(cur.lastrowid)
            rows = [
                (
                    batch_id,
                    it.path,
                    it.prev_exif_date,
                    it.new_exif_date,
                    int(it.prev_ctime_ft),
                    int(it.prev_mtime_ft),
                    int(it.prev_atime_ft),
                    int(it.prev_file_size),
                )
                for it in items
            ]
            self._conn.executemany(
                """
                INSERT INTO date_items (
                    batch_id, path, prev_exif_date, new_exif_date,
                    prev_ctime_ft, prev_mtime_ft, prev_atime_ft, prev_file_size
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
            self._conn.commit()
            return batch_id

    def get_last_undoable_date_batch(self) -> Optional[DateBatchRecord]:
        """Return the most recent non-undone date-tagging batch."""
        with self._lock:
            row = self._conn.execute(
                """
                SELECT * FROM date_batches
                WHERE undone = 0
                ORDER BY id DESC
                LIMIT 1
                """
            ).fetchone()
            if row is None:
                return None
            item_rows = self._conn.execute(
                "SELECT * FROM date_items WHERE batch_id = ? ORDER BY id ASC",
                (row["id"],),
            ).fetchall()
        items = [
            DateItemRecord(
                path=r["path"],
                prev_exif_date=r["prev_exif_date"] or "",
                new_exif_date=r["new_exif_date"] or "",
                prev_ctime_ft=int(r["prev_ctime_ft"]),
                prev_mtime_ft=int(r["prev_mtime_ft"]),
                prev_atime_ft=int(r["prev_atime_ft"]),
                prev_file_size=int(r["prev_file_size"]),
            )
            for r in item_rows
        ]
        return DateBatchRecord(
            id=row["id"],
            timestamp=row["timestamp"],
            applied_date_label=row["applied_date_label"],
            undone=bool(row["undone"]),
            items=items,
        )

    def mark_date_batch_undone(self, batch_id: int) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE date_batches SET undone = 1 WHERE id = ?",
                (batch_id,),
            )
            self._conn.commit()
