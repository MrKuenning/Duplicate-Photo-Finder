"""Safe file removal (quarantine / OS Recycle Bin), Undo, and CSV/JSON audit logging."""

from __future__ import annotations

import csv
import json
import os
import shutil
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

from PyQt6.QtCore import QFile

from db import ActionBatchRecord, ActionItemRecord, Database
from matcher import DuplicateGroup

try:
    from send2trash import send2trash as _send2trash  # type: ignore
except ImportError:
    _send2trash = None


@dataclass
class ApplyResult:
    """Summary of applying decisions across one or more duplicate groups."""

    batch_id: Optional[int]
    action_type: str
    moved_count: int
    kept_count: int
    bytes_reclaimed: int
    errors: List[str] = field(default_factory=list)
    log_json_path: str = ""
    log_csv_path: str = ""


@dataclass
class UndoResult:
    """Summary of undoing the most recent action batch."""

    success: bool
    restored_count: int
    message: str
    errors: List[str] = field(default_factory=list)


def _unique_destination(dst_path: Path) -> Path:
    """Avoid overwriting any existing file in the quarantine folder."""
    if not dst_path.exists():
        return dst_path
    stem = dst_path.stem
    suffix = dst_path.suffix
    parent = dst_path.parent
    counter = 1
    while True:
        candidate = parent / f"{stem}_{counter}{suffix}"
        if not candidate.exists():
            return candidate
        counter += 1


def _compute_quarantine_dest(
    src_path: str,
    root_folder: str,
    quarantine_root: str,
) -> Path:
    """Compute destination path inside quarantine_root preserving relative structure."""
    abs_src = os.path.abspath(src_path)
    abs_root = os.path.abspath(root_folder) if root_folder else os.path.dirname(abs_src)
    try:
        rel = os.path.relpath(abs_src, abs_root)
        if rel.startswith(".."):
            rel = os.path.basename(abs_src)
    except ValueError:
        # Different drive letters on Windows
        rel = os.path.basename(abs_src)

    root_label = os.path.basename(abs_root.rstrip("\\/")) or "root"
    dest = Path(quarantine_root) / root_label / rel
    return _unique_destination(dest)


def _move_to_os_trash(path: str) -> Tuple[bool, str]:
    """Move a single file to the OS Recycle Bin / Trash."""
    if _send2trash is not None:
        try:
            _send2trash(path)
            return True, ""
        except Exception as exc:
            # Fall through to QFile.moveToTrash
            fallback_ok = QFile.moveToTrash(path)
            if fallback_ok:
                return True, ""
            return False, f"send2trash failed ({exc}) and QFile.moveToTrash failed."

    ok = QFile.moveToTrash(path)
    if ok:
        return True, ""
    return False, "QFile.moveToTrash returned False."


def _write_batch_audit_files(
    log_dir: Path,
    timestamp_slug: str,
    timestamp_iso: str,
    batch_id: int,
    action_type: str,
    quarantine_root: str,
    items: Sequence[ActionItemRecord],
) -> Tuple[str, str]:
    """Write both JSON and CSV audit logs for a batch of applied actions."""
    log_dir.mkdir(parents=True, exist_ok=True)
    json_path = log_dir / f"audit_{timestamp_slug}_batch{batch_id}.json"
    csv_path = log_dir / f"audit_{timestamp_slug}_batch{batch_id}.csv"

    json_payload = {
        "batch_id": batch_id,
        "timestamp": timestamp_iso,
        "action_type": action_type,
        "quarantine_root": quarantine_root,
        "items": [
            {
                "group_id": item.group_id,
                "action": item.action,
                "src_path": item.src_path,
                "dst_path": item.dst_path,
                "similarity": item.similarity,
                "file_size": item.file_size,
                "kept_paths": item.kept_paths,
            }
            for item in items
        ],
    }
    json_path.write_text(json.dumps(json_payload, indent=2), encoding="utf-8")

    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "batch_id",
                "timestamp",
                "action_type",
                "group_id",
                "action",
                "src_path",
                "dst_path",
                "similarity",
                "file_size",
                "kept_paths",
            ]
        )
        for item in items:
            writer.writerow(
                [
                    batch_id,
                    timestamp_iso,
                    action_type,
                    item.group_id,
                    item.action,
                    item.src_path,
                    item.dst_path,
                    f"{item.similarity:.4f}",
                    item.file_size,
                    " | ".join(item.kept_paths),
                ]
            )

    return str(json_path), str(csv_path)


def apply_group_decisions(
    db: Database,
    groups: Sequence[DuplicateGroup],
    action_type: str,  # "quarantine" | "trash"
    quarantine_root: str,
    log_dir: str | os.PathLike,
) -> ApplyResult:
    """Safely move rejected files to quarantine or Recycle Bin, leaving kept files untouched."""
    if action_type not in ("quarantine", "trash"):
        raise ValueError(f"Unsupported action_type: {action_type}")

    now = datetime.now()
    timestamp_iso = now.isoformat(timespec="seconds")
    timestamp_slug = now.strftime("%Y%m%d_%H%M%S")

    items: List[ActionItemRecord] = []
    removed_paths_for_db: List[str] = []
    errors: List[str] = []
    moved_count = 0
    kept_count = 0
    bytes_reclaimed = 0

    for grp in groups:
        if grp.applied:
            continue
        kept_candidates = [c for c in grp.candidates if c.decision == "keep"]
        removed_candidates = [c for c in grp.candidates if c.decision == "remove"]
        kept_paths = [c.path for c in kept_candidates]

        # Kept files are never opened for writing or modified (timestamps stay intact)
        for kc in kept_candidates:
            kept_count += 1
            items.append(
                ActionItemRecord(
                    src_path=kc.path,
                    dst_path="",
                    action="kept",
                    group_id=grp.group_id,
                    similarity=kc.similarity,
                    kept_paths=kept_paths,
                    file_size=kc.record.file_size,
                )
            )

        group_had_error = False
        for rc in removed_candidates:
            if not os.path.isfile(rc.path):
                errors.append(f"File already missing: {rc.path}")
                continue

            if action_type == "quarantine":
                dest = _compute_quarantine_dest(
                    rc.path, rc.record.root_folder, quarantine_root
                )
                try:
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.move(rc.path, str(dest))
                    moved_count += 1
                    bytes_reclaimed += rc.record.file_size
                    removed_paths_for_db.append(rc.path)
                    items.append(
                        ActionItemRecord(
                            src_path=rc.path,
                            dst_path=str(dest),
                            action="removed",
                            group_id=grp.group_id,
                            similarity=rc.similarity,
                            kept_paths=kept_paths,
                            file_size=rc.record.file_size,
                        )
                    )
                except Exception as exc:
                    group_had_error = True
                    errors.append(f"Failed to quarantine {rc.path}: {exc}")
            else:
                ok, err_msg = _move_to_os_trash(rc.path)
                if ok:
                    moved_count += 1
                    bytes_reclaimed += rc.record.file_size
                    removed_paths_for_db.append(rc.path)
                    items.append(
                        ActionItemRecord(
                            src_path=rc.path,
                            dst_path="<OS Recycle Bin>",
                            action="removed",
                            group_id=grp.group_id,
                            similarity=rc.similarity,
                            kept_paths=kept_paths,
                            file_size=rc.record.file_size,
                        )
                    )
                else:
                    group_had_error = True
                    errors.append(f"Failed to move to Recycle Bin {rc.path}: {err_msg}")

        if not group_had_error:
            grp.applied = True
            grp.reviewed = True

    if not items:
        return ApplyResult(
            batch_id=None,
            action_type=action_type,
            moved_count=0,
            kept_count=0,
            bytes_reclaimed=0,
            errors=errors,
        )

    # Remove moved files from SQLite index so subsequent clustering reflects disk state
    if removed_paths_for_db:
        db.remove_paths(removed_paths_for_db)

    batch_id = db.record_action_batch(
        timestamp=timestamp_iso,
        action_type=action_type,
        quarantine_root=quarantine_root if action_type == "quarantine" else "",
        log_file="",
        items=items,
    )

    log_json_path, log_csv_path = _write_batch_audit_files(
        log_dir=Path(log_dir),
        timestamp_slug=timestamp_slug,
        timestamp_iso=timestamp_iso,
        batch_id=batch_id,
        action_type=action_type,
        quarantine_root=quarantine_root if action_type == "quarantine" else "",
        items=items,
    )

    return ApplyResult(
        batch_id=batch_id,
        action_type=action_type,
        moved_count=moved_count,
        kept_count=kept_count,
        bytes_reclaimed=bytes_reclaimed,
        errors=errors,
        log_json_path=log_json_path,
        log_csv_path=log_csv_path,
    )


def undo_last_action(db: Database) -> UndoResult:
    """Undo the most recent quarantine batch by moving files back to their original paths."""
    batch: Optional[ActionBatchRecord] = db.get_last_undoable_batch()
    if batch is None:
        return UndoResult(
            success=False,
            restored_count=0,
            message="No previous action available to undo.",
        )

    if batch.action_type != "quarantine":
        return UndoResult(
            success=False,
            restored_count=0,
            message=(
                f"Batch #{batch.id} ({batch.timestamp}) sent files to the OS Recycle Bin. "
                "Please restore them directly from your OS Recycle Bin/Trash."
            ),
        )

    removed_items = [it for it in batch.items if it.action == "removed" and it.dst_path]
    if not removed_items:
        db.mark_batch_undone(batch.id)
        return UndoResult(
            success=True,
            restored_count=0,
            message=f"Batch #{batch.id} had no moved files (marked undone).",
        )

    restored = 0
    errors: List[str] = []
    for item in reversed(removed_items):
        if not os.path.isfile(item.dst_path):
            errors.append(f"Quarantined file not found: {item.dst_path}")
            continue
        if os.path.exists(item.src_path):
            errors.append(f"Original path already exists, skipped: {item.src_path}")
            continue
        try:
            Path(item.src_path).parent.mkdir(parents=True, exist_ok=True)
            shutil.move(item.dst_path, item.src_path)
            restored += 1
        except Exception as exc:
            errors.append(f"Failed to restore {item.src_path}: {exc}")

    if restored > 0 or not errors:
        db.mark_batch_undone(batch.id)

    msg = f"Undid Batch #{batch.id}: restored {restored} file(s) from quarantine."
    if errors:
        msg += f" ({len(errors)} warning/error(s))"
    return UndoResult(
        success=(len(errors) == 0),
        restored_count=restored,
        message=msg,
        errors=errors,
    )


def export_audit_history(db: Database, out_path: str) -> int:
    """Export the full action history from SQLite to CSV or JSON based on file extension."""
    batches = db.get_all_action_batches()
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if path.suffix.lower() == ".json":
        payload = [
            {
                "batch_id": b.id,
                "timestamp": b.timestamp,
                "action_type": b.action_type,
                "quarantine_root": b.quarantine_root,
                "undone": b.undone,
                "items": [
                    {
                        "group_id": it.group_id,
                        "action": it.action,
                        "src_path": it.src_path,
                        "dst_path": it.dst_path,
                        "similarity": it.similarity,
                        "file_size": it.file_size,
                        "kept_paths": it.kept_paths,
                    }
                    for it in b.items
                ],
            }
            for b in batches
        ]
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return sum(len(b.items) for b in batches)

    count = 0
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "batch_id",
                "timestamp",
                "action_type",
                "undone",
                "group_id",
                "action",
                "src_path",
                "dst_path",
                "similarity",
                "file_size",
                "kept_paths",
            ]
        )
        for b in batches:
            for it in b.items:
                writer.writerow(
                    [
                        b.id,
                        b.timestamp,
                        b.action_type,
                        b.undone,
                        it.group_id,
                        it.action,
                        it.src_path,
                        it.dst_path,
                        f"{it.similarity:.4f}",
                        it.file_size,
                        " | ".join(it.kept_paths),
                    ]
                )
                count += 1
    return count
