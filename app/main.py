"""Entry point for the Photo & Slide Duplicate Finder desktop application (v1.0)."""

from __future__ import annotations

import argparse
import ctypes
import os
import sys
import traceback
from pathlib import Path

# When launched via pythonw.exe or PyInstaller --windowed on Windows,
# sys.stdout and sys.stderr are None. Libraries like tqdm / huggingface_hub
# crash with AttributeError("'NoneType' object has no attribute 'write'")
# during model downloads unless valid writable streams are present.
if sys.stdout is None:
    sys.stdout = open(os.devnull, "w", encoding="utf-8")
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("TQDM_DISABLE", "1")
if sys.stderr is None:
    sys.stderr = open(os.devnull, "w", encoding="utf-8")
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("TQDM_DISABLE", "1")

from PyQt6.QtGui import QIcon
from PyQt6.QtWidgets import QApplication, QMessageBox

from ui_main import DARK_STYLESHEET, MainWindow

APP_NAME = "Photo & Slide Duplicate Finder"
APP_VERSION = "1.0.0"
APP_VERSION_SHORT = "v1.0"


def _default_db_path() -> Path:
    if getattr(sys, "frozen", False):
        base_dir = Path(sys.executable).resolve().parent
    else:
        base_dir = Path(__file__).resolve().parent.parent
    return base_dir / "data" / "photo_index.sqlite3"


def _resolve_icon_path() -> Path | None:
    candidates = []
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        meipass = Path(sys._MEIPASS)
        candidates.append(meipass / "assets" / "app_icon.ico")
        candidates.append(meipass / "app_icon.ico")
    here = Path(__file__).resolve().parent
    candidates.append(here / "assets" / "app_icon.ico")
    candidates.append(here / "assets" / "app_icon.png")
    for p in candidates:
        if p.is_file():
            return p
    return None


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=f"{APP_NAME} {APP_VERSION_SHORT} (PyQt6 + OpenCLIP)"
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"{APP_NAME} {APP_VERSION}",
    )
    parser.add_argument(
        "--db",
        type=str,
        default=str(_default_db_path()),
        help="Path to the SQLite index/cache database.",
    )
    parser.add_argument(
        "--folder",
        action="append",
        default=[],
        help="Initial root photo folder to add (can be passed multiple times).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)

    # Ensure Windows taskbar displays the custom app icon instead of generic python.exe
    if sys.platform == "win32":
        try:
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(
                f"PhotoDuplicateFinder.App.{APP_VERSION}"
            )
        except Exception:
            pass

    app = QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    app.setApplicationVersion(APP_VERSION)
    app.setStyleSheet(DARK_STYLESHEET)

    icon_path = _resolve_icon_path()
    app_icon = QIcon(str(icon_path)) if icon_path else QIcon()
    if not app_icon.isNull():
        app.setWindowIcon(app_icon)

    def _excepthook(exc_type, exc_value, exc_tb):
        details = "".join(traceback.format_exception(exc_type, exc_value, exc_tb))
        sys.stderr.write(details + "\n")
        QMessageBox.critical(
            None,
            "Unexpected Error",
            f"{exc_type.__name__}: {exc_value}\n\nSee console output for traceback.",
        )

    sys.excepthook = _excepthook

    window = MainWindow(db_path=args.db, initial_folders=args.folder)
    if not app_icon.isNull():
        window.setWindowIcon(app_icon)
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
