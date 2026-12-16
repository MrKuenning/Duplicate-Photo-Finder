# Changelog

All notable changes to **Photo & Slide Duplicate Finder** are documented in this file.

## [1.0.0] — 2026-12-16

### Added
- **Core Vision & Caching Engine**:
  - OpenCLIP (`ViT-B-32` / `ViT-L-14`) L2-normalized image embedding indexer (`app/indexer.py`) with pausable/cancellable `QThread` workers and optional 90°/180°/270° rotation-invariant matching.
  - Multi-backend GPU acceleration: **CUDA**, **DirectML** (`torch-directml`, lightweight Windows GPU support for NVIDIA/AMD/Intel), **Apple MPS**, and **CPU** fallback, with a live **GPU / CPU indicator badge** in the top status bar.
  - Thread-safe SQLite incremental cache (`app/db.py`) storing paths, sizes, `mtime`, dimensions, EXIF dates, quality metrics, embeddings, corrupted-file errors, and undo history.
  - Automatic exclusion of `.`-prefixed folders (such as `.picasaoriginals` and `.thumbnails`) and the Quarantine folder during folder scans.
- **Duplicate Review & Safe File Handling (`🔍 Duplicates` Tab)**:
  - Objective image quality analysis (`app/quality.py`) with 16-bit TIFF support, EXIF orientation transpose, Exif SubIFD `DateTimeOriginal` priority, resolution/MP, Laplacian variance sharpness, exposure/clipping warnings, and higher-DPI-favored default ranking (`55%` Resolution / `25%` Sharpness / `20%` Exposure).
  - Chunked cosine similarity and connected-component clustering (`app/matcher.py`) with `Strict (0.95)`, `Balanced (0.90)`, and `Loose (0.84)` presets plus fine threshold tuning.
  - **AI Edit & Original Pair Protection**: Automatically tags `_AIEdit...` files (`✦ AI EDIT`) and matching originals (`◈ ORIGINAL`), keeps both by default, and adds a `Has AI Edit + Original` filter.
  - Streamlined PyQt6 review UI (`app/ui_main.py`) with prominent card filenames, unified **⚙ Settings…** dialog, synchronized zoom/pan, **`100%`** true-pixel resolution comparison across all candidates, 1:1 full-res lightbox inspector, and keyboard shortcuts.
  - Safe file removal (`app/file_ops.py`) via **Quarantine Folder** (preserving relative folder structure + **Undo Last**) or **OS Recycle Bin / Trash** (`send2trash` + `QFile.moveToTrash()` fallback), leaving kept files and their timestamps untouched, plus automatic & exportable CSV/JSON audit logs.
- **Event Grouping & Batch Dating (`📅 Date Photos` Tab)**:
  - Looser visual event clustering (`0.82` / `0.76` / `0.70` / `0.64`) reusing cached CLIP embeddings (`app/dater.py`).
  - Automatic detection of undated photos (no EXIF date or year ≥ configurable cutoff, default `2026`) and **Date Outliers / Conflicts** (e.g., `1986 (7) vs 1984 (2)`).
  - Color-coded visual sub-sections inside each event (**`⚠ NEEDS DATE`**, **`⚠ DATE OUTLIER`**, **`✓ MAJORITY DATE`**) with one-click suggested date buttons, decade presets (`1950s`–`1990s`), and flexible date parsing (`1970s`, `1974`, `1974-06`, `1974-06-15`).
  - Lossless EXIF `DateTimeOriginal` writing (`pyexiv2` / `piexif`), Windows **Created** & **Modified** timestamp updates via `SetFileTime` (supporting pre-1970 dates), SQLite cache sync, and full **Undo Last Date**.
- **Windows & Linux Packaging & Assets**:
  - `install_windows.bat` (auto-prefers 64-bit Python 3.10 for DirectML `--pre torch-directml`, with `--cuda` option) and `run_windows.bat` (console-free `pythonw.exe` GUI launch, with automatic console mode for `--version`, `--help`, and `--console`).
  - `install_linux.sh` (auto-detects NVIDIA CUDA, with `--rocm` and `--cpu` options) and `run_linux.sh`.
  - `release/build_exe.bat` (PyInstaller standalone Windows `.exe` builder with `--onefile` / `--console` options).
  - Multi-resolution application icon (`app/assets/app_icon.ico`, `app/assets/app_icon.png`) and `.gitignore`.
