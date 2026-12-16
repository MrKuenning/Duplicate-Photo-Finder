# Photo & Slide Duplicate Finder

<p align="center">
  <img src="app/assets/app_icon.png" alt="Photo & Slide Duplicate Finder Logo" width="128" />
</p>

A local desktop application for photographers, archivists, and families to find duplicate or similar scanned photos and slides, group visual events, and batch-write lossless EXIF and file dates.

![Version](https://img.shields.io/badge/Version-1.0.0-blue?style=flat) ![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat&logo=python&logoColor=white) ![UI](https://img.shields.io/badge/UI-PyQt6-41CD52?style=flat&logo=qt&logoColor=white) ![Engine](https://img.shields.io/badge/Engine-OpenCLIP-FF6F00?style=flat) ![Platform](https://img.shields.io/badge/Platform-Windows%20%7C%20Linux-0078D6?style=flat)

A local Windows desktop application built with **PyQt6** and **OpenCLIP** (`open_clip_torch`) for:
1. **Finding & reviewing duplicate/similar scanned photos and slides** across thousands of images—even when resolution/DPI, crop/border, orientation, or exposure (bright vs. dark) differ.
2. **Grouping scanned photos into visual events to date them**—propagating dates from similar dated photos, spotting date outliers, and batch-writing lossless EXIF + Windows Created/Modified dates.

## Key Features (v1.0)

### Core Engine & Performance
- **CLIP Visual Similarity Engine (`app/indexer.py`)**: Extracts L2-normalized image embeddings in batches using **DirectML** (lightweight Windows GPU acceleration for NVIDIA, AMD, and Intel GPUs), **CUDA**, **Apple MPS**, or **CPU** with `ViT-B-32` (fast) or `ViT-L-14` (high accuracy), plus optional 90°/180°/270° rotation-invariant matching.
- **Live GPU / CPU Indicator**: Top status bar badge shows the active compute backend (`⚡ DirectML (...)`, `⚡ CUDA (...)`, or `CPU Mode`) on startup and during scans.
- **SQLite Incremental Cache (`app/db.py`)**: Caches file paths, sizes, `mtime`, dimensions, quality scores, EXIF dates, and embeddings in `data/photo_index.sqlite3` so re-scans skip unchanged files and resume cleanly after pause/cancel.
- **Safe Folder Filtering**: Automatically skips `.`-prefixed hidden/backup folders (such as `.picasaoriginals` and `.thumbnails`) and your Quarantine folder.

### `🔍 Duplicates` Tab
- **Objective Quality & Higher-DPI Ranking (`app/quality.py`)**: Scores candidates by **Resolution/DPI (55%)**, **Sharpness via Laplacian variance (25%)**, and **Exposure & tonal balance (20%)** (all customizable in **⚙ Settings…**). Correctly reads EXIF **Date Taken** (`DateTimeOriginal` / `DateTimeDigitized` in Exif SubIFD) before falling back to IFD0 `DateTime` or file modified date.
- **AI Edit & Original Pair Protection (`app/matcher.py`)**: Automatically detects `_AIEdit...` filenames, tags **`✦ AI EDIT`** and **`◈ ORIGINAL`**, provides a `Has AI Edit + Original` filter, and keeps both the best Original and the best copy of each distinct AI Edit by default.
- **Responsive Review Stage (`app/ui_main.py`)**: Prominent large filenames, synchronized zoom/pan, **`100%`** button to zoom all images in a group to true 1:1 original pixels for side-by-side DPI/resolution comparison, **`1:1`** full-res lightbox inspector, **`Folder`** reveal, and consolidated **⚙ Settings…** dialog.
- **Safe File Handling & Audit Logs (`app/file_ops.py`)**: Never permanently deletes files directly. Moves rejects to a **Quarantine folder** (preserving relative directory structure + **Undo Last**) or the **OS Recycle Bin / Trash** (`send2trash` / `QFile.moveToTrash()`). Kept files are never modified, preserving original timestamps. Every apply writes CSV & JSON audit logs.

### `📅 Date Photos` Tab
- **Visual Event & Outlier Grouping (`app/dater.py`)**: Reuses cached CLIP embeddings at looser event thresholds (`0.82` Tight / `0.76` Balanced / `0.70` Loose / `0.64` Very Loose) to group photos from the same event or roll of film.
- **Color-Coded Date Sections & Conflict Detection**: Automatically flags undated photos (no EXIF date or year ≥ configurable cutoff, default `2026`) and **Date Outliers** (e.g., `1986 (7) vs 1984 (2)`), separating each event into clearly labeled **`⚠ NEEDS DATE`**, **`⚠ DATE OUTLIER`**, and **`✓ MAJORITY DATE`** sections with one-click date suggestions and decade quick-picks (`1950s`–`1990s`).
- **Lossless EXIF + Windows Timestamps + Undo**: Accepts flexible dates (`1970s`, `1974`, `1974-06`, `1974-06-15`), writes EXIF `DateTimeOriginal` losslessly (`pyexiv2` / `piexif`, no pixel re-compression), updates both Windows **Created** and **Modified** timestamps via `SetFileTime` (supporting pre-1970 dates back to 1601), updates the SQLite cache, and supports **Undo Last Date**.

## Project Structure

```text
├── install_windows.bat        # Windows setup (.venv + DirectML on Python 3.10 or --cuda)
├── run_windows.bat            # Console-free Windows GUI launcher (pythonw.exe)
├── install_linux.sh           # Linux setup (.venv + CUDA/ROCm/CPU)
├── run_linux.sh               # Linux launcher
├── requirements.txt           # Python dependencies
├── .gitignore                 # Ignores .venv, data/, caches, and PyInstaller build outputs
├── README.md                  # Documentation
├── CHANGELOG.md               # Release history
├── release/
│   └── build_exe.bat          # Compiles standalone PhotoDuplicateFinder.exe
└── app/
    ├── assets/
    │   ├── app_icon.ico       # Multi-resolution Windows app & EXE icon
    │   └── app_icon.png       # High-res icon preview
    ├── main.py                # Entry point (v1.0.0), CLI flags & frozen-EXE path handling
    ├── ui_main.py             # PyQt6 UI (Duplicates tab, Date Photos tab, Settings)
    ├── db.py                  # SQLite cache, action history & date-undo database
    ├── indexer.py             # OpenCLIP engine (DirectML/CUDA/MPS/CPU) & QThread worker
    ├── quality.py             # Image loading (incl. 16-bit TIFFs), EXIF & quality scoring
    ├── matcher.py             # Cosine similarity clustering, ranking & AI-edit pairing
    ├── dater.py               # Event date clustering, lossless EXIF & Windows SetFileTime
    └── file_ops.py            # Safe quarantine/trash moves, Undo & CSV/JSON audit logs
```

## Setup & Usage

### Quick Start (Windows)

1. Double-click **`install_windows.bat`** to create `.venv` and install all dependencies:
   - Automatically prefers **64-bit Python 3.10** (via `py -3.10` if available) for lightweight **DirectML** GPU acceleration (`torch-directml`).
   - Run `install_windows.bat --cuda` if you have an NVIDIA GPU and prefer CUDA PyTorch (works on Python 3.10+).
2. Double-click **`run_windows.bat`** to launch the app without a console window.

### Quick Start (Linux)

1. Make the scripts executable and run the installer:
   ```bash
   chmod +x install_linux.sh run_linux.sh
   ./install_linux.sh          # Auto-detects NVIDIA CUDA or falls back to CPU
   # Optional: ./install_linux.sh --rocm   (AMD ROCm GPU)
   # Optional: ./install_linux.sh --cpu    (Force CPU)
   ```
2. Launch the app:
   ```bash
   ./run_linux.sh
   ```

### Building a Standalone Windows EXE

1. Ensure dependencies are installed via `install_windows.bat`.
2. Double-click **`release\build_exe.bat`** to build `release\dist\PhotoDuplicateFinder\PhotoDuplicateFinder.exe` (windowed, with custom icon and bundled DirectML/OpenCLIP assets).
   - Optional flags: `release\build_exe.bat --onefile` or `release\build_exe.bat --console`.

### CLI Options

```powershell
# Windows
run_windows.bat --version
run_windows.bat --console
run_windows.bat --folder "D:\Scanned_Slides\1978" --folder "D:\Scanned_Slides\1979" --db "D:\slide_index.sqlite3"
```

```bash
# Linux
./run_linux.sh --version
./run_linux.sh --folder "/mnt/photos/1978" --db "/mnt/photos/slide_index.sqlite3"
```

## Keyboard Shortcuts (Duplicates Tab)

| Shortcut | Action |
| :--- | :--- |
| `1` – `9` | Toggle **Keep** / **Remove** for candidate #1–#9 in the active group |
| `B` | **Keep Best** (also preserves paired Original + AI Edit) |
| `K` | **Keep All** |
| `Enter` | **Next Group** (marks reviewed & advances) |
| `[` / `]` | Previous / Next match group |
| `0` | **Fit** (reset zoom on all candidates) |
| Double-click image | Open **1:1 Full-Resolution Inspector** |
