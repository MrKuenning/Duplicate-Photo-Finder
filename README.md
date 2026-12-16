<p align="center">
  🚀 <strong><a href="https://mrkuenning.github.io">Explore more apps &amp; tools in the MrKuenning App Portfolio →</a></strong>
</p>

# Photo & Slide Duplicate Finder

<p align="center">
  <img src="app/assets/app_icon.png" alt="Photo & Slide Duplicate Finder Logo" width="128" />
</p>

A local desktop application for photographers, archivists, and families to find duplicate or similar scanned photos and slides, group visual events, and batch-write lossless EXIF and file dates.

<p align="center">
  <img src="https://img.shields.io/badge/Version-1.0.0-blue?style=flat" alt="Version" />
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/UI-PyQt6-41CD52?style=flat&logo=qt&logoColor=white" alt="UI" />
  <img src="https://img.shields.io/badge/Engine-OpenCLIP-FF6F00?style=flat" alt="Engine" />
  <img src="https://img.shields.io/badge/Platform-Windows%20%7C%20Linux-0078D6?style=flat" alt="Platform" />
</p>

<p align="center">
  <img src="https://github.com/user-attachments/assets/267d3aaf-7dd0-42d7-ac64-859b337d8d41" alt="Photo & Slide Duplicate Finder Main UI" width="800" />
</p>

---

## Key Features

- **Find Duplicate & Similar Photos:** Automatically spot duplicate or nearly identical scanned photos and slides—even if they were scanned at different sizes, cropped, rotated, or have different brightness.
- **Keep the Highest-Quality Copy:** Compares sharpness, resolution, and exposure to recommend the best version to keep.
- **Protect AI Edits & Originals:** Recognizes AI-edited photos alongside their originals so you can easily keep both.
- **Group & Date Undated Scans:** Groups photos from the same event or roll of film, highlights missing or conflicting dates, and lets you apply dates to whole groups at once.
- **Safe File Removal with Undo:** Never permanently deletes files directly—moves unwanted copies to a Quarantine folder or your Recycle Bin/Trash with full undo support.
- **100% Private & Local:** Everything runs on your own computer; your photos never leave your drive.

<p align="center">
  <img src="https://github.com/user-attachments/assets/e530c37a-8684-4ad8-a8ec-e57080eee437" alt="Duplicate Comparison Example" width="750" /><br/>
  <em>Side-by-side duplicate comparison with automatic quality ranking</em>
</p>

<p align="center">
  <img src="https://github.com/user-attachments/assets/c3ce8a5a-cd1e-4216-9215-4dd32d26ecb2" alt="Date Event Grouping Example" width="750" /><br/>
  <em>Grouping scanned photos by event to spot missing or conflicting dates</em>
</p>

---

## Quick Start

### Prebuilt Release (Recommended for Windows)

1. Download the latest release `.zip` from the **Releases** page.
2. Extract the folder anywhere on your computer.
3. Double-click **`PhotoDuplicateFinder.exe`** to launch the app.

<details>
<summary>Install and Run from Source</summary>

> **Note:** Requires Python 3.10+ (64-bit Python 3.10 is recommended on Windows for lightweight DirectML GPU acceleration).

**Windows:**
1. Double-click **`Install (Windows).bat`** to create `.venv` and install all dependencies (uses DirectML by default; run `Install (Windows).bat --cuda` for NVIDIA CUDA).
2. Double-click **`Run (Windows).bat`** to launch the app without a console window.

**Linux:**
1. Make the scripts executable and run the installer:
   ```bash
   chmod +x "install (linux).sh" "run (linux).sh"
   ./"install (linux).sh"          # Auto-detects NVIDIA CUDA or falls back to CPU
   # Optional: ./"install (linux).sh" --rocm   (AMD ROCm GPU)
   # Optional: ./"install (linux).sh" --cpu    (Force CPU)
   ```
2. Launch the app:
   ```bash
   ./"run (linux).sh"
   ```

**Building a Standalone Windows EXE:**
1. Ensure dependencies are installed via `Install (Windows).bat`.
2. Double-click **`release\build_exe.bat`** to build `release\dist\PhotoDuplicateFinder\PhotoDuplicateFinder.exe` (supports `--onefile` or `--console`).

</details>

---

## Usage Guide

### 1. Scanning Your Photos
1. Launch the app and select one or more folders containing your scanned photos or slides.
2. Click **Scan** to index your images. Previously scanned, unchanged files are cached automatically so future scans are much faster.
3. Check the top status bar to see whether the app is using your GPU (`⚡ DirectML` / `⚡ CUDA`) or `CPU Mode`.

<!-- TODO: Add screenshot of folder selection / scanning -->

### 2. Reviewing & Removing Duplicates (`🔍 Duplicates` Tab)
1. Browse each group of matching photos. The app automatically ranks candidates and suggests which to keep.
2. Use **synchronized zoom/pan** or click **`100%`** to compare true pixel-level sharpness side by side, or double-click any image for a **1:1 full-resolution inspector**.
3. Use keyboard shortcuts or click **Keep** / **Remove** on each candidate, then apply your changes to move rejects safely to **Quarantine** or the **Recycle Bin / Trash**.

| Shortcut | Action |
| :--- | :--- |
| `1` – `9` | Toggle **Keep** / **Remove** for candidate #1–#9 in the active group |
| `B` | **Keep Best** (also preserves paired Original + AI Edit) |
| `K` | **Keep All** |
| `Enter` | **Next Group** (marks reviewed & advances) |
| `[` / `]` | Previous / Next match group |
| `0` | **Fit** (reset zoom on all candidates) |
| Double-click image | Open **1:1 Full-Resolution Inspector** |

<!-- TODO: Add screenshot of Duplicates review stage -->

### 3. Grouping & Dating Photos (`📅 Date Photos` Tab)
1. Switch to the **`📅 Date Photos`** tab to view your photos grouped into visual events or film rolls.
2. Review the color-coded sections inside each event:
   - **`⚠ NEEDS DATE`**: Undated photos or photos with placeholder/future years.
   - **`⚠ DATE OUTLIER`**: Photos whose date conflicts with the rest of the event.
   - **`✓ MAJORITY DATE`**: Photos that already share a consistent date.
3. Click a suggested date, choose a decade quick-pick (`1950s`–`1990s`), or type a flexible date (`1970s`, `1974`, `1974-06`, `1974-06-15`) to batch-write lossless EXIF and file timestamps.

<!-- TODO: Add screenshot of Date Photos tab -->

---

## All Features

<details>
<summary>Click to expand full technical feature list</summary>

### Core Engine & Performance
- **CLIP Visual Similarity Engine (`app/indexer.py`)**: Extracts L2-normalized image embeddings in batches using **DirectML** (lightweight Windows GPU acceleration for NVIDIA, AMD, and Intel GPUs), **CUDA**, **Apple MPS**, or **CPU** with `ViT-B-32` (fast) or `ViT-L-14` (high accuracy), plus optional 90°/180°/270° rotation-invariant matching.
- **Live GPU / CPU Indicator**: Top status bar badge shows the active compute backend (`⚡ DirectML (...)`, `⚡ CUDA (...)`, or `CPU Mode`) on startup and during scans.
- **SQLite Incremental Cache (`app/db.py`)**: Caches file paths, sizes, `mtime`, dimensions, quality scores, EXIF dates, and embeddings in `data/photo_index.sqlite3` so re-scans skip unchanged files and resume cleanly after pause/cancel.
- **Safe Folder Filtering**: Automatically skips `.`-prefixed hidden/backup folders (such as `.picasaoriginals` and `.thumbnails`) and your Quarantine folder.

### `🔍 Duplicates` Tab
- **Objective Quality & Higher-DPI Ranking (`app/quality.py`)**: Supports 16-bit TIFFs and EXIF orientation transpose. Scores candidates by **Resolution/DPI (55%)**, **Sharpness via Laplacian variance (25%)**, and **Exposure & tonal balance (20%)** (all customizable in **⚙ Settings…**). Reads EXIF **Date Taken** (`DateTimeOriginal` / `DateTimeDigitized` in Exif SubIFD) before falling back to IFD0 `DateTime` or file modified date.
- **Cosine Similarity Clustering (`app/matcher.py`)**: Chunked cosine similarity and connected-component clustering with `Strict (0.95)`, `Balanced (0.90)`, and `Loose (0.84)` presets plus fine threshold tuning.
- **AI Edit & Original Pair Protection (`app/matcher.py`)**: Automatically detects `_AIEdit...` filenames, tags **`✦ AI EDIT`** and **`◈ ORIGINAL`**, provides a `Has AI Edit + Original` filter, and keeps both the best Original and the best copy of each distinct AI Edit by default.
- **Safe File Handling & Audit Logs (`app/file_ops.py`)**: Moves rejects to a **Quarantine folder** (preserving relative directory structure + **Undo Last**) or the **OS Recycle Bin / Trash** (`send2trash` / `QFile.moveToTrash()`). Kept files are never modified, preserving original timestamps. Every apply writes CSV & JSON audit logs.

### `📅 Date Photos` Tab
- **Visual Event & Outlier Grouping (`app/dater.py`)**: Reuses cached CLIP embeddings at looser event thresholds (`0.82` Tight / `0.76` Balanced / `0.70` Loose / `0.64` Very Loose) to group photos from the same event or roll of film.
- **Date Conflict Detection**: Automatically flags undated photos (no EXIF date or year ≥ configurable cutoff, default `2026`) and **Date Outliers** (e.g., `1986 (7) vs 1984 (2)`).
- **Lossless EXIF + Windows Timestamps + Undo**: Writes EXIF `DateTimeOriginal` losslessly (`pyexiv2` / `piexif`, no pixel re-compression), updates both Windows **Created** and **Modified** timestamps via `SetFileTime` (supporting pre-1970 dates back to 1601), updates the SQLite cache, and supports **Undo Last Date**.

### CLI Options
```powershell
# Windows
"Run (Windows).bat" --version
"Run (Windows).bat" --console
"Run (Windows).bat" --folder "D:\Scanned_Slides\1978" --folder "D:\Scanned_Slides\1979" --db "D:\slide_index.sqlite3"
```

```bash
# Linux
./"run (linux).sh" --version
./"run (linux).sh" --folder "/mnt/photos/1978" --db "/mnt/photos/slide_index.sqlite3"
```

</details>

---

## Additional Info

### Configuration & Data Files
- **Index & Undo Database:** `data/photo_index.sqlite3` (or custom path via `--db`)
- **Audit Logs:** Written as CSV & JSON files alongside file operations
- **App Settings:** Configured via **⚙ Settings…** in the UI

### Project Structure
<details>
<summary>Click to expand project structure</summary>

```text
├── Install (Windows).bat      # Windows setup (.venv + DirectML on Python 3.10 or --cuda)
├── Run (Windows).bat          # Console-free Windows GUI launcher (pythonw.exe)
├── install (linux).sh         # Linux setup (.venv + CUDA/ROCm/CPU)
├── run (linux).sh             # Linux launcher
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

</details>
