"""Objective image quality analysis and candidate ranking for scanned photos/slides."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import ExifTags, Image, ImageFile, ImageOps

try:
    import cv2  # type: ignore
except ImportError:  # pragma: no cover - fallback implemented below
    cv2 = None

try:  # Optional HEIC/HEIF support
    import pillow_heif  # type: ignore

    pillow_heif.register_heif_opener()
except Exception:
    pass

# Allow large high-DPI slide scans (up to ~500 MP) while still guarding against zip bombs.
Image.MAX_IMAGE_PIXELS = 500_000_000
ImageFile.LOAD_TRUNCATED_IMAGES = True

SUPPORTED_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".tif",
    ".tiff",
    ".bmp",
    ".webp",
    ".jp2",
    ".j2k",
    ".heic",
    ".heif",
}

LOSSLESS_FORMATS = {"TIFF", "PNG", "BMP"}

# EXIF tag IDs for capture/scan timestamps
_EXIF_DATE_TAGS = (
    36867,  # DateTimeOriginal
    36868,  # DateTimeDigitized
    306,    # DateTime
)


@dataclass
class QualityMetrics:
    """Computed objective quality signals for a single image."""

    width: int
    height: int
    megapixels: float
    format: str
    exif_date: str
    sharpness: float
    mean_luminance: float
    shadow_clip_pct: float
    highlight_clip_pct: float
    exposure_warning: str
    blur_warning: bool


@dataclass
class QualityWeights:
    """User-configurable weights for ranking candidates within a duplicate group."""

    resolution: float = 0.55
    sharpness: float = 0.25
    exposure: float = 0.20

    def normalized(self) -> Tuple[float, float, float]:
        total = max(self.resolution, 0.0) + max(self.sharpness, 0.0) + max(self.exposure, 0.0)
        if total <= 1e-9:
            return (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)
        return (
            max(self.resolution, 0.0) / total,
            max(self.sharpness, 0.0) / total,
            max(self.exposure, 0.0) / total,
        )


def is_supported_image(path: str) -> bool:
    """Return True if path has a supported image file extension."""
    _, ext = os.path.splitext(path)
    return ext.lower() in SUPPORTED_EXTENSIONS


def _extract_exif_date(img: Image.Image) -> str:
    """Extract Date Taken (DateTimeOriginal) from EXIF SubIFD before falling back to DateTime."""
    try:
        exif = img.getexif()
        if exif:
            # Exif SubIFD (0x8769) holds DateTimeOriginal (36867) & DateTimeDigitized (36868).
            # Always check those BEFORE IFD0 DateTime (306), which is often the file-save date.
            sub_ifd = None
            try:
                sub_ifd = exif.get_ifd(0x8769)
            except Exception:
                sub_ifd = None

            for tag_id in (36867, 36868):
                if sub_ifd:
                    val = sub_ifd.get(tag_id)
                    if val and str(val).strip():
                        return str(val).strip()
                val = exif.get(tag_id)
                if val and str(val).strip():
                    return str(val).strip()

            # Legacy _getexif() fallback (some JPEGs store flattened tags here)
            if hasattr(img, "_getexif"):
                legacy = img._getexif() or {}
                for tag_id in (36867, 36868):
                    val = legacy.get(tag_id)
                    if val and str(val).strip():
                        return str(val).strip()

            # Last resort: IFD0 DateTime (306)
            val = exif.get(306)
            if val and str(val).strip():
                return str(val).strip()
    except Exception:
        pass
    return ""


def _to_uint8_rgb(img: Image.Image) -> Image.Image:
    """Convert any PIL image mode (including 16-bit TIFFs) cleanly to 8-bit RGB."""
    mode = img.mode
    if mode == "RGB":
        return img
    if mode in ("I;16", "I;16B", "I;16L", "I;16N", "I", "F"):
        arr = np.asarray(img, dtype=np.float32)
        if arr.size == 0:
            return img.convert("RGB")
        max_val = float(np.max(arr))
        if max_val > 255.0:
            # Typical 16-bit scan (0..65535) or 12-bit/14-bit scan
            scale = 65535.0 if max_val > 4095.0 else (4095.0 if max_val > 255.0 else 255.0)
            arr = np.clip(arr / scale * 255.0, 0.0, 255.0).astype(np.uint8)
        else:
            arr = np.clip(arr, 0.0, 255.0).astype(np.uint8)
        return Image.fromarray(arr, mode="L").convert("RGB")
    if mode in ("RGBA", "LA", "PA"):
        # Composite onto neutral black/dark background to avoid alpha artifacts
        bg = Image.new("RGB", img.size, (0, 0, 0))
        rgba = img.convert("RGBA")
        bg.paste(rgba, mask=rgba.split()[-1])
        return bg
    return img.convert("RGB")


def load_image_rgb(path: str) -> Tuple[Image.Image, int, int, str, str]:
    """Load an image safely, honoring EXIF orientation, returning (rgb_img, w, h, fmt, exif_date)."""
    with Image.open(path) as raw:
        fmt = (raw.format or os.path.splitext(path)[1].lstrip(".").upper()).upper()
        exif_date = _extract_exif_date(raw)
        try:
            oriented = ImageOps.exif_transpose(raw)
        except Exception:
            oriented = raw
        rgb = _to_uint8_rgb(oriented)
        # Ensure pixel data is loaded into memory before closing file handle
        rgb.load()
        width, height = rgb.size
    return rgb, width, height, fmt, exif_date


def _laplacian_variance(gray: np.ndarray) -> float:
    """Compute variance of the Laplacian on a 2D grayscale array."""
    if gray.size < 9:
        return 0.0
    if cv2 is not None:
        lap = cv2.Laplacian(gray, cv2.CV_64F, ksize=3)
        return float(lap.var())
    # Pure NumPy fallback (standard 4-neighbor Laplacian kernel)
    g = gray.astype(np.float64)
    lap = (
        g[:-2, 1:-1]
        + g[2:, 1:-1]
        + g[1:-1, :-2]
        + g[1:-1, 2:]
        - 4.0 * g[1:-1, 1:-1]
    )
    return float(lap.var())


def compute_quality_metrics(
    rgb_image: Image.Image,
    width: int,
    height: int,
    fmt: str,
    exif_date: str = "",
    working_max_dim: int = 1024,
    blur_threshold: float = 45.0,
) -> QualityMetrics:
    """Compute resolution, sharpness, exposure, clipping, and warnings for an RGB image."""
    megapixels = (width * height) / 1_000_000.0

    # Build a resized working luminance buffer for fast, consistent sharpness & exposure stats
    work = rgb_image
    if max(width, height) > working_max_dim:
        scale = working_max_dim / float(max(width, height))
        new_w = max(1, int(round(width * scale)))
        new_h = max(1, int(round(height * scale)))
        work = rgb_image.resize((new_w, new_h), Image.Resampling.LANCZOS)

    gray = np.asarray(work.convert("L"), dtype=np.uint8)
    sharpness = _laplacian_variance(gray)

    mean_lum = float(np.mean(gray)) if gray.size else 0.0
    shadow_clip_pct = float(np.mean(gray <= 5) * 100.0) if gray.size else 0.0
    highlight_clip_pct = float(np.mean(gray >= 250) * 100.0) if gray.size else 0.0

    # Determine exposure warning label
    exposure_warning = ""
    if mean_lum < 50.0 or shadow_clip_pct > 25.0:
        exposure_warning = "Underexposed (Dark)"
    elif mean_lum > 210.0 or highlight_clip_pct > 20.0:
        exposure_warning = "Overexposed (Bright)"
    elif (shadow_clip_pct + highlight_clip_pct) > 30.0:
        exposure_warning = "High Clipping"

    blur_warning = sharpness < blur_threshold

    return QualityMetrics(
        width=width,
        height=height,
        megapixels=megapixels,
        format=fmt,
        exif_date=exif_date,
        sharpness=sharpness,
        mean_luminance=mean_lum,
        shadow_clip_pct=shadow_clip_pct,
        highlight_clip_pct=highlight_clip_pct,
        exposure_warning=exposure_warning,
        blur_warning=blur_warning,
    )


def compute_exposure_balance_score(
    mean_luminance: float,
    shadow_clip_pct: float,
    highlight_clip_pct: float,
) -> float:
    """Score exposure quality in [0.0, 1.0]; penalizes dark/blown-out and clipped scans."""
    # Ideal mid-tone mean luminance ~ 127.5; mild tolerance in [85, 175]
    dist = abs(mean_luminance - 127.5)
    mean_penalty = min(1.0, max(0.0, (dist - 15.0) / 100.0))
    clip_total = shadow_clip_pct + highlight_clip_pct
    clip_penalty = min(1.0, clip_total / 40.0)
    score = 1.0 - (0.55 * mean_penalty + 0.45 * clip_penalty)
    return max(0.0, min(1.0, score))


def score_group_candidates(
    records: Sequence,
    weights: Optional[QualityWeights] = None,
) -> Dict[str, float]:
    """Compute a combined quality score (0..100) for each record in a group.

    Resolution and sharpness are normalized relative to the group's range (with
    log scaling so extreme outliers don't crush normal differences), while
    exposure uses an absolute tonal-balance score.
    """
    if not records:
        return {}

    w_res, w_sharp, w_exp = (weights or QualityWeights()).normalized()

    log_mps = [math.log1p(max(0.0, r.megapixels)) for r in records]
    log_sharps = [math.log1p(max(0.0, r.sharpness)) for r in records]

    max_mp = max(log_mps)
    min_mp = min(log_mps)
    mp_span = max_mp - min_mp

    max_sh = max(log_sharps)
    min_sh = min(log_sharps)
    sh_span = max_sh - min_sh

    scores: Dict[str, float] = {}
    for rec, l_mp, l_sh in zip(records, log_mps, log_sharps):
        # If all images in the group have the same resolution, give full resolution score
        if mp_span < 1e-6:
            res_norm = 1.0
        else:
            res_norm = (l_mp - min_mp) / mp_span

        if sh_span < 1e-6:
            sharp_norm = 1.0
        else:
            sharp_norm = 0.15 + 0.85 * ((l_sh - min_sh) / sh_span)

        exp_norm = compute_exposure_balance_score(
            rec.mean_luminance,
            rec.shadow_clip_pct,
            rec.highlight_clip_pct,
        )

        # Tiny tiebreaker favoring lossless archival formats (TIFF/PNG) over JPEG
        fmt_bonus = 0.015 if (rec.format or "").upper() in LOSSLESS_FORMATS else 0.0

        combined = (w_res * res_norm) + (w_sharp * sharp_norm) + (w_exp * exp_norm) + fmt_bonus
        scores[rec.path] = round(min(100.0, combined * 100.0), 2)

    return scores


def format_file_size(num_bytes: int) -> str:
    """Human-readable file size string."""
    size = float(max(0, num_bytes))
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1024.0 or unit == "TB":
            if unit == "B":
                return f"{int(size)} B"
            return f"{size:.1f} {unit}"
        size /= 1024.0
    return f"{size:.1f} TB"
