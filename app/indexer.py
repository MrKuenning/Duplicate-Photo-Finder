"""CLIP vision embedding engine and cancellable PyQt6 indexing worker."""

from __future__ import annotations

import gc
import os
import sys
import threading
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image
from PyQt6.QtCore import QThread, pyqtSignal

from db import Database, ImageRecord, normalize_path
from quality import compute_quality_metrics, is_supported_image, load_image_rgb


@dataclass(frozen=True)
class ModelSpec:
    key: str
    label: str
    arch: str
    pretrained: str


MODEL_SPECS: Dict[str, ModelSpec] = {
    "ViT-B-32": ModelSpec(
        key="ViT-B-32",
        label="ViT-B-32 (Fast — Recommended)",
        arch="ViT-B-32",
        pretrained="laion2b_s34b_b79k",
    ),
    "ViT-L-14": ModelSpec(
        key="ViT-L-14",
        label="ViT-L-14 (High Accuracy — Slower)",
        arch="ViT-L-14",
        pretrained="laion2b_s32b_b82k",
    ),
}


def detect_compute_device() -> Tuple[str, str]:
    """Detect the active PyTorch compute backend without loading CLIP weights.

    Returns (backend_kind, human_label) where backend_kind is one of:
    'cuda', 'directml', 'mps', 'cpu', or 'unavailable'.
    """
    try:
        import torch
    except ImportError:
        return ("unavailable", "PyTorch not installed")

    if torch.cuda.is_available():
        try:
            gpu_name = torch.cuda.get_device_name(0)
        except Exception:
            gpu_name = "GPU"
        return ("cuda", f"CUDA ({gpu_name})")

    try:
        import torch_directml  # type: ignore

        if torch_directml.is_available():
            try:
                dml_name = str(torch_directml.device_name(0)).replace("\x00", "").strip() or "GPU"
            except Exception:
                dml_name = "GPU"
            return ("directml", f"DirectML ({dml_name})")
    except ImportError:
        pass

    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return ("mps", "Apple MPS")

    return ("cpu", "CPU")


class ClipEmbedder:
    """Loads an open_clip vision model and extracts L2-normalized embeddings."""

    def __init__(self, model_key: str = "ViT-B-32") -> None:
        if model_key not in MODEL_SPECS:
            raise ValueError(f"Unknown model key: {model_key}")
        self.spec = MODEL_SPECS[model_key]
        self.model = None
        self.preprocess = None
        self.device = None
        self._is_directml = False
        self.device_label = "Not loaded"
        self._load_lock = threading.Lock()

    def ensure_loaded(self, log_fn=None) -> None:
        """Load the CLIP model onto CUDA, DirectML (Windows GPU), MPS, or CPU."""
        with self._load_lock:
            if self.model is not None:
                return
            # Guard against windowless pythonw.exe / PyInstaller --windowed where stdout/stderr are None
            if sys.stdout is None:
                sys.stdout = open(os.devnull, "w", encoding="utf-8")
                os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
                os.environ.setdefault("TQDM_DISABLE", "1")
            if sys.stderr is None:
                sys.stderr = open(os.devnull, "w", encoding="utf-8")
                os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
                os.environ.setdefault("TQDM_DISABLE", "1")
            try:
                import torch
            except ImportError as exc:
                raise RuntimeError(
                    "PyTorch is required. Install with: pip install torch torchvision"
                ) from exc

            try:
                import open_clip
            except ImportError as exc:
                raise RuntimeError(
                    "open_clip_torch is not installed. Run: pip install open_clip_torch"
                ) from exc

            self._is_directml = False
            if torch.cuda.is_available():
                self.device = torch.device("cuda")
                gpu_name = torch.cuda.get_device_name(0)
                self.device_label = f"CUDA ({gpu_name})"
            else:
                dml_device = None
                try:
                    import torch_directml  # type: ignore

                    if torch_directml.is_available():
                        dml_device = torch_directml.device()
                        try:
                            dml_name = str(torch_directml.device_name(0)).replace("\x00", "").strip() or "GPU"
                        except Exception:
                            dml_name = "GPU"
                        self.device = dml_device
                        self._is_directml = True
                        self.device_label = f"DirectML ({dml_name})"
                except ImportError:
                    dml_device = None

                if dml_device is None:
                    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                        self.device = torch.device("mps")
                        self.device_label = "Apple MPS"
                    else:
                        self.device = torch.device("cpu")
                        self.device_label = "CPU"

            if log_fn:
                log_fn(
                    f"Loading {self.spec.arch} ({self.spec.pretrained}) on {self.device_label}..."
                )

            # For DirectML, construct on CPU first then move to DirectML device to avoid
            # open_clip init checks that assume standard torch.device types.
            init_device = "cpu" if self._is_directml else self.device
            model, _, preprocess = open_clip.create_model_and_transforms(
                self.spec.arch,
                pretrained=self.spec.pretrained,
                device=init_device,
            )
            if self._is_directml:
                model = model.to(self.device)
            model.eval()
            self.model = model
            self.preprocess = preprocess

            if log_fn:
                log_fn(f"Model ready on {self.device_label}.")

    @property
    def is_gpu(self) -> bool:
        if self._is_directml:
            return True
        return self.device is not None and self.device.type in ("cuda", "mps")

    @staticmethod
    def _is_oom_error(exc: Exception) -> bool:
        msg = str(exc).lower()
        return any(
            kw in msg
            for kw in (
                "not enough memory",
                "out of memory",
                "cuda out of memory",
                "alloc",
                "insufficient memory",
                "e_outofmemory",
            )
        )

    def _fallback_to_cpu(self, log_fn=None) -> None:
        import torch

        if self.device is not None and not self._is_directml and self.device.type == "cpu":
            return
        if log_fn:
            log_fn("GPU ran out of memory — falling back to CPU for remaining images.")
        self._is_directml = False
        self.device = torch.device("cpu")
        self.device_label = "CPU (Fallback)"
        if self.model is not None:
            self.model = self.model.to(self.device)
        gc.collect()

    def _encode_tensor_batch(self, batch_cpu, log_fn=None) -> np.ndarray:
        import torch
        import torch.nn.functional as F

        n = int(batch_cpu.shape[0])
        if n == 0:
            return np.empty((0, 0), dtype=np.float32)

        try:
            batch = batch_cpu.to(self.device)
            with torch.no_grad():
                if not self._is_directml and self.device.type == "cuda":
                    with torch.amp.autocast("cuda"):
                        feats = self.model.encode_image(batch)
                else:
                    feats = self.model.encode_image(batch)
                feats = F.normalize(feats.float(), dim=-1)
            out = feats.cpu().numpy().astype(np.float32)
            del batch, feats
            return out
        except RuntimeError as exc:
            if not self._is_oom_error(exc):
                raise
            # Release GPU allocations before retrying with smaller chunks
            gc.collect()
            if not self._is_directml and self.device is not None and self.device.type == "cuda":
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass

            if n > 1:
                mid = n // 2
                if log_fn:
                    log_fn(f"GPU memory tight at batch size {n}; retrying with smaller sub-batches...")
                left = self._encode_tensor_batch(batch_cpu[:mid], log_fn=log_fn)
                right = self._encode_tensor_batch(batch_cpu[mid:], log_fn=log_fn)
                return np.concatenate([left, right], axis=0)

            # Batch size 1 still OOMed on GPU -> fall back cleanly to CPU
            if self._is_directml or (self.device is not None and self.device.type != "cpu"):
                self._fallback_to_cpu(log_fn=log_fn)
                return self._encode_tensor_batch(batch_cpu, log_fn=log_fn)
            raise

    def embed_pil_batch(
        self,
        images: Sequence[Image.Image],
        rot_invariant: bool = False,
        log_fn=None,
    ) -> np.ndarray:
        """Extract L2-normalized float32 embeddings for a batch of RGB PIL images.

        Returns shape (N, D) if rot_invariant is False, or (N, 4, D) if True.
        """
        import torch

        if not images:
            return np.empty((0, 0), dtype=np.float32)

        self.ensure_loaded(log_fn=log_fn)

        if self._is_directml:
            max_sub_batch = 4 if self.spec.key == "ViT-L-14" else 8
        elif self.is_gpu:
            max_sub_batch = 16 if self.spec.key == "ViT-L-14" else 32
        else:
            max_sub_batch = 8 if self.spec.key == "ViT-L-14" else 16

        if not rot_invariant:
            tensors = [self.preprocess(img) for img in images]
            chunks = []
            for start in range(0, len(tensors), max_sub_batch):
                batch = torch.stack(tensors[start : start + max_sub_batch], dim=0)
                chunks.append(self._encode_tensor_batch(batch, log_fn=log_fn))
            return np.concatenate(chunks, axis=0)

        # Rotation-invariant mode: encode 0°, 90°, 180°, 270° for each image
        all_tensors = []
        for img in images:
            all_tensors.append(self.preprocess(img))
            all_tensors.append(self.preprocess(img.transpose(Image.Transpose.ROTATE_90)))
            all_tensors.append(self.preprocess(img.transpose(Image.Transpose.ROTATE_180)))
            all_tensors.append(self.preprocess(img.transpose(Image.Transpose.ROTATE_270)))

        chunks = []
        for start in range(0, len(all_tensors), max_sub_batch):
            batch = torch.stack(all_tensors[start : start + max_sub_batch], dim=0)
            chunks.append(self._encode_tensor_batch(batch, log_fn=log_fn))

        flat = np.concatenate(chunks, axis=0)
        dim = flat.shape[-1]
        return flat.reshape((len(images), 4, dim))


def discover_images(
    root_folders: Sequence[str],
    exclude_dirs: Sequence[str] = (),
    cancel_event: Optional[threading.Event] = None,
) -> List[Tuple[str, str]]:
    """Recursively discover supported image files under root_folders.

    Returns a list of (file_path, root_folder) tuples, deduplicated by normalized path.
    """
    norm_excludes = {normalize_path(d) for d in exclude_dirs if d}
    seen = set()
    discovered: List[Tuple[str, str]] = []

    for root in root_folders:
        if not root or not os.path.isdir(root):
            continue
        abs_root = os.path.abspath(root)
        for dirpath, dirnames, filenames in os.walk(abs_root):
            if cancel_event and cancel_event.is_set():
                return discovered
            # Skip excluded directories (such as the quarantine staging folder)
            dirnames[:] = [
                d
                for d in dirnames
                if normalize_path(os.path.join(dirpath, d)) not in norm_excludes
                and not d.startswith(".")
            ]
            for fname in filenames:
                if not is_supported_image(fname):
                    continue
                full_path = os.path.join(dirpath, fname)
                npath = normalize_path(full_path)
                if npath not in seen:
                    seen.add(npath)
                    discovered.append((full_path, abs_root))
    return discovered


class IndexWorker(QThread):
    """Background worker that incrementally indexes images into SQLite."""

    progress = pyqtSignal(int, int, str)  # done, total, current_label
    log_message = pyqtSignal(str)
    device_detected = pyqtSignal(str, str)  # backend_kind, label
    stats_updated = pyqtSignal(int, int, int, int)  # total, skipped, indexed, errors
    finished_indexing = pyqtSignal(bool, str)  # completed, summary

    def __init__(
        self,
        db: Database,
        root_folders: Sequence[str],
        model_key: str = "ViT-B-32",
        rot_invariant: bool = False,
        exclude_dirs: Sequence[str] = (),
        embedder_cache: Optional[Dict[str, ClipEmbedder]] = None,
        batch_size: Optional[int] = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.db = db
        self.root_folders = [os.path.abspath(f) for f in root_folders if os.path.isdir(f)]
        self.model_key = model_key
        self.rot_invariant = rot_invariant
        self.exclude_dirs = list(exclude_dirs)
        self.embedder_cache = embedder_cache if embedder_cache is not None else {}
        self._explicit_batch_size = batch_size

        self._cancel_event = threading.Event()
        self._pause_event = threading.Event()  # set = paused

    def pause(self) -> None:
        self._pause_event.set()
        self.log_message.emit("Indexing paused.")

    def resume(self) -> None:
        self._pause_event.clear()
        self.log_message.emit("Indexing resumed.")

    @property
    def is_paused(self) -> bool:
        return self._pause_event.is_set()

    def cancel(self) -> None:
        self._cancel_event.set()
        self._pause_event.clear()
        self.log_message.emit("Cancelling indexing...")

    def _wait_if_paused(self) -> bool:
        """Block while paused; return True if cancelled."""
        while self._pause_event.is_set() and not self._cancel_event.is_set():
            time.sleep(0.1)
        return self._cancel_event.is_set()

    def run(self) -> None:
        t0 = time.time()
        try:
            if not self.root_folders:
                self.finished_indexing.emit(False, "No valid folders selected.")
                return

            self.log_message.emit(
                f"Scanning {len(self.root_folders)} folder(s) for images..."
            )
            discovered = discover_images(
                self.root_folders,
                exclude_dirs=self.exclude_dirs,
                cancel_event=self._cancel_event,
            )
            if self._cancel_event.is_set():
                self.finished_indexing.emit(False, "Scan cancelled during folder walk.")
                return

            pruned = self.db.prune_missing_files(self.root_folders)
            if pruned:
                self.log_message.emit(f"Removed {pruned} missing file(s) from cache.")

            total_found = len(discovered)
            if total_found == 0:
                self.stats_updated.emit(0, 0, 0, 0)
                self.finished_indexing.emit(True, "No supported images found.")
                return

            cached_map = self.db.get_cached_index_map(
                self.root_folders, self.model_key, self.rot_invariant
            )

            to_process: List[Tuple[str, str, int, float]] = []
            skipped = 0
            for path, root in discovered:
                if self._cancel_event.is_set():
                    self.finished_indexing.emit(False, "Scan cancelled.")
                    return
                try:
                    st = os.stat(path)
                    fsize = int(st.st_size)
                    mtime = float(st.st_mtime)
                except OSError as exc:
                    self.log_message.emit(f"Warning: cannot stat {path}: {exc}")
                    continue

                cached = cached_map.get(normalize_path(path))
                if (
                    cached is not None
                    and cached[2] == "ok"
                    and cached[0] == fsize
                    and abs(cached[1] - mtime) < 1e-3
                ):
                    skipped += 1
                else:
                    to_process.append((path, root, fsize, mtime))

            self.log_message.emit(
                f"Found {total_found} images ({skipped} cached & unchanged, {len(to_process)} to index)."
            )
            self.stats_updated.emit(total_found, skipped, 0, 0)
            self.progress.emit(skipped, total_found, "Checking cache...")

            if not to_process:
                elapsed = time.time() - t0
                self.finished_indexing.emit(
                    True,
                    f"All {total_found} images are up to date in cache ({elapsed:.1f}s).",
                )
                return

            # Load or reuse CLIP model
            embedder = self.embedder_cache.get(self.model_key)
            if embedder is None:
                embedder = ClipEmbedder(self.model_key)
                self.embedder_cache[self.model_key] = embedder
            embedder.ensure_loaded(log_fn=self.log_message.emit)
            if embedder._is_directml:
                dev_kind = "directml"
            elif embedder.device is not None and embedder.device.type == "cuda":
                dev_kind = "cuda"
            elif embedder.device is not None and embedder.device.type == "mps":
                dev_kind = "mps"
            else:
                dev_kind = "cpu"
            self.device_detected.emit(dev_kind, embedder.device_label)

            if self._explicit_batch_size:
                batch_size = self._explicit_batch_size
            elif embedder._is_directml:
                # Integrated GPUs on DirectML have smaller allocation heaps; keep batches lean
                if self.model_key == "ViT-L-14":
                    batch_size = 2 if self.rot_invariant else 4
                else:
                    batch_size = 3 if self.rot_invariant else 8
            elif embedder.is_gpu:
                batch_size = 12 if self.rot_invariant else 24
            else:
                batch_size = 4 if self.rot_invariant else 10

            newly_indexed = 0
            errors = 0
            done = skipped

            for start in range(0, len(to_process), batch_size):
                if self._wait_if_paused():
                    self.finished_indexing.emit(
                        False,
                        f"Cancelled after indexing {newly_indexed} image(s) (progress saved).",
                    )
                    return

                chunk = to_process[start : start + batch_size]
                pil_images: List[Image.Image] = []
                valid_records: List[ImageRecord] = []
                error_records: List[ImageRecord] = []

                for path, root, fsize, mtime in chunk:
                    if self._wait_if_paused():
                        self.finished_indexing.emit(
                            False,
                            f"Cancelled after indexing {newly_indexed} image(s) (progress saved).",
                        )
                        return
                    try:
                        rgb, w, h, fmt, exif_date = load_image_rgb(path)
                        metrics = compute_quality_metrics(rgb, w, h, fmt, exif_date)
                        # Shrink to a lightweight CLIP working copy immediately so we never hold
                        # multiple full-resolution 4800dpi TIFF buffers in RAM at once.
                        if max(w, h) > 384:
                            clip_img = rgb.copy()
                            clip_img.thumbnail((384, 384), Image.Resampling.LANCZOS)
                            rgb.close()
                        else:
                            clip_img = rgb

                        rec = ImageRecord(
                            path=path,
                            root_folder=root,
                            file_size=fsize,
                            mtime=mtime,
                            width=metrics.width,
                            height=metrics.height,
                            megapixels=metrics.megapixels,
                            format=metrics.format,
                            exif_date=metrics.exif_date,
                            sharpness=metrics.sharpness,
                            mean_luminance=metrics.mean_luminance,
                            shadow_clip_pct=metrics.shadow_clip_pct,
                            highlight_clip_pct=metrics.highlight_clip_pct,
                            exposure_warning=metrics.exposure_warning,
                            blur_warning=metrics.blur_warning,
                            model_name=self.model_key,
                            rot_invariant=self.rot_invariant,
                            status="ok",
                            indexed_at=time.time(),
                        )
                        pil_images.append(clip_img)
                        valid_records.append(rec)
                    except Exception as exc:
                        errors += 1
                        err_msg = f"{type(exc).__name__}: {exc}"
                        self.log_message.emit(
                            f"Unreadable/corrupted file skipped: {os.path.basename(path)} ({err_msg})"
                        )
                        error_records.append(
                            ImageRecord(
                                path=path,
                                root_folder=root,
                                file_size=fsize,
                                mtime=mtime,
                                model_name=self.model_key,
                                rot_invariant=self.rot_invariant,
                                status="error",
                                error_message=err_msg,
                                indexed_at=time.time(),
                            )
                        )

                if valid_records:
                    embeddings = embedder.embed_pil_batch(
                        pil_images,
                        rot_invariant=self.rot_invariant,
                        log_fn=self.log_message.emit,
                    )
                    for rec, emb in zip(valid_records, embeddings):
                        rec.embedding = emb
                    newly_indexed += len(valid_records)

                # Release PIL image memory immediately and periodically reclaim DirectML buffers
                for im in pil_images:
                    try:
                        im.close()
                    except Exception:
                        pass
                pil_images.clear()
                if embedder._is_directml and (newly_indexed % 32 < batch_size):
                    gc.collect()

                # Commit both valid and error records incrementally
                self.db.upsert_images_batch(valid_records + error_records)

                done += len(chunk)
                last_name = os.path.basename(chunk[-1][0])
                self.progress.emit(done, total_found, last_name)
                self.stats_updated.emit(total_found, skipped, newly_indexed, errors)

            elapsed = time.time() - t0
            summary = (
                f"Indexed {newly_indexed} new/modified image(s), skipped {skipped} cached, "
                f"{errors} error(s) in {elapsed:.1f}s ({embedder.device_label})."
            )
            self.log_message.emit(summary)
            self.finished_indexing.emit(True, summary)

        except Exception as exc:
            err = f"Indexing failed: {type(exc).__name__}: {exc}"
            self.log_message.emit(err)
            self.finished_indexing.emit(False, err)
