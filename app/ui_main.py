"""PyQt6 desktop interface for Photo Duplicate Finder."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections import OrderedDict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from PIL import Image
from PyQt6.QtCore import (
    QObject,
    QPointF,
    QRunnable,
    QSize,
    Qt,
    QThreadPool,
    pyqtSignal,
)
from PyQt6.QtGui import (
    QAction,
    QColor,
    QImage,
    QKeySequence,
    QPainter,
    QPixmap,
    QShortcut,
    QWheelEvent,
)
from PyQt6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFrame,
    QGraphicsPixmapItem,
    QGraphicsScene,
    QGraphicsView,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QSplitter,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from dater import (
    DateCandidate,
    DateClusterWorker,
    DateGroup,
    apply_date_to_records,
    format_short_date,
    parse_flexible_date,
    recompute_group_date_stats,
    undo_last_date_batch,
)
from db import Database
from file_ops import (
    apply_group_decisions,
    export_audit_history,
    undo_last_action,
)
from indexer import ClipEmbedder, IndexWorker, MODEL_SPECS, detect_compute_device
from matcher import (
    CandidateItem,
    ClusterWorker,
    DuplicateGroup,
    apply_ai_edit_tags_and_defaults,
    rerank_groups,
)
from quality import QualityWeights, format_file_size, load_image_rgb


# ---------------------------------------------------------------------------
# Async preview loading with LRU cache
# ---------------------------------------------------------------------------


def _pil_rgb_to_qimage(rgb: Image.Image) -> QImage:
    """Convert an 8-bit RGB PIL Image into a standalone QImage."""
    if rgb.mode != "RGB":
        rgb = rgb.convert("RGB")
    data = rgb.tobytes("raw", "RGB")
    w, h = rgb.size
    qimg = QImage(data, w, h, w * 3, QImage.Format.Format_RGB888)
    return qimg.copy()  # Detach from temporary Python bytes buffer


class _ImageLoadSignals(QObject):
    loaded = pyqtSignal(str, int, QImage, str)  # path, max_dim, qimage, error


class _ImageLoadTask(QRunnable):
    def __init__(self, path: str, max_dim: int) -> None:
        super().__init__()
        self.path = path
        self.max_dim = max_dim
        self.signals = _ImageLoadSignals()

    def run(self) -> None:
        try:
            rgb, w, h, _, _ = load_image_rgb(self.path)
            if self.max_dim > 0 and max(w, h) > self.max_dim:
                scale = self.max_dim / float(max(w, h))
                rgb = rgb.resize(
                    (max(1, int(w * scale)), max(1, int(h * scale))),
                    Image.Resampling.LANCZOS,
                )
            qimg = _pil_rgb_to_qimage(rgb)
            self.signals.loaded.emit(self.path, self.max_dim, qimg, "")
        except Exception as exc:
            self.signals.loaded.emit(self.path, self.max_dim, QImage(), str(exc))


class _DeviceProbeSignals(QObject):
    detected = pyqtSignal(str, str)  # kind, label


class _DeviceProbeTask(QRunnable):
    def __init__(self) -> None:
        super().__init__()
        self.signals = _DeviceProbeSignals()

    def run(self) -> None:
        kind, label = detect_compute_device()
        self.signals.detected.emit(kind, label)


class PreviewCache:
    """Bounded LRU cache for QPixmap previews."""

    def __init__(self, capacity: int = 120) -> None:
        self.capacity = capacity
        self._store: OrderedDict[Tuple[str, int], QPixmap] = OrderedDict()

    def get(self, path: str, max_dim: int) -> Optional[QPixmap]:
        key = (path, max_dim)
        pix = self._store.get(key)
        if pix is not None:
            self._store.move_to_end(key)
        return pix

    def put(self, path: str, max_dim: int, pixmap: QPixmap) -> None:
        key = (path, max_dim)
        self._store[key] = pixmap
        self._store.move_to_end(key)
        while len(self._store) > self.capacity:
            self._store.popitem(last=False)


# ---------------------------------------------------------------------------
# Synchronized zoom/pan image viewer
# ---------------------------------------------------------------------------


class SyncImageView(QGraphicsView):
    """QGraphicsView with aspect-preserving fit, wheel zoom, drag pan, and sync signals."""

    view_changed = pyqtSignal(float, float, float)  # zoom_multiplier, norm_cx, norm_cy
    inspect_requested = pyqtSignal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)
        self._pixmap_item = QGraphicsPixmapItem()
        self._pixmap_item.setTransformationMode(Qt.TransformationMode.SmoothTransformation)
        self._scene.addItem(self._pixmap_item)

        self._zoom_mult = 1.0  # 1.0 = fit to view
        self._has_pixmap = False
        self._orig_size: Tuple[int, int] = (0, 0)
        self._is_full_res = False
        self._pixel_100_mode = False
        self._suppress_emit = False
        self._dragging = False

        self.setRenderHints(
            QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform
        )
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setStyleSheet("background-color: #14161a;")
        self.setMinimumHeight(240)

        self.horizontalScrollBar().valueChanged.connect(self._on_scroll_changed)
        self.verticalScrollBar().valueChanged.connect(self._on_scroll_changed)

    def set_pixmap(
        self,
        pixmap: QPixmap,
        orig_size: Optional[Tuple[int, int]] = None,
        is_full_res: bool = False,
        preserve_100_view: bool = False,
    ) -> None:
        prev_cx, prev_cy = self.get_normalized_center() if (preserve_100_view and self._has_pixmap) else (0.5, 0.5)
        self._pixmap_item.setPixmap(pixmap)
        self._scene.setSceneRect(self._pixmap_item.boundingRect())
        self._has_pixmap = not pixmap.isNull()
        self._is_full_res = is_full_res
        if orig_size and orig_size[0] > 0 and orig_size[1] > 0:
            self._orig_size = orig_size
        elif self._has_pixmap:
            self._orig_size = (pixmap.width(), pixmap.height())

        if preserve_100_view and self._pixel_100_mode and self._has_pixmap:
            self.zoom_to_100_percent(prev_cx, prev_cy, emit=False)
        else:
            self.reset_zoom(emit=False)

    def get_normalized_center(self) -> Tuple[float, float]:
        if not self._has_pixmap:
            return (0.5, 0.5)
        rect = self._pixmap_item.boundingRect()
        if rect.isEmpty():
            return (0.5, 0.5)
        center_scene = self.mapToScene(self.viewport().rect().center())
        norm_cx = max(0.0, min(1.0, (center_scene.x() - rect.left()) / rect.width()))
        norm_cy = max(0.0, min(1.0, (center_scene.y() - rect.top()) / rect.height()))
        return (norm_cx, norm_cy)

    def set_placeholder_text(self, text: str) -> None:
        self._pixmap_item.setPixmap(QPixmap())
        self._has_pixmap = False
        self._scene.clear()
        self._pixmap_item = QGraphicsPixmapItem()
        self._pixmap_item.setTransformationMode(Qt.TransformationMode.SmoothTransformation)
        self._scene.addItem(self._pixmap_item)
        txt = self._scene.addText(text)
        txt.setDefaultTextColor(QColor("#9aa3b2"))
        self._scene.setSceneRect(txt.boundingRect())

    def _fit_scale(self) -> float:
        rect = self._pixmap_item.boundingRect()
        if rect.isEmpty():
            return 1.0
        vp = self.viewport().size()
        if vp.width() <= 2 or vp.height() <= 2:
            return 1.0
        return min(vp.width() / rect.width(), vp.height() / rect.height())

    def reset_zoom(self, emit: bool = True) -> None:
        if not self._has_pixmap:
            return
        self._suppress_emit = True
        try:
            self._pixel_100_mode = False
            self._zoom_mult = 1.0
            self.resetTransform()
            fit = self._fit_scale()
            self.scale(fit, fit)
            self.centerOn(self._pixmap_item.boundingRect().center())
        finally:
            self._suppress_emit = False
        if emit:
            self._emit_sync_state()

    def zoom_to_100_percent(
        self, norm_cx: float = 0.5, norm_cy: float = 0.5, emit: bool = False
    ) -> None:
        """Zoom to true 100% (1 screen pixel = 1 original image pixel)."""
        if not self._has_pixmap:
            return
        rect = self._pixmap_item.boundingRect()
        if rect.isEmpty():
            return
        self._suppress_emit = True
        try:
            self._pixel_100_mode = True
            if self._is_full_res or self._orig_size[0] <= 0:
                pixel_scale = 1.0
            else:
                pixel_scale = self._orig_size[0] / max(1.0, rect.width())
            fit = max(1e-6, self._fit_scale())
            self._zoom_mult = pixel_scale / fit
            self.resetTransform()
            self.scale(pixel_scale, pixel_scale)
            target = QPointF(
                rect.left() + norm_cx * rect.width(),
                rect.top() + norm_cy * rect.height(),
            )
            self.centerOn(target)
        finally:
            self._suppress_emit = False
        if emit:
            self._emit_sync_state()

    def pan_to_normalized(self, norm_cx: float, norm_cy: float) -> None:
        """Sync pan position without altering this viewer's current zoom scale."""
        if not self._has_pixmap:
            return
        rect = self._pixmap_item.boundingRect()
        if rect.isEmpty():
            return
        self._suppress_emit = True
        try:
            target = QPointF(
                rect.left() + norm_cx * rect.width(),
                rect.top() + norm_cy * rect.height(),
            )
            self.centerOn(target)
        finally:
            self._suppress_emit = False

    def apply_synced_view(self, zoom_mult: float, norm_cx: float, norm_cy: float) -> None:
        if not self._has_pixmap:
            return
        self._suppress_emit = True
        try:
            self._zoom_mult = max(1.0, min(12.0, zoom_mult))
            self.resetTransform()
            scale = self._fit_scale() * self._zoom_mult
            self.scale(scale, scale)
            rect = self._pixmap_item.boundingRect()
            target = QPointF(
                rect.left() + norm_cx * rect.width(),
                rect.top() + norm_cy * rect.height(),
            )
            self.centerOn(target)
        finally:
            self._suppress_emit = False

    def _emit_sync_state(self) -> None:
        if self._suppress_emit or not self._has_pixmap:
            return
        rect = self._pixmap_item.boundingRect()
        if rect.isEmpty():
            return
        center_scene = self.mapToScene(self.viewport().rect().center())
        norm_cx = max(0.0, min(1.0, (center_scene.x() - rect.left()) / rect.width()))
        norm_cy = max(0.0, min(1.0, (center_scene.y() - rect.top()) / rect.height()))
        self.view_changed.emit(self._zoom_mult, norm_cx, norm_cy)

    def _on_scroll_changed(self) -> None:
        if not self._suppress_emit and (self._pixel_100_mode or self._zoom_mult > 1.001):
            self._emit_sync_state()

    def wheelEvent(self, event: QWheelEvent) -> None:
        if not self._has_pixmap:
            super().wheelEvent(event)
            return
        delta = event.angleDelta().y()
        if delta == 0:
            return
        self._pixel_100_mode = False
        factor = 1.2 if delta > 0 else (1.0 / 1.2)
        new_mult = max(1.0, min(12.0, self._zoom_mult * factor))
        if abs(new_mult - self._zoom_mult) < 1e-4:
            event.accept()
            return
        self._suppress_emit = True
        try:
            step = new_mult / self._zoom_mult
            self._zoom_mult = new_mult
            if self._zoom_mult <= 1.001:
                self.resetTransform()
                fit = self._fit_scale()
                self.scale(fit, fit)
                self.centerOn(self._pixmap_item.boundingRect().center())
            else:
                self.scale(step, step)
        finally:
            self._suppress_emit = False
        self._emit_sync_state()
        event.accept()

    def mouseDoubleClickEvent(self, event) -> None:
        self.inspect_requested.emit()
        super().mouseDoubleClickEvent(event)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if self._has_pixmap and self._zoom_mult <= 1.001:
            self.reset_zoom(emit=False)


# ---------------------------------------------------------------------------
# Full-resolution lightbox dialog
# ---------------------------------------------------------------------------


class FullResDialog(QDialog):
    """Full-resolution inspector dialog for a single candidate image."""

    def __init__(self, candidate: CandidateItem, parent=None) -> None:
        super().__init__(parent)
        self.candidate = candidate
        rec = candidate.record
        self.setWindowTitle(f"Full-Res Inspector — {rec.filename}")
        self.resize(1100, 800)

        layout = QVBoxLayout(self)
        header = QHBoxLayout()
        info = QLabel(
            f"<b>{rec.filename}</b> &nbsp;|&nbsp; {rec.width}×{rec.height} ({rec.megapixels:.2f} MP) "
            f"&nbsp;|&nbsp; {rec.format} • {format_file_size(rec.file_size)} "
            f"&nbsp;|&nbsp; Sharpness: {rec.sharpness:.1f} "
            f"&nbsp;|&nbsp; Lum: {rec.mean_luminance:.0f} "
            f"(Sh {rec.shadow_clip_pct:.1f}% / Hi {rec.highlight_clip_pct:.1f}%)"
        )
        info.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        header.addWidget(info, 1)

        btn_fit = QPushButton("Fit")
        btn_100 = QPushButton("100% (1:1)")
        btn_close = QPushButton("Close")
        header.addWidget(btn_fit)
        header.addWidget(btn_100)
        header.addWidget(btn_close)
        layout.addLayout(header)

        self.viewer = SyncImageView(self)
        layout.addWidget(self.viewer, 1)

        btn_fit.clicked.connect(lambda: self.viewer.reset_zoom(emit=False))
        btn_100.clicked.connect(self._zoom_100)
        btn_close.clicked.connect(self.accept)

        try:
            rgb, _, _, _, _ = load_image_rgb(rec.path)
            pix = QPixmap.fromImage(_pil_rgb_to_qimage(rgb))
            self.viewer.set_pixmap(pix)
        except Exception as exc:
            self.viewer.set_placeholder_text(f"Unable to load full-resolution image:\n{exc}")

    def _zoom_100(self) -> None:
        self.viewer.resetTransform()
        self.viewer._zoom_mult = 1.0 / max(1e-6, self.viewer._fit_scale())


# ---------------------------------------------------------------------------
# Unified Settings Dialog
# ---------------------------------------------------------------------------


class SettingsDialog(QDialog):
    """Consolidated settings for AI engine, match sensitivity, ranking weights, and safe removal."""

    def __init__(
        self,
        model_key: str,
        rot_invariant: bool,
        threshold: float,
        weights: QualityWeights,
        removal_mode: str,
        quarantine_dir: str,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Settings — Photo & Slide Duplicate Finder")
        self.setMinimumWidth(520)

        layout = QVBoxLayout(self)
        layout.setSpacing(12)

        # --- Section 1: Matching & AI Engine ---
        grp_match = QGroupBox("Matching & AI Engine")
        grp_match.setStyleSheet(
            "QGroupBox { font-weight:700; border:1px solid #30363d; border-radius:6px; margin-top:8px; padding-top:10px; }"
            "QGroupBox::title { subcontrol-origin:margin; left:10px; padding:0 4px; color:#79c0ff; }"
        )
        m_lay = QVBoxLayout(grp_match)
        m_lay.setSpacing(8)

        model_row = QHBoxLayout()
        model_row.addWidget(QLabel("Vision Model:"))
        self.combo_model = QComboBox()
        for key, spec in MODEL_SPECS.items():
            self.combo_model.addItem(spec.label, key)
        idx = self.combo_model.findData(model_key)
        if idx >= 0:
            self.combo_model.setCurrentIndex(idx)
        model_row.addWidget(self.combo_model, 1)
        m_lay.addLayout(model_row)

        self.chk_rot = QCheckBox("Match sideways or upside-down scans (90°/180°/270° — slower)")
        self.chk_rot.setChecked(rot_invariant)
        m_lay.addWidget(self.chk_rot)

        thr_header = QHBoxLayout()
        thr_header.addWidget(QLabel("Match Sensitivity (Cosine Similarity):"))
        self.lbl_thr_val = QLabel(f"{threshold:.2f}")
        self.lbl_thr_val.setStyleSheet("font-weight:700; color:#79c0ff;")
        thr_header.addWidget(self.lbl_thr_val)
        thr_header.addStretch(1)
        m_lay.addLayout(thr_header)

        thr_row = QHBoxLayout()
        lbl_loose = QLabel("Looser\n(crops/re-scans)")
        lbl_loose.setStyleSheet("color:#8b949e; font-size:11px;")
        self.slider_thr = QSlider(Qt.Orientation.Horizontal)
        self.slider_thr.setRange(82, 98)
        self.slider_thr.setValue(int(round(threshold * 100)))
        self.slider_thr.valueChanged.connect(
            lambda v: self.lbl_thr_val.setText(f"{v / 100.0:.2f}")
        )
        lbl_strict = QLabel("Stricter\n(near-exact)")
        lbl_strict.setAlignment(Qt.AlignmentFlag.AlignRight)
        lbl_strict.setStyleSheet("color:#8b949e; font-size:11px;")
        thr_row.addWidget(lbl_loose)
        thr_row.addWidget(self.slider_thr, 1)
        thr_row.addWidget(lbl_strict)
        m_lay.addLayout(thr_row)

        preset_row = QHBoxLayout()
        for text, val in (("Strict (0.95)", 95), ("Balanced (0.90)", 90), ("Loose (0.84)", 84)):
            b = QPushButton(text)
            b.clicked.connect(lambda _=False, v=val: self.slider_thr.setValue(v))
            preset_row.addWidget(b)
        m_lay.addLayout(preset_row)
        layout.addWidget(grp_match)

        # --- Section 2: Best Photo Ranking ---
        grp_rank = QGroupBox("Best Photo Ranking (Quality Weights)")
        grp_rank.setStyleSheet(
            "QGroupBox { font-weight:700; border:1px solid #30363d; border-radius:6px; margin-top:8px; padding-top:10px; }"
            "QGroupBox::title { subcontrol-origin:margin; left:10px; padding:0 4px; color:#7ee787; }"
        )
        r_lay = QVBoxLayout(grp_rank)
        r_lay.setSpacing(6)

        self._sliders: Dict[str, Tuple[QSlider, QLabel]] = {}
        for key, label, val in (
            ("resolution", "Resolution / Higher DPI", int(round(weights.resolution * 100))),
            ("sharpness", "Sharpness (Focus)", int(round(weights.sharpness * 100))),
            ("exposure", "Exposure & Tonal Balance", int(round(weights.exposure * 100))),
        ):
            row = QHBoxLayout()
            lbl = QLabel(label)
            lbl.setMinimumWidth(175)
            slider = QSlider(Qt.Orientation.Horizontal)
            slider.setRange(0, 100)
            slider.setValue(val)
            val_lbl = QLabel(f"{val}%")
            val_lbl.setMinimumWidth(42)
            val_lbl.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            slider.valueChanged.connect(lambda v, l=val_lbl: l.setText(f"{v}%"))
            row.addWidget(lbl)
            row.addWidget(slider, 1)
            row.addWidget(val_lbl)
            r_lay.addLayout(row)
            self._sliders[key] = (slider, val_lbl)

        btn_reset = QPushButton("Reset Ranking to Defaults (55 / 25 / 20)")
        btn_reset.clicked.connect(self._reset_weights)
        r_lay.addWidget(btn_reset)
        layout.addWidget(grp_rank)

        # --- Section 3: Safe Removal & Storage ---
        grp_rem = QGroupBox("Safe File Removal")
        grp_rem.setStyleSheet(
            "QGroupBox { font-weight:700; border:1px solid #30363d; border-radius:6px; margin-top:8px; padding-top:10px; }"
            "QGroupBox::title { subcontrol-origin:margin; left:10px; padding:0 4px; color:#ffd480; }"
        )
        rem_lay = QVBoxLayout(grp_rem)
        rem_lay.setSpacing(6)

        self.combo_removal = QComboBox()
        self.combo_removal.addItem("Move to Quarantine Folder (Safe, Undoable)", "quarantine")
        self.combo_removal.addItem("Move to OS Recycle Bin / Trash", "trash")
        r_idx = self.combo_removal.findData(removal_mode)
        if r_idx >= 0:
            self.combo_removal.setCurrentIndex(r_idx)
        self.combo_removal.currentIndexChanged.connect(self._sync_quarantine_enabled)
        rem_lay.addWidget(self.combo_removal)

        q_row = QHBoxLayout()
        self.edit_quarantine = QLineEdit(quarantine_dir)
        self.btn_browse_q = QPushButton("Browse…")
        self.btn_browse_q.clicked.connect(self._browse_quarantine)
        q_row.addWidget(QLabel("Quarantine Folder:"))
        q_row.addWidget(self.edit_quarantine, 1)
        q_row.addWidget(self.btn_browse_q)
        rem_lay.addLayout(q_row)
        self._sync_quarantine_enabled()
        layout.addWidget(grp_rem)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _reset_weights(self) -> None:
        self._sliders["resolution"][0].setValue(55)
        self._sliders["sharpness"][0].setValue(25)
        self._sliders["exposure"][0].setValue(20)

    def _sync_quarantine_enabled(self) -> None:
        is_q = self.combo_removal.currentData() == "quarantine"
        self.edit_quarantine.setEnabled(is_q)
        self.btn_browse_q.setEnabled(is_q)

    def _browse_quarantine(self) -> None:
        folder = QFileDialog.getExistingDirectory(
            self, "Select Quarantine / Staging Folder", self.edit_quarantine.text()
        )
        if folder:
            self.edit_quarantine.setText(os.path.abspath(folder))

    def get_values(self) -> dict:
        return {
            "model_key": self.combo_model.currentData(),
            "rot_invariant": self.chk_rot.isChecked(),
            "threshold": self.slider_thr.value() / 100.0,
            "weights": QualityWeights(
                resolution=self._sliders["resolution"][0].value() / 100.0,
                sharpness=self._sliders["sharpness"][0].value() / 100.0,
                exposure=self._sliders["exposure"][0].value() / 100.0,
            ),
            "removal_mode": self.combo_removal.currentData(),
            "quarantine_dir": self.edit_quarantine.text().strip(),
        }


# ---------------------------------------------------------------------------
# Candidate Card Widget
# ---------------------------------------------------------------------------


class CandidateCard(QFrame):
    """Displays one candidate photo, its quality badges/metrics, and Keep/Remove toggle."""

    decision_toggled = pyqtSignal(object)  # CandidateItem
    view_changed = pyqtSignal(object, float, float, float)  # card, zoom, cx, cy
    inspect_requested = pyqtSignal(object)  # CandidateItem
    zoom_100_requested = pyqtSignal(object)  # CandidateCard

    def __init__(self, candidate: CandidateItem, index_num: int, parent=None) -> None:
        super().__init__(parent)
        self.candidate = candidate
        self.index_num = index_num
        self.setObjectName("candidateCard")
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

        rec = candidate.record
        root = QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(6)

        # --- Prominent Filename Header ---
        fname_lbl = QLabel(rec.filename)
        fname_lbl.setToolTip(rec.path)
        fname_lbl.setStyleSheet(
            "color:#f0f6fc; font-size:15px; font-weight:700; padding:0px 2px;"
        )
        fname_lbl.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        fname_lbl.setWordWrap(False)
        fname_lbl.setMinimumWidth(80)
        root.addWidget(fname_lbl)

        # --- Top Badges Row ---
        badge_row = QHBoxLayout()
        badge_row.setSpacing(6)

        rank_text = f"#{index_num} ★ BEST" if candidate.is_best else f"#{index_num}"
        rank_lbl = QLabel(rank_text)
        rank_lbl.setStyleSheet(
            "background:#1f6f43; color:#eafff2; font-weight:700; padding:2px 8px; border-radius:4px;"
            if candidate.is_best
            else "background:#2d333b; color:#c9d1d9; font-weight:600; padding:2px 8px; border-radius:4px;"
        )
        badge_row.addWidget(rank_lbl)

        if candidate.role_tag == "ai_edit":
            role_lbl = QLabel("✦ AI EDIT")
            role_lbl.setToolTip("Detected _AIEdit filename — paired original is also kept by default.")
            role_lbl.setStyleSheet(
                "background:#4b2b7a; color:#ebd9ff; font-weight:700; padding:2px 7px; border-radius:4px; font-size:11px;"
            )
            badge_row.addWidget(role_lbl)
        elif candidate.role_tag == "original":
            role_lbl = QLabel("◈ ORIGINAL")
            role_lbl.setToolTip("Original file matching an _AIEdit image — kept by default.")
            role_lbl.setStyleSheet(
                "background:#174f5c; color:#b8f3ff; font-weight:700; padding:2px 7px; border-radius:4px; font-size:11px;"
            )
            badge_row.addWidget(role_lbl)

        score_lbl = QLabel(f"Score {candidate.quality_score:.1f}")
        score_lbl.setStyleSheet(
            "background:#21262d; color:#8b949e; padding:2px 6px; border-radius:4px; font-size:11px;"
        )
        badge_row.addWidget(score_lbl)

        sim_text = (
            "Anchor"
            if candidate.is_best
            else f"{candidate.similarity * 100:.1f}% match"
        )
        sim_lbl = QLabel(sim_text)
        sim_lbl.setStyleSheet(
            "background:#1c324a; color:#79c0ff; padding:2px 6px; border-radius:4px; font-size:11px;"
        )
        badge_row.addWidget(sim_lbl)

        if rec.exposure_warning:
            exp_warn = QLabel(f"⚠ {rec.exposure_warning}")
            exp_warn.setStyleSheet(
                "background:#5a3712; color:#ffd480; padding:2px 6px; border-radius:4px; font-size:11px; font-weight:600;"
            )
            badge_row.addWidget(exp_warn)

        if rec.blur_warning:
            blur_warn = QLabel("⚠ Soft/Blurry")
            blur_warn.setStyleSheet(
                "background:#5c1f24; color:#ffb4b8; padding:2px 6px; border-radius:4px; font-size:11px; font-weight:600;"
            )
            badge_row.addWidget(blur_warn)

        badge_row.addStretch(1)
        root.addLayout(badge_row)

        # --- Image Viewer ---
        self.viewer = SyncImageView(self)
        self.viewer.set_placeholder_text("Loading preview...")
        self.viewer.view_changed.connect(
            lambda z, cx, cy: self.view_changed.emit(self, z, cx, cy)
        )
        self.viewer.inspect_requested.connect(
            lambda: self.inspect_requested.emit(self.candidate)
        )
        root.addWidget(self.viewer, 1)

        # --- Metrics Grid ---
        metrics = QGridLayout()
        metrics.setHorizontalSpacing(10)
        metrics.setVerticalSpacing(2)

        res_val = QLabel(f"{rec.width}×{rec.height}  ({rec.megapixels:.2f} MP)")
        res_val.setStyleSheet("color:#e6edf3; font-weight:600; font-size:12px;")

        sharp_color = "#ff9b9e" if rec.blur_warning else "#e6edf3"
        sharp_val = QLabel(f"{rec.sharpness:.1f}")
        sharp_val.setStyleSheet(f"color:{sharp_color}; font-weight:600; font-size:12px;")

        exp_color = "#ffd480" if rec.exposure_warning else "#e6edf3"
        exp_val = QLabel(
            f"Lum {rec.mean_luminance:.0f}/255  •  Sh {rec.shadow_clip_pct:.1f}% / Hi {rec.highlight_clip_pct:.1f}%"
        )
        exp_val.setStyleSheet(f"color:{exp_color}; font-size:12px;")

        meta_parts = [rec.format or "IMG", format_file_size(rec.file_size)]
        if rec.exif_date:
            meta_parts.append(f"Taken {rec.exif_date}")
        elif rec.mtime > 0:
            mod_str = datetime.fromtimestamp(rec.mtime).strftime("%Y-%m-%d")
            meta_parts.append(f"Mod {mod_str}")
        meta_val = QLabel("  •  ".join(meta_parts))
        meta_val.setStyleSheet("color:#9aa3b2; font-size:11px;")

        lbl_style = "color:#8b949e; font-size:11px;"
        l1 = QLabel("Resolution:")
        l1.setStyleSheet(lbl_style)
        l2 = QLabel("Sharpness:")
        l2.setStyleSheet(lbl_style)
        l3 = QLabel("Exposure:")
        l3.setStyleSheet(lbl_style)
        l4 = QLabel("Format/Info:")
        l4.setStyleSheet(lbl_style)

        metrics.addWidget(l1, 0, 0)
        metrics.addWidget(res_val, 0, 1)
        metrics.addWidget(l2, 0, 2)
        metrics.addWidget(sharp_val, 0, 3)
        metrics.addWidget(l3, 1, 0)
        metrics.addWidget(exp_val, 1, 1, 1, 3)
        metrics.addWidget(l4, 2, 0)
        metrics.addWidget(meta_val, 2, 1, 1, 3)
        metrics.setColumnStretch(1, 1)
        root.addLayout(metrics)

        # --- Folder Path & Utility Row ---
        path_row = QHBoxLayout()
        parent_dir = os.path.dirname(rec.path)
        path_lbl = QLabel(parent_dir)
        path_lbl.setToolTip(rec.path)
        path_lbl.setStyleSheet("color:#7d8590; font-size:11px;")
        path_lbl.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        path_lbl.setWordWrap(False)
        path_lbl.setMinimumWidth(60)
        path_row.addWidget(path_lbl, 1)

        btn_100 = QPushButton("100%")
        btn_100.setToolTip("Zoom all images in this group to true 100% (1:1 pixels) to compare resolution")
        btn_100.setFixedHeight(24)
        btn_100.clicked.connect(lambda: self.zoom_100_requested.emit(self))
        path_row.addWidget(btn_100)

        btn_inspect = QPushButton("1:1")
        btn_inspect.setToolTip("Open full-resolution lightbox inspector (or double-click image)")
        btn_inspect.setFixedHeight(24)
        btn_inspect.clicked.connect(lambda: self.inspect_requested.emit(self.candidate))
        path_row.addWidget(btn_inspect)

        btn_reveal = QPushButton("Folder")
        btn_reveal.setToolTip("Reveal file in system file explorer")
        btn_reveal.setFixedHeight(24)
        btn_reveal.clicked.connect(self._reveal_in_explorer)
        path_row.addWidget(btn_reveal)
        root.addLayout(path_row)

        # --- Keep / Remove Toggle Button ---
        self.btn_decision = QPushButton()
        self.btn_decision.setFixedHeight(34)
        self.btn_decision.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_decision.clicked.connect(self._on_toggle_clicked)
        root.addWidget(self.btn_decision)

        self.refresh_decision_style()

    def _on_toggle_clicked(self) -> None:
        self.candidate.decision = (
            "remove" if self.candidate.decision == "keep" else "keep"
        )
        self.refresh_decision_style()
        self.decision_toggled.emit(self.candidate)

    def refresh_decision_style(self) -> None:
        shortcut_hint = f" [{self.index_num}]" if self.index_num <= 9 else ""
        if self.candidate.decision == "keep":
            self.btn_decision.setText(f"✓  KEEP{shortcut_hint}")
            self.btn_decision.setStyleSheet(
                "QPushButton { background:#1e6f42; color:#ffffff; font-weight:700; "
                "border:1px solid #2ea043; border-radius:6px; }"
                "QPushButton:hover { background:#238636; }"
            )
            self.setStyleSheet(
                "#candidateCard { background:#1b1f26; border:2px solid #2ea043; border-radius:8px; }"
            )
        else:
            self.btn_decision.setText(f"✕  REMOVE{shortcut_hint}")
            self.btn_decision.setStyleSheet(
                "QPushButton { background:#6e2429; color:#ffdce0; font-weight:700; "
                "border:1px solid #a83840; border-radius:6px; }"
                "QPushButton:hover { background:#8b2d34; }"
            )
            self.setStyleSheet(
                "#candidateCard { background:#1b1f26; border:2px solid #59262a; border-radius:8px; }"
            )

    def _reveal_in_explorer(self) -> None:
        path = self.candidate.path
        if not os.path.exists(path):
            return
        try:
            if sys.platform == "win32":
                subprocess.Popen(["explorer", "/select,", os.path.normpath(path)])
            elif sys.platform == "darwin":
                subprocess.Popen(["open", "-R", path])
            else:
                subprocess.Popen(["xdg-open", os.path.dirname(path)])
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Main Application Window
# ---------------------------------------------------------------------------


DARK_STYLESHEET = """
QMainWindow, QDialog {
    background-color: #111317;
    color: #e6edf3;
}
QWidget {
    color: #e6edf3;
    font-family: "Segoe UI", "Inter", sans-serif;
    font-size: 13px;
}
QPushButton {
    background-color: #21262d;
    color: #e6edf3;
    border: 1px solid #30363d;
    border-radius: 5px;
    padding: 5px 11px;
}
QPushButton:hover {
    background-color: #30363d;
    border-color: #8b949e;
}
QPushButton:disabled {
    background-color: #16181d;
    color: #6e7681;
    border-color: #21262d;
}
QPushButton#primaryBtn {
    background-color: #1f6feb;
    border-color: #388bfd;
    color: #ffffff;
    font-weight: 600;
}
QPushButton#primaryBtn:hover {
    background-color: #388bfd;
}
QPushButton#dangerBtn {
    background-color: #8b2d34;
    border-color: #b53f48;
    color: #ffffff;
    font-weight: 600;
}
QPushButton#dangerBtn:hover {
    background-color: #a83840;
}
QComboBox, QLineEdit, QPlainTextEdit, QListWidget {
    background-color: #161b22;
    color: #e6edf3;
    border: 1px solid #30363d;
    border-radius: 5px;
    padding: 4px 6px;
}
QListWidget::item {
    padding: 7px 6px;
    border-bottom: 1px solid #21262d;
}
QListWidget::item:selected {
    background-color: #1f3a5f;
    color: #ffffff;
}
QProgressBar {
    background-color: #161b22;
    border: 1px solid #30363d;
    border-radius: 4px;
    text-align: center;
    height: 18px;
}
QProgressBar::chunk {
    background-color: #238636;
    border-radius: 3px;
}
QScrollArea {
    border: none;
    background-color: #111317;
}
QSplitter::handle {
    background-color: #21262d;
}
QTabWidget::pane {
    border: 1px solid #30363d;
    border-radius: 6px;
    background-color: #111317;
    padding: 6px;
}
QTabBar::tab {
    background-color: #161b22;
    color: #9aa3b2;
    border: 1px solid #30363d;
    border-bottom: none;
    border-top-left-radius: 6px;
    border-top-right-radius: 6px;
    padding: 7px 18px;
    margin-right: 4px;
    font-weight: 600;
}
QTabBar::tab:selected {
    background-color: #1f3a5f;
    color: #ffffff;
    border-color: #388bfd;
}
QTabBar::tab:hover:!selected {
    background-color: #21262d;
    color: #e6edf3;
}
"""


# ---------------------------------------------------------------------------
# Date Photos Tab Widgets
# ---------------------------------------------------------------------------


class DatePhotoCard(QFrame):
    """Compact photo card inside an Event Date Group with selection checkbox and date badge."""

    selection_changed = pyqtSignal()
    inspect_requested = pyqtSignal(object)  # DateCandidate

    def __init__(self, item: DateCandidate, parent=None) -> None:
        super().__init__(parent)
        self.item = item
        self.setObjectName("dateCard")
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

        rec = item.record
        lay = QVBoxLayout(self)
        lay.setContentsMargins(8, 8, 8, 8)
        lay.setSpacing(5)

        # Prominent filename
        fname = QLabel(rec.filename)
        fname.setToolTip(rec.path)
        fname.setStyleSheet("color:#f0f6fc; font-size:13px; font-weight:700;")
        fname.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        lay.addWidget(fname)

        # Date status badge
        self.lbl_badge = QLabel()
        lay.addWidget(self.lbl_badge)

        # Thumbnail preview
        self.lbl_thumb = QLabel("Loading...")
        self.lbl_thumb.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_thumb.setFixedHeight(190)
        self.lbl_thumb.setStyleSheet("background:#14161a; color:#8b949e; border-radius:4px;")
        self.lbl_thumb.setCursor(Qt.CursorShape.PointingHandCursor)
        self.lbl_thumb.mouseDoubleClickEvent = lambda _ev: self.inspect_requested.emit(self.item)
        lay.addWidget(self.lbl_thumb)

        # Folder hint
        parent_lbl = QLabel(os.path.dirname(rec.path))
        parent_lbl.setToolTip(rec.path)
        parent_lbl.setStyleSheet("color:#7d8590; font-size:11px;")
        lay.addWidget(parent_lbl)

        # Checkbox to include/exclude from date write
        self.chk_select = QCheckBox("Apply date to this photo")
        self.chk_select.setChecked(item.selected)
        self.chk_select.toggled.connect(self._on_toggled)
        lay.addWidget(self.chk_select)

        self.refresh_badge_and_style()

    def set_pixmap(self, pix: QPixmap) -> None:
        scaled = pix.scaled(
            QSize(320, 186),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.lbl_thumb.setPixmap(scaled)

    def _on_toggled(self, checked: bool) -> None:
        self.item.selected = checked
        self.refresh_badge_and_style()
        self.selection_changed.emit()

    def set_selected(self, checked: bool) -> None:
        self.chk_select.blockSignals(True)
        self.chk_select.setChecked(checked)
        self.chk_select.blockSignals(False)
        self.item.selected = checked
        self.refresh_badge_and_style()

    def refresh_badge_and_style(self) -> None:
        if self.item.needs_date:
            raw = f" (was {self.item.record.exif_date[:10]})" if self.item.record.exif_date else ""
            self.lbl_badge.setText(f"⚠ NEEDS DATE{raw}")
            self.lbl_badge.setStyleSheet(
                "background:#5a3712; color:#ffd480; font-weight:700; padding:4px 8px; border-radius:4px; font-size:13px;"
            )
        elif self.item.is_date_outlier:
            self.lbl_badge.setText(f"⚠ OUTLIER: {self.item.short_date}")
            self.lbl_badge.setStyleSheet(
                "background:#8b2d34; color:#ffe3e6; font-weight:700; padding:4px 8px; border-radius:4px; font-size:13px;"
            )
        else:
            self.lbl_badge.setText(f"✓ {self.item.short_date}")
            self.lbl_badge.setStyleSheet(
                "background:#1f6f43; color:#eafff2; font-weight:700; padding:4px 8px; border-radius:4px; font-size:13px;"
            )

        if self.item.selected:
            border = "#388bfd"
        elif self.item.is_date_outlier:
            border = "#d9534f"
        else:
            border = "#2d333b"
        self.setStyleSheet(
            f"#dateCard {{ background:#1b1f26; border:2px solid {border}; border-radius:8px; }}"
        )


class DatePhotosTab(QWidget):
    """Second tab for grouping scanned photos by event and batch-applying EXIF + file dates."""

    THUMB_MAX_DIM = 420

    def __init__(self, main_window: "MainWindow") -> None:
        super().__init__(main_window)
        self.main_window = main_window
        self.date_groups: List[DateGroup] = []
        self.filtered_groups: List[DateGroup] = []
        self.active_group: Optional[DateGroup] = None
        self.active_cards: List[DatePhotoCard] = []
        self._worker: Optional[DateClusterWorker] = None
        self._pending_cards: Dict[str, List[DatePhotoCard]] = {}

        self._build_ui()

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(2, 2, 2, 2)
        outer.setSpacing(8)

        # --- Top Event Grouping Bar ---
        bar_frame = QFrame()
        bar_frame.setStyleSheet(
            "QFrame { background:#161b22; border:1px solid #30363d; border-radius:8px; }"
            "QLabel { border:none; background:transparent; }"
        )
        bar = QHBoxLayout(bar_frame)
        bar.setContentsMargins(10, 8, 10, 8)
        bar.setSpacing(8)

        bar.addWidget(QLabel("Grouping:"))
        self.combo_mode = QComboBox()
        self.combo_mode.addItem("Events With Undated Photos (Suggest + Manual)", "undated")
        self.combo_mode.addItem("Only Groups With Suggested Dates", "mixed")
        self.combo_mode.addItem("All Visual Events (Include Already Dated)", "all")
        bar.addWidget(self.combo_mode)

        bar.addWidget(QLabel("Event Match:"))
        self.combo_event_sim = QComboBox()
        self.combo_event_sim.addItem("Tight Event (0.82)", 0.82)
        self.combo_event_sim.addItem("Balanced Event (0.76)", 0.76)
        self.combo_event_sim.addItem("Loose Event (0.70)", 0.70)
        self.combo_event_sim.addItem("Very Loose Event (0.64)", 0.64)
        self.combo_event_sim.setCurrentIndex(1)
        bar.addWidget(self.combo_event_sim)

        bar.addWidget(QLabel("Undated if year ≥"))
        self.spin_bogus_year = QSpinBox()
        self.spin_bogus_year.setRange(1900, 2100)
        self.spin_bogus_year.setValue(datetime.now().year)
        self.spin_bogus_year.setToolTip(
            "Photos with no EXIF date OR a year at or above this value are flagged as 'Needs Date'."
        )
        bar.addWidget(self.spin_bogus_year)

        bar.addStretch(1)

        self.btn_build = QPushButton("▶ Find Event Groups")
        self.btn_build.setObjectName("primaryBtn")
        self.btn_build.setToolTip("Cluster already-scanned photos into visual events using cached CLIP embeddings")
        self.btn_build.clicked.connect(self._on_build_date_groups)
        bar.addWidget(self.btn_build)

        outer.addWidget(bar_frame)

        # --- Main Splitter ---
        splitter = QSplitter(Qt.Orientation.Horizontal)

        # Left Navigator
        nav_w = QWidget()
        nav_l = QVBoxLayout(nav_w)
        nav_l.setContentsMargins(0, 0, 0, 0)
        nav_l.setSpacing(6)

        self.combo_filter = QComboBox()
        self.combo_filter.addItems(
            [
                "All Events",
                "Has Date Conflict / Outliers",
                "Has Suggested Date",
                "Needs Manual Date",
                "Done",
            ]
        )
        self.combo_filter.currentIndexChanged.connect(self._refresh_list)
        nav_l.addWidget(self.combo_filter)

        self.edit_search = QLineEdit()
        self.edit_search.setPlaceholderText("Filter events by filename or date...")
        self.edit_search.textChanged.connect(self._refresh_list)
        nav_l.addWidget(self.edit_search)

        self.list_events = QListWidget()
        self.list_events.currentRowChanged.connect(self._on_event_selected)
        nav_l.addWidget(self.list_events, 1)

        self.lbl_stats = QLabel("Click 'Find Event Groups' after scanning folders.")
        self.lbl_stats.setStyleSheet("color:#8b949e; font-size:12px; padding:2px;")
        nav_l.addWidget(self.lbl_stats)

        nav_w.setMinimumWidth(300)
        nav_w.setMaximumWidth(450)
        splitter.addWidget(nav_w)

        # Right Stage
        stage_w = QWidget()
        stage_l = QVBoxLayout(stage_w)
        stage_l.setContentsMargins(0, 0, 0, 0)
        stage_l.setSpacing(8)

        # Suggested dates + decade quick-pick row
        sugg_frame = QFrame()
        sugg_frame.setStyleSheet(
            "QFrame { background:#161b22; border:1px solid #30363d; border-radius:8px; }"
            "QLabel { border:none; background:transparent; }"
        )
        sugg_v = QVBoxLayout(sugg_frame)
        sugg_v.setContentsMargins(10, 8, 10, 8)
        sugg_v.setSpacing(6)

        self.sugg_row = QHBoxLayout()
        self.sugg_row.setSpacing(6)
        self.lbl_sugg_hint = QLabel("Select an event group to see suggested dates from similar photos.")
        self.lbl_sugg_hint.setStyleSheet("color:#9aa3b2; font-size:12px;")
        self.sugg_row.addWidget(self.lbl_sugg_hint)
        self.sugg_row.addStretch(1)
        sugg_v.addLayout(self.sugg_row)

        # Date input + apply row
        apply_row = QHBoxLayout()
        apply_row.setSpacing(6)
        apply_row.addWidget(QLabel("Date to Apply:"))
        self.edit_date = QLineEdit()
        self.edit_date.setPlaceholderText("1974, 1970s, 1974-06, or 1974-06-15")
        self.edit_date.setFixedWidth(230)
        apply_row.addWidget(self.edit_date)

        for dec in ("1950s", "1960s", "1970s", "1980s", "1990s"):
            b_dec = QPushButton(dec)
            b_dec.setToolTip(f"Fill {dec} (defaults to Jan 1 {dec[:4]})")
            b_dec.clicked.connect(lambda _=False, d=dec: self.edit_date.setText(d))
            apply_row.addWidget(b_dec)

        apply_row.addStretch(1)

        btn_sel_outliers = QPushButton("Outliers")
        btn_sel_outliers.setToolTip("Select only date outliers (photos whose date differs from the majority in this event)")
        btn_sel_outliers.clicked.connect(self._select_outliers)
        btn_sel_undated = QPushButton("Undated")
        btn_sel_undated.setToolTip("Select only photos needing a date")
        btn_sel_undated.clicked.connect(self._select_undated)
        btn_sel_all = QPushButton("All")
        btn_sel_all.clicked.connect(lambda: self._set_all_selected(True))
        btn_sel_none = QPushButton("None")
        btn_sel_none.clicked.connect(lambda: self._set_all_selected(False))
        apply_row.addWidget(btn_sel_outliers)
        apply_row.addWidget(btn_sel_undated)
        apply_row.addWidget(btn_sel_all)
        apply_row.addWidget(btn_sel_none)

        self.btn_apply_date = QPushButton("Apply Date to Selected")
        self.btn_apply_date.setObjectName("primaryBtn")
        self.btn_apply_date.clicked.connect(self._on_apply_date)
        apply_row.addWidget(self.btn_apply_date)

        self.btn_undo_date = QPushButton("Undo Last Date")
        self.btn_undo_date.clicked.connect(self._on_undo_date)
        apply_row.addWidget(self.btn_undo_date)

        sugg_v.addLayout(apply_row)
        stage_l.addWidget(sugg_frame)

        # Scrollable Date-Grouped Sections Container
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.grid_container = QWidget()
        self.sections_layout = QVBoxLayout(self.grid_container)
        self.sections_layout.setContentsMargins(4, 4, 4, 4)
        self.sections_layout.setSpacing(12)
        self.scroll.setWidget(self.grid_container)
        stage_l.addWidget(self.scroll, 1)

        splitter.addWidget(stage_w)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([340, 1080])
        outer.addWidget(splitter, 1)

    def _on_build_date_groups(self) -> None:
        mw = self.main_window
        if not mw.root_folders:
            QMessageBox.information(
                self, "No Folders Selected", "Add and scan photo folders first on the top bar."
            )
            return
        if self._worker and self._worker.isRunning():
            return

        self.btn_build.setEnabled(False)
        self._set_stage_message("Finding visual event groups from cached embeddings...")
        mw.progress_bar.setVisible(True)
        mw.progress_bar.setValue(0)

        mode_key = str(self.combo_mode.currentData())
        worker = DateClusterWorker(
            db=mw.db,
            root_folders=mw.root_folders,
            model_key=mw.model_key,
            rot_invariant=mw.rot_invariant,
            threshold=float(self.combo_event_sim.currentData()),
            bogus_year_min=int(self.spin_bogus_year.value()),
            mixed_only=(mode_key == "mixed"),
            include_all_dated=(mode_key == "all"),
            parent=self,
        )
        worker.progress.connect(mw._on_worker_progress)
        worker.log_message.connect(mw.append_log)
        worker.finished_date_clustering.connect(self._on_date_clustering_finished)
        self._worker = worker
        worker.start()

    def _set_stage_message(self, text: str) -> None:
        while self.sugg_row.count():
            it = self.sugg_row.takeAt(0)
            if it.widget():
                it.widget().deleteLater()
        lbl = QLabel(text)
        lbl.setWordWrap(True)
        lbl.setStyleSheet("color:#ffd480; font-size:12px; font-weight:600;")
        self.sugg_row.addWidget(lbl, 1)

    def _on_date_clustering_finished(self, groups: List[DateGroup], summary: str) -> None:
        self._worker = None
        self.btn_build.setEnabled(True)
        self.main_window.progress_bar.setVisible(False)
        self.date_groups = groups
        self.active_group = None
        self._refresh_list()
        if self.filtered_groups:
            self.list_events.setCurrentRow(0)
        else:
            self._clear_grid()
            self._set_stage_message(summary)
            self.lbl_stats.setText(summary)

    def _matches_filter(self, grp: DateGroup) -> bool:
        mode = self.combo_filter.currentText()
        if mode == "Has Date Conflict / Outliers" and not grp.has_date_conflict:
            return False
        if mode == "Has Suggested Date" and not grp.has_suggestion:
            return False
        if mode == "Needs Manual Date" and grp.has_suggestion:
            return False
        if mode == "Done" and not grp.done:
            return False
        q = self.edit_search.text().strip().lower()
        if q:
            hit_name = any(q in m.path.lower() for m in grp.members)
            hit_date = any(q in d for d, _ in grp.suggested_dates)
            if not (hit_name or hit_date):
                return False
        return True

    def _refresh_list(self, preserve_selection: bool = False) -> None:
        prev_id = self.active_group.group_id if (preserve_selection and self.active_group) else None
        self.list_events.blockSignals(True)
        self.list_events.clear()
        self.filtered_groups = [g for g in self.date_groups if self._matches_filter(g)]

        restore_row = -1
        for idx, grp in enumerate(self.filtered_groups):
            if grp.done:
                prefix = "✓ "
            elif grp.has_date_conflict:
                prefix = "⚠ "
            elif grp.has_suggestion:
                prefix = "★ "
            else:
                prefix = "● "
            item = QListWidgetItem(f"{prefix}{grp.display_title}")
            if grp.done:
                item.setForeground(QColor("#7ee787"))
            elif grp.has_date_conflict:
                item.setForeground(QColor("#ff9b9e"))
            elif grp.has_suggestion:
                item.setForeground(QColor("#79c0ff"))
            self.list_events.addItem(item)
            if prev_id is not None and grp.group_id == prev_id:
                restore_row = idx

        self.list_events.blockSignals(False)
        if restore_row >= 0:
            self.list_events.setCurrentRow(restore_row)

        total_undated = sum(g.undated_count for g in self.date_groups)
        conflicts = sum(1 for g in self.date_groups if g.has_date_conflict)
        self.lbl_stats.setText(
            f"{len(self.filtered_groups)}/{len(self.date_groups)} events • "
            f"{conflicts} date conflict(s) • {total_undated} undated photos"
        )

    def _on_event_selected(self, row: int) -> None:
        if row < 0 or row >= len(self.filtered_groups):
            self.active_group = None
            self._clear_grid()
            return
        self.active_group = self.filtered_groups[row]
        self._render_group(self.active_group)

    def _clear_grid(self) -> None:
        self.active_cards.clear()
        self._pending_cards.clear()
        while self.sections_layout.count():
            it = self.sections_layout.takeAt(0)
            if it.widget():
                it.widget().deleteLater()

    def _rebuild_suggestion_buttons(self, grp: DateGroup) -> None:
        while self.sugg_row.count():
            it = self.sugg_row.takeAt(0)
            if it.widget():
                it.widget().deleteLater()

        if grp.suggested_dates:
            lbl = QLabel("Suggested Dates from Similar Photos:")
            lbl.setStyleSheet("color:#79c0ff; font-weight:700;")
            self.sugg_row.addWidget(lbl)
            for date_str, count in grp.suggested_dates:
                btn = QPushButton(f"Use {date_str} ({count})")
                btn.setStyleSheet(
                    "QPushButton { background:#1c324a; color:#b8e1ff; border:1px solid #388bfd; font-weight:600; }"
                    "QPushButton:hover { background:#244466; }"
                )
                btn.clicked.connect(lambda _=False, d=date_str: self.edit_date.setText(d))
                self.sugg_row.addWidget(btn)
            # Pre-fill the top suggested date for quick 1-click apply
            self.edit_date.setText(grp.suggested_dates[0][0])
        else:
            lbl = QLabel("No dated reference photos in this cluster — enter a year/decade/date below:")
            lbl.setStyleSheet("color:#ffd480; font-size:12px;")
            self.sugg_row.addWidget(lbl)
            self.edit_date.clear()

        self.sugg_row.addStretch(1)

    def _add_date_section(
        self,
        title: str,
        members: List[DateCandidate],
        bg_hex: str,
        fg_hex: str,
        border_hex: str,
        use_date_str: str = "",
    ) -> None:
        sec = QFrame(self.grid_container)
        sec.setStyleSheet(
            f"QFrame#dateSection {{ background:#14181f; border:1px solid {border_hex}; border-radius:8px; }}"
        )
        sec.setObjectName("dateSection")
        sec_l = QVBoxLayout(sec)
        sec_l.setContentsMargins(8, 8, 8, 8)
        sec_l.setSpacing(8)

        # Colored section header bar
        hdr = QFrame(sec)
        hdr.setStyleSheet(
            f"QFrame {{ background:{bg_hex}; border:none; border-radius:5px; }}"
            "QLabel { border:none; background:transparent; }"
        )
        hdr_l = QHBoxLayout(hdr)
        hdr_l.setContentsMargins(10, 6, 10, 6)
        hdr_l.setSpacing(8)

        lbl_title = QLabel(title)
        lbl_title.setStyleSheet(f"color:{fg_hex}; font-size:14px; font-weight:700;")
        hdr_l.addWidget(lbl_title, 1)

        if use_date_str:
            btn_use = QPushButton(f"Use {use_date_str}")
            btn_use.setFixedHeight(26)
            btn_use.clicked.connect(lambda _=False, d=use_date_str: self.edit_date.setText(d))
            hdr_l.addWidget(btn_use)

        section_cards: List[DatePhotoCard] = []

        btn_sel_sec = QPushButton(f"Select These ({len(members)})")
        btn_sel_sec.setFixedHeight(26)
        btn_sel_sec.clicked.connect(
            lambda _=False, sc=section_cards: [c.set_selected(True) for c in sc]
        )
        hdr_l.addWidget(btn_sel_sec)

        btn_desel_sec = QPushButton("Uncheck")
        btn_desel_sec.setFixedHeight(26)
        btn_desel_sec.clicked.connect(
            lambda _=False, sc=section_cards: [c.set_selected(False) for c in sc]
        )
        hdr_l.addWidget(btn_desel_sec)
        sec_l.addWidget(hdr)

        grid = QGridLayout()
        grid.setSpacing(10)
        cols = 3
        for idx, member in enumerate(members):
            card = DatePhotoCard(member, parent=sec)
            card.inspect_requested.connect(self._on_inspect_member)
            section_cards.append(card)
            self.active_cards.append(card)
            r, c = divmod(idx, cols)
            grid.addWidget(card, r, c)
            self._request_thumb(card)
        for c in range(cols):
            grid.setColumnStretch(c, 1)
        sec_l.addLayout(grid)

        self.sections_layout.addWidget(sec)

    def _render_group(self, grp: DateGroup) -> None:
        self._clear_grid()
        self._rebuild_suggestion_buttons(grp)

        # Partition members into clear visual date groups:
        # 1) Undated, 2) Date Outliers (grouped by year/date), 3) Majority Date
        undated = [m for m in grp.members if m.needs_date]
        outliers = [m for m in grp.members if not m.needs_date and m.is_date_outlier]
        majority = [m for m in grp.members if not m.needs_date and not m.is_date_outlier]

        if undated:
            self._add_date_section(
                title=f"⚠ NEEDS DATE — {len(undated)} photo(s)",
                members=undated,
                bg_hex="#5a3712",
                fg_hex="#ffd480",
                border_hex="#9e6a03",
            )

        if outliers:
            # Group outliers by their current year (or full date if same year)
            multi_years = len(grp.year_counts) > 1
            buckets: Dict[str, List[DateCandidate]] = {}
            for m in outliers:
                key = m.year_str if multi_years else m.short_date
                buckets.setdefault(key, []).append(m)
            for key, b_members in buckets.items():
                sample_date = b_members[0].short_date
                self._add_date_section(
                    title=f"⚠ DATE OUTLIER: {key} — {len(b_members)} photo(s) (differs from majority {grp.dominant_year})",
                    members=b_members,
                    bg_hex="#6e2429",
                    fg_hex="#ffe3e6",
                    border_hex="#b53f48",
                    use_date_str=sample_date,
                )

        if majority:
            dom_label = grp.dominant_year if len(grp.year_counts) > 1 else (majority[0].short_date or "Dated")
            top_date = grp.suggested_dates[0][0] if grp.suggested_dates else majority[0].short_date
            heading = (
                f"✓ MAJORITY DATE: {dom_label} — {len(majority)} photo(s)"
                if (outliers or undated)
                else f"✓ CURRENT DATE: {dom_label} — {len(majority)} photo(s)"
            )
            self._add_date_section(
                title=heading,
                members=majority,
                bg_hex="#174f32",
                fg_hex="#eafff2",
                border_hex="#2ea043",
                use_date_str=top_date,
            )

        self.sections_layout.addStretch(1)

    def _request_thumb(self, card: DatePhotoCard) -> None:
        path = card.item.path
        mw = self.main_window
        cached = mw._preview_cache.get(path, self.THUMB_MAX_DIM)
        if cached is not None:
            card.set_pixmap(cached)
            return
        self._pending_cards.setdefault(path, []).append(card)
        task = _ImageLoadTask(path, self.THUMB_MAX_DIM)
        task.signals.loaded.connect(self._on_thumb_loaded)
        mw._thread_pool.start(task)

    def _on_thumb_loaded(self, path: str, max_dim: int, qimg: QImage, _err: str) -> None:
        cards = self._pending_cards.pop(path, [])
        if qimg.isNull():
            return
        pix = QPixmap.fromImage(qimg)
        self.main_window._preview_cache.put(path, max_dim, pix)
        for card in cards:
            if card in self.active_cards:
                card.set_pixmap(pix)

    def _on_inspect_member(self, member: DateCandidate) -> None:
        cand = CandidateItem(record=member.record, quality_score=0.0, similarity=1.0)
        dlg = FullResDialog(cand, self)
        dlg.exec()

    def _select_outliers(self) -> None:
        for card in self.active_cards:
            card.set_selected(card.item.is_date_outlier)

    def _select_undated(self) -> None:
        for card in self.active_cards:
            card.set_selected(card.item.needs_date)

    def _set_all_selected(self, checked: bool) -> None:
        for card in self.active_cards:
            card.set_selected(checked)

    def _on_apply_date(self) -> None:
        if not self.active_group:
            return
        raw_text = self.edit_date.text().strip()
        try:
            target_dt = parse_flexible_date(raw_text)
        except ValueError as exc:
            QMessageBox.warning(self, "Invalid Date", str(exc))
            return

        selected_members = [m for m in self.active_group.members if m.selected]
        if not selected_members:
            QMessageBox.information(self, "No Photos Selected", "Check at least one photo to apply this date.")
            return

        pretty = target_dt.strftime("%Y-%m-%d %H:%M:%S")
        reply = QMessageBox.question(
            self,
            "Confirm Date Update",
            f"Write date {pretty} to {len(selected_members)} selected photo(s)?\n\n"
            f"• Updates EXIF Date Taken (losslessly, no re-compression)\n"
            f"• Updates Windows Created & Modified file dates\n"
            f"• Can be reversed with 'Undo Last Date'",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Yes,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return

        res = apply_date_to_records(
            db=self.main_window.db,
            records=[m.record for m in selected_members],
            target_dt=target_dt,
            label=raw_text,
        )

        short_str = format_short_date(res.applied_exif_str)
        for m in selected_members:
            m.needs_date = False
            m.short_date = short_str
            m.year_str = short_str[:4]
            m.selected = False

        recompute_group_date_stats(self.active_group)
        if self.active_group.undated_count == 0 and not self.active_group.has_date_conflict:
            self.active_group.done = True

        self._render_group(self.active_group)

        msg = (
            f"Date Batch #{res.batch_id}: updated {res.updated_count} photo(s) to {pretty} "
            f"(EXIF written on {res.exif_written_count})."
        )
        self.main_window.append_log(msg)
        for w in res.warnings[:5]:
            self.main_window.append_log(f"DATE WARNING: {w}")
        for e in res.errors[:5]:
            self.main_window.append_log(f"DATE ERROR: {e}")

        self._refresh_list(preserve_selection=True)
        if res.errors:
            QMessageBox.warning(
                self, "Date Update Warnings", msg + "\n\nErrors:\n" + "\n".join(res.errors[:8])
            )

    def _on_undo_date(self) -> None:
        res = undo_last_date_batch(self.main_window.db)
        self.main_window.append_log(res.message)
        QMessageBox.information(self, "Undo Date Change", res.message)
        if res.restored_count > 0 and self.main_window.root_folders:
            self._on_build_date_groups()

    def clear_results(self) -> None:
        self.date_groups.clear()
        self.filtered_groups.clear()
        self.active_group = None
        self.list_events.clear()
        self._clear_grid()
        self._set_stage_message("Select or scan a folder, then click 'Find Event Groups'.")
        self.lbl_stats.setText("0 events")

    def shutdown(self) -> None:
        if self._worker and self._worker.isRunning():
            self._worker.cancel()
            self._worker.wait(3000)


class MainWindow(QMainWindow):
    """Main desktop window for scanning, clustering, and reviewing duplicate photos."""

    PREVIEW_MAX_DIM = 1400

    def __init__(
        self,
        db_path: str | os.PathLike,
        initial_folders: Optional[Sequence[str]] = None,
    ) -> None:
        super().__init__()
        self.setWindowTitle("Photo & Slide Duplicate Finder v1.0")
        self.resize(1440, 900)

        self.db = Database(db_path)
        self.app_data_dir = Path(db_path).parent
        self.state_file = self.app_data_dir / "ui_state.json"
        self.log_dir = self.app_data_dir / "audit_logs"
        self.default_quarantine = str(self.app_data_dir / "quarantine")

        self.recent_folders: List[str] = []
        self.last_browse_dir: str = ""
        self._load_ui_state()

        self.root_folders: List[str] = []
        if initial_folders:
            for f in initial_folders:
                if os.path.isdir(f):
                    abs_f = os.path.abspath(f)
                    self.root_folders.append(abs_f)
                    self._record_recent_folder(abs_f)

        self.setAcceptDrops(True)

        self.weights = QualityWeights()
        self.model_key: str = "ViT-B-32"
        self.rot_invariant: bool = False
        self.threshold: float = 0.90
        self.removal_mode: str = "quarantine"
        self.quarantine_dir: str = self.default_quarantine

        self.groups: List[DuplicateGroup] = []
        self.filtered_groups: List[DuplicateGroup] = []
        self.active_group: Optional[DuplicateGroup] = None
        self.active_cards: List[CandidateCard] = []

        self._embedder_cache: Dict[str, ClipEmbedder] = {}
        self._index_worker: Optional[IndexWorker] = None
        self._cluster_worker: Optional[ClusterWorker] = None
        self._thread_pool = QThreadPool.globalInstance()
        self._thread_pool.setMaxThreadCount(min(6, os.cpu_count() or 4))
        self._preview_cache = PreviewCache(capacity=120)
        self._pending_cards: Dict[Tuple[str, int], List[CandidateCard]] = {}
        self._pixel_100_mode = False

        self._build_ui()
        self._setup_shortcuts()
        self._refresh_folder_label()
        self._refresh_settings_summary()
        self._refresh_stats()
        self._probe_compute_device()
        self.append_log(f"Database ready: {self.db.db_path}")

    # ------------------------------------------------------------------
    # UI Construction
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        central = QWidget(self)
        self.setCentralWidget(central)
        outer = QVBoxLayout(central)
        outer.setContentsMargins(10, 10, 10, 10)
        outer.setSpacing(8)

        # === 1. Clean Top Folder & Scan Bar ===
        top_frame = QFrame()
        top_frame.setStyleSheet(
            "QFrame { background:#161b22; border:1px solid #30363d; border-radius:8px; }"
            "QLabel { border:none; background:transparent; }"
        )
        top_layout = QVBoxLayout(top_frame)
        top_layout.setContentsMargins(10, 8, 10, 8)
        top_layout.setSpacing(6)

        row1 = QHBoxLayout()
        row1.setSpacing(6)
        self.btn_add_folder = QPushButton("+ Add Folder…")
        self.btn_add_folder.setToolTip("Browse for a photo folder (opens at your last-used location)")
        self.btn_add_folder.clicked.connect(self._on_add_folder)

        self.btn_recent_folders = QPushButton("Recent ▾")
        self.btn_recent_folders.setToolTip("Pick from recent folders or remove individual selected folders")
        self.menu_recent = QMenu(self)
        self.menu_recent.aboutToShow.connect(self._populate_recent_menu)
        self.btn_recent_folders.setMenu(self.menu_recent)

        self.btn_clear_folders = QPushButton("Clear")
        self.btn_clear_folders.setToolTip("Clear selected folders and reset loaded match/event lists")
        self.btn_clear_folders.clicked.connect(self._on_clear_folders)

        self.lbl_folders = QLabel("No folders selected (click '+ Add Folder…' or drag & drop folders here)")
        self.lbl_folders.setStyleSheet("color:#c9d1d9;")

        row1.addWidget(self.btn_add_folder)
        row1.addWidget(self.btn_recent_folders)
        row1.addWidget(self.btn_clear_folders)
        row1.addWidget(self.lbl_folders, 1)

        row1.addWidget(QLabel("Match:"))
        self.combo_sensitivity = QComboBox()
        self.combo_sensitivity.setToolTip(
            "How strictly photos must match to be grouped together. Fine-tune in Settings."
        )
        self.combo_sensitivity.addItem("Strict — Exact Copies (0.95)", 0.95)
        self.combo_sensitivity.addItem("Balanced — Scans & Exposure (0.90)", 0.90)
        self.combo_sensitivity.addItem("Loose — Crops & Re-scans (0.84)", 0.84)
        self.combo_sensitivity.setCurrentIndex(1)
        self.combo_sensitivity.currentIndexChanged.connect(self._on_sensitivity_changed)
        row1.addWidget(self.combo_sensitivity)

        self.btn_scan = QPushButton("▶ Scan & Find Duplicates")
        self.btn_scan.setObjectName("primaryBtn")
        self.btn_scan.clicked.connect(self._on_start_scan)

        self.btn_pause = QPushButton("Pause")
        self.btn_pause.setVisible(False)
        self.btn_pause.clicked.connect(self._on_pause_resume)

        self.btn_cancel = QPushButton("Cancel")
        self.btn_cancel.setVisible(False)
        self.btn_cancel.clicked.connect(self._on_cancel_workers)

        self.btn_settings = QPushButton("⚙ Settings…")
        self.btn_settings.clicked.connect(self._on_open_settings)

        row1.addWidget(self.btn_scan)
        row1.addWidget(self.btn_pause)
        row1.addWidget(self.btn_cancel)
        row1.addWidget(self.btn_settings)
        top_layout.addLayout(row1)

        # Compact status & progress row
        row2 = QHBoxLayout()
        row2.setSpacing(8)
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setFixedWidth(220)
        self.progress_bar.setVisible(False)
        self.lbl_status = QLabel("Ready. Click '+ Add Folder…' then 'Scan & Find Duplicates'.")
        self.lbl_status.setStyleSheet("color:#9aa3b2; font-size:12px;")
        self.lbl_device_badge = QLabel("Detecting GPU/CPU…")
        self.lbl_device_badge.setStyleSheet(
            "background:#21262d; color:#8b949e; padding:2px 8px; border-radius:4px; font-size:11px; font-weight:600;"
        )
        row2.addWidget(self.progress_bar)
        row2.addWidget(self.lbl_status, 1)
        row2.addWidget(self.lbl_device_badge)
        top_layout.addLayout(row2)

        outer.addWidget(top_frame)

        # === 2. Main Tabbed Workspace (Duplicates | Date Photos) ===
        self.tabs = QTabWidget()

        dup_tab = QWidget()
        dup_layout = QVBoxLayout(dup_tab)
        dup_layout.setContentsMargins(2, 2, 2, 2)
        dup_layout.setSpacing(8)

        splitter = QSplitter(Qt.Orientation.Horizontal)

        # --- Left: Cluster Navigator ---
        nav_widget = QWidget()
        nav_layout = QVBoxLayout(nav_widget)
        nav_layout.setContentsMargins(0, 0, 0, 0)
        nav_layout.setSpacing(6)

        filter_row = QHBoxLayout()
        self.combo_filter = QComboBox()
        self.combo_filter.addItems(
            [
                "All Groups",
                "Unreviewed",
                "Reviewed",
                "Has Exposure/Blur Warning",
                "Has AI Edit + Original",
                "Applied",
            ]
        )
        self.combo_filter.currentIndexChanged.connect(self._refresh_group_list)
        filter_row.addWidget(self.combo_filter, 1)
        nav_layout.addLayout(filter_row)

        self.edit_search = QLineEdit()
        self.edit_search.setPlaceholderText("Filter by filename...")
        self.edit_search.textChanged.connect(self._refresh_group_list)
        nav_layout.addWidget(self.edit_search)

        self.list_groups = QListWidget()
        self.list_groups.currentRowChanged.connect(self._on_group_selected)
        nav_layout.addWidget(self.list_groups, 1)

        self.lbl_nav_stats = QLabel("0 groups")
        self.lbl_nav_stats.setStyleSheet("color:#8b949e; font-size:12px; padding:2px;")
        nav_layout.addWidget(self.lbl_nav_stats)

        nav_widget.setMinimumWidth(300)
        nav_widget.setMaximumWidth(460)
        splitter.addWidget(nav_widget)

        # --- Right: Side-by-Side / Grid Comparison Stage ---
        stage_widget = QWidget()
        stage_layout = QVBoxLayout(stage_widget)
        stage_layout.setContentsMargins(0, 0, 0, 0)
        stage_layout.setSpacing(6)

        # Quick Actions Toolbar
        stage_bar = QHBoxLayout()
        stage_bar.setSpacing(6)
        self.lbl_group_header = QLabel("Select a match group to inspect candidates")
        self.lbl_group_header.setStyleSheet("font-weight:700; font-size:14px;")
        stage_bar.addWidget(self.lbl_group_header, 1)

        self.btn_keep_best = QPushButton("Keep Best [B]")
        self.btn_keep_best.setToolTip("Keep the #1 ranked photo (and any paired Original + AI Edit), remove the rest")
        self.btn_keep_best.clicked.connect(self._on_keep_best)
        self.btn_keep_all = QPushButton("Keep All [K]")
        self.btn_keep_all.clicked.connect(self._on_keep_all)
        self.btn_reviewed_next = QPushButton("Next Group [Enter]")
        self.btn_reviewed_next.setToolTip("Mark this group as reviewed and advance to the next group")
        self.btn_reviewed_next.setObjectName("primaryBtn")
        self.btn_reviewed_next.clicked.connect(self._on_mark_reviewed_and_next)

        self.btn_stage_100 = QPushButton("100%")
        self.btn_stage_100.setToolTip("Zoom all images in this group to true 100% pixels")
        self.btn_stage_100.clicked.connect(lambda: self._on_zoom_all_100(None))
        self.btn_reset_zoom = QPushButton("Fit [0]")
        self.btn_reset_zoom.setToolTip("Reset all images back to fit-to-window")
        self.btn_reset_zoom.clicked.connect(self._on_reset_zoom)
        self.chk_sync_zoom = QCheckBox("Sync Zoom")
        self.chk_sync_zoom.setChecked(True)

        stage_bar.addWidget(self.btn_keep_best)
        stage_bar.addWidget(self.btn_keep_all)
        stage_bar.addWidget(self.btn_reviewed_next)
        stage_bar.addWidget(self.btn_stage_100)
        stage_bar.addWidget(self.btn_reset_zoom)
        stage_bar.addWidget(self.chk_sync_zoom)
        stage_layout.addLayout(stage_bar)

        # Scrollable Grid of Candidate Cards
        self.scroll_stage = QScrollArea()
        self.scroll_stage.setWidgetResizable(True)
        self.cards_container = QWidget()
        self.cards_grid = QGridLayout(self.cards_container)
        self.cards_grid.setContentsMargins(4, 4, 4, 4)
        self.cards_grid.setSpacing(10)
        self.scroll_stage.setWidget(self.cards_container)
        stage_layout.addWidget(self.scroll_stage, 1)

        splitter.addWidget(stage_widget)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([350, 1070])
        dup_layout.addWidget(splitter, 1)

        # === 3. Clean Bottom Safe Removal & Audit Log Bar (inside Duplicates tab) ===
        bottom_frame = QFrame()
        bottom_frame.setStyleSheet(
            "QFrame { background:#161b22; border:1px solid #30363d; border-radius:8px; }"
            "QLabel { border:none; background:transparent; }"
        )
        bottom_layout = QHBoxLayout(bottom_frame)
        bottom_layout.setContentsMargins(10, 7, 10, 7)
        bottom_layout.setSpacing(8)

        self.lbl_removal_summary = QLabel()
        self.lbl_removal_summary.setStyleSheet("color:#9aa3b2; font-size:12px;")
        bottom_layout.addWidget(self.lbl_removal_summary, 1)

        self.btn_apply_current = QPushButton("Apply This Group")
        self.btn_apply_current.setObjectName("dangerBtn")
        self.btn_apply_current.clicked.connect(self._on_apply_current_group)

        self.btn_apply_reviewed = QPushButton("Apply All Reviewed")
        self.btn_apply_reviewed.setObjectName("dangerBtn")
        self.btn_apply_reviewed.clicked.connect(self._on_apply_all_reviewed)

        self.btn_undo = QPushButton("Undo Last")
        self.btn_undo.clicked.connect(self._on_undo_last)

        self.btn_export_log = QPushButton("Export Log…")
        self.btn_export_log.clicked.connect(self._on_export_audit_log)

        self.btn_toggle_log = QPushButton("Log ▾")
        self.btn_toggle_log.setCheckable(True)
        self.btn_toggle_log.setChecked(False)
        self.btn_toggle_log.toggled.connect(self._on_toggle_log)

        bottom_layout.addWidget(self.btn_apply_current)
        bottom_layout.addWidget(self.btn_apply_reviewed)
        bottom_layout.addWidget(self.btn_undo)
        bottom_layout.addWidget(self.btn_export_log)
        bottom_layout.addWidget(self.btn_toggle_log)
        dup_layout.addWidget(bottom_frame)

        self.date_tab = DatePhotosTab(self)
        self.tabs.addTab(dup_tab, "🔍 Duplicates")
        self.tabs.addTab(self.date_tab, "📅 Date Photos")
        outer.addWidget(self.tabs, 1)

        # === 4. Collapsible Status Log Drawer ===
        self.txt_log = QPlainTextEdit()
        self.txt_log.setReadOnly(True)
        self.txt_log.setMaximumHeight(140)
        self.txt_log.setVisible(False)
        self.txt_log.setStyleSheet(
            "font-family: Consolas, 'Courier New', monospace; font-size: 11px;"
        )
        outer.addWidget(self.txt_log)

    def _setup_shortcuts(self) -> None:
        QShortcut(QKeySequence("B"), self, activated=self._on_keep_best)
        QShortcut(QKeySequence("K"), self, activated=self._on_keep_all)
        QShortcut(QKeySequence("Return"), self, activated=self._on_mark_reviewed_and_next)
        QShortcut(QKeySequence("0"), self, activated=self._on_reset_zoom)
        QShortcut(QKeySequence("["), self, activated=lambda: self._step_group(-1))
        QShortcut(QKeySequence("]"), self, activated=lambda: self._step_group(1))
        for num in range(1, 10):
            QShortcut(
                QKeySequence(str(num)),
                self,
                activated=lambda n=num: self._toggle_candidate_by_number(n),
            )

    # ------------------------------------------------------------------
    # Logging & Folder Controls
    # ------------------------------------------------------------------

    def _probe_compute_device(self) -> None:
        task = _DeviceProbeTask()
        task.signals.detected.connect(self._on_device_detected)
        self._thread_pool.start(task)

    def _on_device_detected(self, kind: str, label: str) -> None:
        if kind in ("directml", "cuda", "mps"):
            self.lbl_device_badge.setText(f"⚡ {label}")
            self.lbl_device_badge.setStyleSheet(
                "background:#174f32; color:#7ee787; border:1px solid #2ea043; "
                "padding:2px 8px; border-radius:4px; font-size:11px; font-weight:700;"
            )
            self.lbl_device_badge.setToolTip(
                f"GPU acceleration is active via {label}."
            )
        elif kind == "cpu":
            self.lbl_device_badge.setText("CPU Mode")
            self.lbl_device_badge.setStyleSheet(
                "background:#4a3414; color:#ffd480; border:1px solid #9e6a03; "
                "padding:2px 8px; border-radius:4px; font-size:11px; font-weight:700;"
            )
            self.lbl_device_badge.setToolTip(
                'Running on CPU. Run "Install (Windows).bat" (Windows) or "install (linux).sh" (Linux) to enable GPU acceleration.'
            )
        else:
            self.lbl_device_badge.setText(label)
            self.lbl_device_badge.setStyleSheet(
                "background:#5c1f24; color:#ffb4b8; padding:2px 8px; border-radius:4px; font-size:11px; font-weight:700;"
            )

    def append_log(self, msg: str) -> None:
        ts = datetime.now().strftime("%H:%M:%S")
        self.txt_log.appendPlainText(f"[{ts}] {msg}")
        self.lbl_status.setText(msg)

    def _on_toggle_log(self, checked: bool) -> None:
        self.txt_log.setVisible(checked)
        self.btn_toggle_log.setText("Log ▴" if checked else "Log ▾")

    def _load_ui_state(self) -> None:
        try:
            if self.state_file.is_file():
                data = json.loads(self.state_file.read_text(encoding="utf-8"))
                self.last_browse_dir = str(data.get("last_browse_dir", "") or "")
                raw_recent = data.get("recent_folders", [])
                if isinstance(raw_recent, list):
                    self.recent_folders = [
                        os.path.abspath(p)
                        for p in raw_recent
                        if isinstance(p, str) and os.path.isdir(p)
                    ][:12]
        except Exception:
            pass

    def _save_ui_state(self) -> None:
        try:
            self.app_data_dir.mkdir(parents=True, exist_ok=True)
            payload = {
                "last_browse_dir": self.last_browse_dir,
                "recent_folders": self.recent_folders[:12],
            }
            self.state_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        except Exception:
            pass

    def _record_recent_folder(self, folder_path: str) -> None:
        abs_f = os.path.abspath(folder_path)
        self.recent_folders = [p for p in self.recent_folders if os.path.normcase(p) != os.path.normcase(abs_f)]
        self.recent_folders.insert(0, abs_f)
        self.recent_folders = self.recent_folders[:12]
        parent = os.path.dirname(abs_f)
        self.last_browse_dir = parent if (parent and os.path.isdir(parent)) else abs_f
        self._save_ui_state()

    def _add_root_folder(self, folder_path: str) -> bool:
        abs_f = os.path.abspath(folder_path)
        if not os.path.isdir(abs_f):
            return False
        self._record_recent_folder(abs_f)
        if any(os.path.normcase(p) == os.path.normcase(abs_f) for p in self.root_folders):
            return False
        self.root_folders.append(abs_f)
        self._refresh_folder_label()
        self.append_log(f"Added folder: {abs_f}")
        return True

    def _remove_root_folder(self, folder_path: str) -> None:
        self.root_folders = [
            p for p in self.root_folders if os.path.normcase(p) != os.path.normcase(folder_path)
        ]
        self._refresh_folder_label()
        if not self.root_folders:
            self._reset_loaded_results()
        self.append_log(f"Removed folder: {folder_path}")

    def _populate_recent_menu(self) -> None:
        self.menu_recent.clear()

        if self.root_folders:
            hdr_active = self.menu_recent.addAction("Selected Folders (click to remove):")
            hdr_active.setEnabled(False)
            for f in list(self.root_folders):
                act = self.menu_recent.addAction(f"✕  {f}")
                act.triggered.connect(lambda _=False, p=f: self._remove_root_folder(p))
            self.menu_recent.addSeparator()

        hdr_rec = self.menu_recent.addAction("Recent Folders:")
        hdr_rec.setEnabled(False)
        existing_recent = [p for p in self.recent_folders if os.path.isdir(p)]
        if existing_recent:
            norm_selected = {os.path.normcase(p) for p in self.root_folders}
            for f in existing_recent:
                already = os.path.normcase(f) in norm_selected
                prefix = "✓  " if already else "📁  "
                act = self.menu_recent.addAction(f"{prefix}{f}")
                if already:
                    act.triggered.connect(lambda _=False, p=f: self._remove_root_folder(p))
                else:
                    act.triggered.connect(lambda _=False, p=f: self._add_root_folder(p))
            self.menu_recent.addSeparator()
            act_clear_rec = self.menu_recent.addAction("Clear Recent History")
            act_clear_rec.triggered.connect(self._on_clear_recent_history)
        else:
            empty_act = self.menu_recent.addAction("(No recent folders yet)")
            empty_act.setEnabled(False)

    def _on_clear_recent_history(self) -> None:
        self.recent_folders.clear()
        self._save_ui_state()
        self.append_log("Cleared recent folder history.")

    def _on_add_folder(self) -> None:
        start_dir = ""
        if self.last_browse_dir and os.path.isdir(self.last_browse_dir):
            start_dir = self.last_browse_dir
        elif self.root_folders and os.path.isdir(os.path.dirname(self.root_folders[-1])):
            start_dir = os.path.dirname(self.root_folders[-1])

        folder = QFileDialog.getExistingDirectory(
            self, "Select Photo/Slide Root Folder", start_dir
        )
        if not folder:
            return
        self._add_root_folder(folder)

    def _reset_loaded_results(self) -> None:
        self.groups.clear()
        self.filtered_groups.clear()
        self.active_group = None
        self.list_groups.clear()
        self._clear_stage()
        self.lbl_group_header.setText("Select a match group to inspect candidates")
        self._refresh_stats()
        if hasattr(self, "date_tab"):
            self.date_tab.clear_results()

    def _on_clear_folders(self) -> None:
        self.root_folders.clear()
        self._refresh_folder_label()
        self._reset_loaded_results()
        self.append_log("Cleared selected folders and results.")

    def dragEnterEvent(self, event) -> None:
        if event.mimeData().hasUrls():
            for url in event.mimeData().urls():
                if url.isLocalFile() and os.path.isdir(url.toLocalFile()):
                    event.acceptProposedAction()
                    return
        event.ignore()

    def dropEvent(self, event) -> None:
        if self._is_busy():
            return
        added = 0
        for url in event.mimeData().urls():
            if url.isLocalFile():
                local_path = url.toLocalFile()
                if os.path.isdir(local_path) and self._add_root_folder(local_path):
                    added += 1
        if added:
            event.acceptProposedAction()

    def _refresh_folder_label(self) -> None:
        if not self.root_folders:
            self.lbl_folders.setText("No folders selected (click '+ Add Folder…' or drag & drop folders)")
            self.lbl_folders.setToolTip("")
        elif len(self.root_folders) == 1:
            self.lbl_folders.setText(self.root_folders[0])
            self.lbl_folders.setToolTip(self.root_folders[0])
        else:
            names = ", ".join(os.path.basename(f) or f for f in self.root_folders[:3])
            extra = f" (+{len(self.root_folders) - 3} more)" if len(self.root_folders) > 3 else ""
            self.lbl_folders.setText(f"{len(self.root_folders)} folders: {names}{extra}")
            self.lbl_folders.setToolTip("\n".join(self.root_folders))

    def _refresh_settings_summary(self) -> None:
        if self.removal_mode == "quarantine":
            self.lbl_removal_summary.setText(
                f"Safe Remove → Quarantine ({os.path.basename(self.quarantine_dir) or self.quarantine_dir})"
            )
            self.lbl_removal_summary.setToolTip(
                f"Rejected files move to:\n{self.quarantine_dir}\n(Change in Settings…)"
            )
        else:
            self.lbl_removal_summary.setText("Safe Remove → OS Recycle Bin / Trash")
            self.lbl_removal_summary.setToolTip(
                "Rejected files are sent to the OS Recycle Bin (Change in Settings…)"
            )

        rot_txt = "On" if self.rot_invariant else "Off"
        self.btn_settings.setToolTip(
            f"Model: {self.model_key} | Rotation-Invariant: {rot_txt}\n"
            f"Threshold: {self.threshold:.2f} | Weights: "
            f"Res {int(self.weights.resolution * 100)}% / "
            f"Sharp {int(self.weights.sharpness * 100)}% / "
            f"Exp {int(self.weights.exposure * 100)}%"
        )

    def _sync_sensitivity_combo(self) -> None:
        self.combo_sensitivity.blockSignals(True)
        # Remove any old custom item (index >= 3)
        while self.combo_sensitivity.count() > 3:
            self.combo_sensitivity.removeItem(3)
        matched = False
        for i in range(self.combo_sensitivity.count()):
            if abs(float(self.combo_sensitivity.itemData(i)) - self.threshold) < 1e-4:
                self.combo_sensitivity.setCurrentIndex(i)
                matched = True
                break
        if not matched:
            self.combo_sensitivity.addItem(f"Custom ({self.threshold:.2f})", self.threshold)
            self.combo_sensitivity.setCurrentIndex(3)
        self.combo_sensitivity.blockSignals(False)

    def _on_sensitivity_changed(self) -> None:
        val = self.combo_sensitivity.currentData()
        if val is None:
            return
        self.threshold = float(val)
        self._refresh_settings_summary()
        if self.root_folders and self.groups and not self._is_busy():
            self._on_start_clustering()

    def _on_open_settings(self) -> None:
        dlg = SettingsDialog(
            model_key=self.model_key,
            rot_invariant=self.rot_invariant,
            threshold=self.threshold,
            weights=self.weights,
            removal_mode=self.removal_mode,
            quarantine_dir=self.quarantine_dir,
            parent=self,
        )
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return

        vals = dlg.get_values()
        prev_threshold = self.threshold
        prev_model = self.model_key
        prev_rot = self.rot_invariant
        prev_weights = self.weights

        self.model_key = vals["model_key"]
        self.rot_invariant = vals["rot_invariant"]
        self.threshold = vals["threshold"]
        self.weights = vals["weights"]
        self.removal_mode = vals["removal_mode"]
        self.quarantine_dir = vals["quarantine_dir"] or self.default_quarantine

        self._sync_sensitivity_combo()
        self._refresh_settings_summary()

        model_changed = (self.model_key != prev_model) or (self.rot_invariant != prev_rot)
        threshold_changed = abs(self.threshold - prev_threshold) > 1e-4
        weights_changed = (
            abs(self.weights.resolution - prev_weights.resolution) > 1e-4
            or abs(self.weights.sharpness - prev_weights.sharpness) > 1e-4
            or abs(self.weights.exposure - prev_weights.exposure) > 1e-4
        )

        if model_changed:
            self.append_log(
                f"Settings updated (Model: {self.model_key}, Rotation-Invariant: {self.rot_invariant}). "
                "Click 'Scan & Find Duplicates' to index with the new engine."
            )
        elif threshold_changed and self.root_folders and not self._is_busy():
            self._on_start_clustering()
        elif weights_changed and self.groups:
            rerank_groups(self.groups, self.weights, reset_unreviewed_decisions=True)
            self._refresh_group_list(preserve_selection=True)
            if self.active_group:
                self._render_group(self.active_group)
            self.append_log("Updated ranking weights and re-ranked match groups.")

    # ------------------------------------------------------------------
    # Background Indexing & Clustering Workers
    # ------------------------------------------------------------------

    def _is_busy(self) -> bool:
        return (self._index_worker is not None and self._index_worker.isRunning()) or (
            self._cluster_worker is not None and self._cluster_worker.isRunning()
        )

    def _set_busy_ui(self, busy: bool, pausable: bool = False) -> None:
        self.btn_scan.setEnabled(not busy)
        self.btn_add_folder.setEnabled(not busy)
        self.btn_recent_folders.setEnabled(not busy)
        self.btn_clear_folders.setEnabled(not busy)
        self.combo_sensitivity.setEnabled(not busy)
        self.btn_settings.setEnabled(not busy)
        self.btn_pause.setVisible(busy and pausable)
        self.btn_pause.setEnabled(busy and pausable)
        self.btn_pause.setText("Pause")
        self.btn_cancel.setVisible(busy)
        self.btn_cancel.setEnabled(busy)
        self.progress_bar.setVisible(busy)

    def _on_start_scan(self) -> None:
        if not self.root_folders:
            QMessageBox.information(
                self, "No Folders Selected", "Please click '+ Add Folder…' to pick at least one photo folder."
            )
            return
        if self._is_busy():
            return

        exclude = [self.quarantine_dir] if self.quarantine_dir else []

        self._set_busy_ui(True, pausable=True)
        self.progress_bar.setValue(0)

        worker = IndexWorker(
            db=self.db,
            root_folders=self.root_folders,
            model_key=self.model_key,
            rot_invariant=self.rot_invariant,
            exclude_dirs=exclude,
            embedder_cache=self._embedder_cache,
            parent=self,
        )
        worker.progress.connect(self._on_worker_progress)
        worker.log_message.connect(self.append_log)
        worker.device_detected.connect(self._on_device_detected)
        worker.finished_indexing.connect(self._on_indexing_finished)
        self._index_worker = worker
        worker.start()

    def _on_worker_progress(self, done: int, total: int, label: str) -> None:
        if total > 0:
            pct = int(round((done / float(total)) * 100.0))
            self.progress_bar.setValue(max(0, min(100, pct)))
            self.lbl_status.setText(f"{done}/{total} — {label}")
        else:
            self.lbl_status.setText(label)

    def _on_pause_resume(self) -> None:
        if self._index_worker and self._index_worker.isRunning():
            if self._index_worker.is_paused:
                self._index_worker.resume()
                self.btn_pause.setText("Pause")
            else:
                self._index_worker.pause()
                self.btn_pause.setText("Resume")

    def _on_cancel_workers(self) -> None:
        if self._index_worker and self._index_worker.isRunning():
            self._index_worker.cancel()
        if self._cluster_worker and self._cluster_worker.isRunning():
            self._cluster_worker.cancel()

    def _on_indexing_finished(self, completed: bool, summary: str) -> None:
        self._index_worker = None
        self.append_log(summary)
        if completed:
            self._on_start_clustering()
        else:
            self._set_busy_ui(False)

    def _on_start_clustering(self) -> None:
        if not self.root_folders:
            QMessageBox.information(
                self, "No Folders Selected", "Add a folder that has been scanned first."
            )
            return
        if self._is_busy():
            return

        worker = ClusterWorker(
            db=self.db,
            root_folders=self.root_folders,
            model_key=self.model_key,
            rot_invariant=self.rot_invariant,
            threshold=self.threshold,
            weights=self.weights,
            parent=self,
        )
        worker.progress.connect(self._on_worker_progress)
        worker.log_message.connect(self.append_log)
        worker.finished_clustering.connect(self._on_clustering_finished)
        self._cluster_worker = worker
        worker.start()

    def _on_clustering_finished(self, groups: List[DuplicateGroup], summary: str) -> None:
        self._cluster_worker = None
        self._set_busy_ui(False)
        self.progress_bar.setValue(100)
        self.groups = groups
        self.active_group = None
        self._refresh_group_list()
        self._refresh_stats()
        if self.filtered_groups:
            self.list_groups.setCurrentRow(0)
        else:
            self._clear_stage()
            self.lbl_group_header.setText(summary)

    # ------------------------------------------------------------------
    # Group Navigator & Filtering
    # ------------------------------------------------------------------

    def _group_matches_filter(self, grp: DuplicateGroup) -> bool:
        mode = self.combo_filter.currentText()
        if mode == "Unreviewed" and (grp.reviewed or grp.applied):
            return False
        if mode == "Reviewed" and (not grp.reviewed or grp.applied):
            return False
        if mode == "Has Exposure/Blur Warning" and not grp.has_warning:
            return False
        if mode == "Has AI Edit + Original" and not grp.has_ai_edit_pair:
            return False
        if mode == "Applied" and not grp.applied:
            return False

        query = self.edit_search.text().strip().lower()
        if query:
            if not any(query in c.path.lower() for c in grp.candidates):
                return False
        return True

    def _refresh_group_list(self, preserve_selection: bool = False) -> None:
        prev_id = self.active_group.group_id if (preserve_selection and self.active_group) else None
        self.list_groups.blockSignals(True)
        self.list_groups.clear()
        self.filtered_groups = [g for g in self.groups if self._group_matches_filter(g)]

        restore_row = -1
        for idx, grp in enumerate(self.filtered_groups):
            prefix = "✔ " if grp.applied else ("✓ " if grp.reviewed else "● ")
            ai_tag = " [AI+Orig]" if grp.has_ai_edit_pair else ""
            warn = " ⚠" if grp.has_warning else ""
            text = f"{prefix}{grp.display_title}{ai_tag}{warn}"
            item = QListWidgetItem(text)
            if grp.applied:
                item.setForeground(QColor("#6e7681"))
            elif grp.reviewed:
                item.setForeground(QColor("#7ee787"))
            elif grp.has_warning:
                item.setForeground(QColor("#ffd480"))
            self.list_groups.addItem(item)
            if prev_id is not None and grp.group_id == prev_id:
                restore_row = idx

        self.list_groups.blockSignals(False)
        if restore_row >= 0:
            self.list_groups.setCurrentRow(restore_row)
        self._refresh_stats()

    def _refresh_stats(self) -> None:
        total = len(self.groups)
        unreviewed = sum(1 for g in self.groups if not g.reviewed and not g.applied)
        to_remove = sum(g.remove_count for g in self.groups if not g.applied)
        reclaim = sum(g.reclaimable_bytes for g in self.groups if not g.applied)
        self.lbl_nav_stats.setText(
            f"{len(self.filtered_groups)}/{total} groups • {unreviewed} unreviewed • "
            f"{to_remove} marked remove ({format_file_size(reclaim)})"
        )

    def _on_group_selected(self, row: int) -> None:
        if row < 0 or row >= len(self.filtered_groups):
            self.active_group = None
            self._clear_stage()
            return
        self.active_group = self.filtered_groups[row]
        self._render_group(self.active_group)

    def _step_group(self, delta: int) -> None:
        if not self.filtered_groups:
            return
        cur = self.list_groups.currentRow()
        nxt = max(0, min(len(self.filtered_groups) - 1, cur + delta))
        self.list_groups.setCurrentRow(nxt)

    # ------------------------------------------------------------------
    # Comparison Stage Rendering & Sync Zoom
    # ------------------------------------------------------------------

    def _clear_stage(self) -> None:
        self.active_cards.clear()
        self._pending_cards.clear()
        while self.cards_grid.count():
            item = self.cards_grid.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()

    def _render_group(self, grp: DuplicateGroup) -> None:
        self._clear_stage()

        status_tag = " [APPLIED]" if grp.applied else (" [Reviewed]" if grp.reviewed else "")
        self.lbl_group_header.setText(
            f"Group {grp.group_id} — {len(grp.candidates)} candidates "
            f"(Similarity {grp.min_similarity * 100:.1f}%–{grp.max_similarity * 100:.1f}%){status_tag}"
        )

        # Choose balanced columns: 2 for 2 or 4 items, 3 for 3 or 5+ items
        count = len(grp.candidates)
        cols = 2 if count in (2, 4) else min(3, max(1, count))

        for idx, cand in enumerate(grp.candidates):
            card = CandidateCard(cand, index_num=idx + 1, parent=self.cards_container)
            card.decision_toggled.connect(self._on_card_decision_toggled)
            card.view_changed.connect(self._on_card_view_changed)
            card.inspect_requested.connect(self._on_inspect_candidate)
            card.zoom_100_requested.connect(self._on_zoom_all_100)
            card.btn_decision.setEnabled(not grp.applied)
            self.active_cards.append(card)
            r, c = divmod(idx, cols)
            self.cards_grid.addWidget(card, r, c)
            self._request_card_preview(card, max_dim=self.PREVIEW_MAX_DIM)

        self._pixel_100_mode = False
        for c in range(cols):
            self.cards_grid.setColumnStretch(c, 1)

    def _request_card_preview(self, card: CandidateCard, max_dim: int = 1400) -> None:
        path = card.candidate.path
        rec = card.candidate.record
        orig_size = (rec.width, rec.height)
        is_full = max_dim == 0
        cached = self._preview_cache.get(path, max_dim)
        if cached is not None:
            card.viewer.set_pixmap(
                cached,
                orig_size=orig_size,
                is_full_res=is_full,
                preserve_100_view=is_full and self._pixel_100_mode,
            )
            return
        key = (path, max_dim)
        self._pending_cards.setdefault(key, []).append(card)
        task = _ImageLoadTask(path, max_dim)
        task.signals.loaded.connect(self._on_preview_loaded)
        self._thread_pool.start(task)

    def _on_preview_loaded(self, path: str, max_dim: int, qimg: QImage, err: str) -> None:
        cards = self._pending_cards.pop((path, max_dim), [])
        is_full = max_dim == 0
        if not qimg.isNull():
            pix = QPixmap.fromImage(qimg)
            self._preview_cache.put(path, max_dim, pix)
            for card in cards:
                if card in self.active_cards:
                    rec = card.candidate.record
                    card.viewer.set_pixmap(
                        pix,
                        orig_size=(rec.width, rec.height),
                        is_full_res=is_full,
                        preserve_100_view=is_full and self._pixel_100_mode,
                    )
        else:
            for card in cards:
                if card in self.active_cards:
                    card.viewer.set_placeholder_text(f"Cannot preview:\n{err}")

    def _on_zoom_all_100(self, source_card: Optional[CandidateCard] = None) -> None:
        """Zoom all candidates in the active group to true 100% pixel scale."""
        if not self.active_cards:
            return
        self._pixel_100_mode = True
        cx, cy = (0.5, 0.5)
        if source_card is not None and source_card in self.active_cards:
            cx, cy = source_card.viewer.get_normalized_center()
        for card in self.active_cards:
            card.viewer.zoom_to_100_percent(cx, cy, emit=False)
            if not card.viewer._is_full_res:
                self._request_card_preview(card, max_dim=0)

    def _on_card_view_changed(
        self, source_card: CandidateCard, zoom_mult: float, norm_cx: float, norm_cy: float
    ) -> None:
        if not self.chk_sync_zoom.isChecked():
            return
        if self._pixel_100_mode and source_card.viewer._pixel_100_mode:
            # Keep each image at its own true 100% pixel scale while syncing pan position
            for card in self.active_cards:
                if card is not source_card:
                    card.viewer.pan_to_normalized(norm_cx, norm_cy)
            return
        self._pixel_100_mode = False
        for card in self.active_cards:
            if card is not source_card:
                card.viewer._pixel_100_mode = False
                card.viewer.apply_synced_view(zoom_mult, norm_cx, norm_cy)

    def _on_reset_zoom(self) -> None:
        self._pixel_100_mode = False
        for card in self.active_cards:
            card.viewer.reset_zoom(emit=False)

    def _on_inspect_candidate(self, cand: CandidateItem) -> None:
        dlg = FullResDialog(cand, self)
        dlg.exec()

    # ------------------------------------------------------------------
    # Review Decisions & Quick Actions
    # ------------------------------------------------------------------

    def _on_card_decision_toggled(self, _cand: CandidateItem) -> None:
        if self.active_group:
            self.active_group.reviewed = True
            self._refresh_group_list(preserve_selection=True)

    def _toggle_candidate_by_number(self, num: int) -> None:
        if not self.active_group or self.active_group.applied:
            return
        idx = num - 1
        if 0 <= idx < len(self.active_cards):
            self.active_cards[idx]._on_toggle_clicked()

    def _on_keep_best(self) -> None:
        if not self.active_group or self.active_group.applied:
            return
        apply_ai_edit_tags_and_defaults(self.active_group.candidates, set_decisions=True)
        self.active_group.reviewed = True
        for card in self.active_cards:
            card.refresh_decision_style()
        self._refresh_group_list(preserve_selection=True)

    def _on_keep_all(self) -> None:
        if not self.active_group or self.active_group.applied:
            return
        for c in self.active_group.candidates:
            c.decision = "keep"
        self.active_group.reviewed = True
        for card in self.active_cards:
            card.refresh_decision_style()
        self._refresh_group_list(preserve_selection=True)

    def _on_mark_reviewed_and_next(self) -> None:
        if not self.active_group:
            return
        self.active_group.reviewed = True
        cur_row = self.list_groups.currentRow()
        self._refresh_group_list(preserve_selection=True)
        # Advance to next group in filtered list
        if not self.filtered_groups:
            return
        if self.combo_filter.currentText() == "Unreviewed":
            # Current item disappeared from Unreviewed filter; stay at same row index
            next_row = min(cur_row, len(self.filtered_groups) - 1)
            self.list_groups.setCurrentRow(max(0, next_row))
        else:
            next_row = min(cur_row + 1, len(self.filtered_groups) - 1)
            self.list_groups.setCurrentRow(next_row)

    # ------------------------------------------------------------------
    # Batch Apply, Safe Removal, Undo & Audit Log
    # ------------------------------------------------------------------

    def _confirm_and_apply(self, target_groups: Sequence[DuplicateGroup]) -> None:
        eligible = [g for g in target_groups if not g.applied]
        if not eligible:
            QMessageBox.information(self, "Nothing to Apply", "No unapplied groups selected.")
            return

        # Safety check: warn if any group removes ALL candidates
        all_removed = [g.group_id for g in eligible if g.keep_count == 0]
        remove_count = sum(g.remove_count for g in eligible)
        reclaim = sum(g.reclaimable_bytes for g in eligible)
        mode = self.removal_mode
        q_root = self.quarantine_dir or self.default_quarantine

        if mode == "quarantine":
            dest_desc = f"Quarantine folder:\n{q_root}"
        else:
            dest_desc = "OS Recycle Bin / Trash"

        warn_text = ""
        if all_removed:
            warn_text = (
                f"\n\nWARNING: Group(s) {', '.join(map(str, all_removed))} have NO files marked 'Keep'!"
            )

        reply = QMessageBox.question(
            self,
            "Confirm Safe Removal",
            f"Apply decisions for {len(eligible)} group(s)?\n\n"
            f"• Files to remove: {remove_count} ({format_file_size(reclaim)})\n"
            f"• Destination: {dest_desc}\n"
            f"• Kept files will NOT be modified or touched.{warn_text}",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return

        result = apply_group_decisions(
            db=self.db,
            groups=eligible,
            action_type=mode,
            quarantine_root=q_root,
            log_dir=self.log_dir,
        )

        msg = (
            f"Applied Batch #{result.batch_id}: moved {result.moved_count} file(s) "
            f"({format_file_size(result.bytes_reclaimed)}) to {result.action_type}, "
            f"kept {result.kept_count}."
        )
        if result.log_csv_path:
            msg += f" Audit log saved: {result.log_csv_path}"
        self.append_log(msg)

        for err in result.errors:
            self.append_log(f"ERROR: {err}")

        self._refresh_group_list(preserve_selection=True)
        if self.active_group:
            self._render_group(self.active_group)

        if result.errors:
            QMessageBox.warning(
                self,
                "Completed with Warnings",
                msg + "\n\nSome files had errors:\n" + "\n".join(result.errors[:10]),
            )

    def _on_apply_current_group(self) -> None:
        if not self.active_group:
            QMessageBox.information(self, "No Active Group", "Select a group first.")
            return
        self._confirm_and_apply([self.active_group])

    def _on_apply_all_reviewed(self) -> None:
        reviewed = [g for g in self.groups if g.reviewed and not g.applied]
        if not reviewed:
            QMessageBox.information(
                self,
                "No Reviewed Groups",
                "Mark one or more groups as reviewed first (press Enter or toggle a decision).",
            )
            return
        self._confirm_and_apply(reviewed)

    def _on_undo_last(self) -> None:
        res = undo_last_action(self.db)
        self.append_log(res.message)
        for err in res.errors:
            self.append_log(f"UNDO WARNING: {err}")

        if res.restored_count > 0:
            QMessageBox.information(
                self,
                "Undo Complete",
                res.message + "\n\nClick 'Scan & Cluster' to re-index restored files if needed.",
            )
        else:
            QMessageBox.information(self, "Undo", res.message)

    def _on_export_audit_log(self) -> None:
        default_name = str(
            self.log_dir / f"audit_history_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        )
        out_path, _ = QFileDialog.getSaveFileName(
            self,
            "Export Audit Log",
            default_name,
            "CSV Files (*.csv);;JSON Files (*.json)",
        )
        if not out_path:
            return
        try:
            count = export_audit_history(self.db, out_path)
            self.append_log(f"Exported {count} audit record(s) to {out_path}")
            QMessageBox.information(
                self, "Export Complete", f"Exported {count} audit record(s) to:\n{out_path}"
            )
        except Exception as exc:
            QMessageBox.critical(self, "Export Failed", str(exc))

    def closeEvent(self, event) -> None:
        if hasattr(self, "date_tab"):
            self.date_tab.shutdown()
        if self._index_worker and self._index_worker.isRunning():
            self._index_worker.cancel()
            self._index_worker.wait(3000)
        if self._cluster_worker and self._cluster_worker.isRunning():
            self._cluster_worker.cancel()
            self._cluster_worker.wait(3000)
        self._thread_pool.waitForDone(2000)
        self.db.close()
        super().closeEvent(event)
