"""Cosine similarity matching, connected-component clustering, and ranking."""

from __future__ import annotations

import os
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PyQt6.QtCore import QThread, pyqtSignal

from db import Database, ImageRecord
from quality import QualityWeights, score_group_candidates

# Matches filenames whose stem ends with _AIEdit... (case-insensitive)
_AI_EDIT_RE = re.compile(r"^(?P<base>.+?)(?P<suffix>_aiedit.*)$", re.IGNORECASE)


def parse_ai_edit_stem(filename: str) -> Tuple[bool, str]:
    """Return (is_ai_edit, normalized_base_stem) for a filename.

    Example:
        '1978_slide_01_AIEdit_v2.tif' -> (True, '1978_slide_01')
        '1978_slide_01.tif'           -> (False, '1978_slide_01')
    """
    stem, _ = os.path.splitext(os.path.basename(filename))
    m = _AI_EDIT_RE.match(stem)
    if m:
        return True, m.group("base").lower()
    return False, stem.lower()


@dataclass
class CandidateItem:
    """One image inside a duplicate/similar candidate group."""

    record: ImageRecord
    quality_score: float
    similarity: float  # Cosine similarity to the group's best candidate (1.0 for best)
    is_best: bool = False
    decision: str = "remove"  # "keep" | "remove"
    role_tag: str = ""  # "" | "original" | "ai_edit"

    @property
    def path(self) -> str:
        return self.record.path

    @property
    def filename(self) -> str:
        return self.record.filename


@dataclass
class DuplicateGroup:
    """A cluster of visually similar / duplicate images for user review."""

    group_id: int
    candidates: List[CandidateItem] = field(default_factory=list)
    max_similarity: float = 0.0
    min_similarity: float = 0.0
    reviewed: bool = False
    applied: bool = False

    @property
    def best_candidate(self) -> Optional[CandidateItem]:
        for c in self.candidates:
            if c.is_best:
                return c
        return self.candidates[0] if self.candidates else None

    @property
    def has_warning(self) -> bool:
        return any(c.record.has_warning for c in self.candidates)

    @property
    def has_ai_edit_pair(self) -> bool:
        return any(c.role_tag == "ai_edit" for c in self.candidates)

    @property
    def keep_count(self) -> int:
        return sum(1 for c in self.candidates if c.decision == "keep")

    @property
    def remove_count(self) -> int:
        return sum(1 for c in self.candidates if c.decision == "remove")

    @property
    def reclaimable_bytes(self) -> int:
        return sum(c.record.file_size for c in self.candidates if c.decision == "remove")

    @property
    def display_title(self) -> str:
        best = self.best_candidate
        best_name = best.filename if best else "None"
        return f"Group {self.group_id} ({len(self.candidates)} matches) — Best: {best_name}"


def apply_ai_edit_tags_and_defaults(
    candidates: Sequence[CandidateItem],
    set_decisions: bool = True,
) -> None:
    """Tag _AIEdit... files as 'ai_edit' and matching base files as 'original'.

    When set_decisions is True, preserves the best candidate overall AND ensures
    that for every paired base name, both the best matching original and the best
    copy of each distinct AI edit stem default to 'keep'.
    """
    if not candidates:
        return

    parsed = [parse_ai_edit_stem(c.filename) for c in candidates]
    ai_bases = {base for is_edit, base in parsed if is_edit}

    for cand, (is_edit, base) in zip(candidates, parsed):
        if is_edit:
            cand.role_tag = "ai_edit"
        elif base in ai_bases:
            cand.role_tag = "original"
        else:
            cand.role_tag = ""

    if not set_decisions:
        return

    # Start by keeping the #1 ranked candidate and marking others remove
    for cand in candidates:
        cand.decision = "keep" if cand.is_best else "remove"

    if not ai_bases:
        return

    # Candidates are already ordered best-first by quality_score.
    # 1. Keep the highest-ranked original for each base name that has an AI edit.
    kept_original_bases = set()
    for cand, (is_edit, base) in zip(candidates, parsed):
        if cand.role_tag == "original" and base not in kept_original_bases:
            cand.decision = "keep"
            kept_original_bases.add(base)

    # 2. Keep the highest-ranked copy of each distinct AI edit stem.
    kept_edit_stems = set()
    for cand, (is_edit, _) in zip(candidates, parsed):
        if cand.role_tag == "ai_edit":
            stem_lower = os.path.splitext(cand.filename)[0].lower()
            if stem_lower not in kept_edit_stems:
                cand.decision = "keep"
                kept_edit_stems.add(stem_lower)


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1


def _pairwise_similarity(emb_a: np.ndarray, emb_b: np.ndarray) -> float:
    """Compute cosine similarity between two L2-normalized embeddings (1D or 4xD)."""
    if emb_a.ndim == 1 and emb_b.ndim == 1:
        return float(np.clip(np.dot(emb_a, emb_b), -1.0, 1.0))
    if emb_a.ndim == 2 and emb_b.ndim == 2:
        # Max similarity across 4 orientations
        s1 = float(np.max(emb_b @ emb_a[0]))
        s2 = float(np.max(emb_a @ emb_b[0]))
        return float(np.clip(max(s1, s2), -1.0, 1.0))
    a0 = emb_a[0] if emb_a.ndim == 2 else emb_a
    b0 = emb_b[0] if emb_b.ndim == 2 else emb_b
    return float(np.clip(np.dot(a0, b0), -1.0, 1.0))


def build_clusters(
    records: Sequence[ImageRecord],
    threshold: float = 0.90,
    weights: Optional[QualityWeights] = None,
    block_size: int = 1024,
    cancel_event: Optional[threading.Event] = None,
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
) -> List[DuplicateGroup]:
    """Group visually similar images using thresholded cosine similarity connected components."""
    valid = [r for r in records if r.embedding is not None]
    n = len(valid)
    if n < 2:
        return []

    first_emb = valid[0].embedding
    rot_mode = first_emb.ndim == 2
    dim = first_emb.shape[-1]

    # Stack normalized embeddings cleanly
    if not rot_mode:
        mat = np.stack([r.embedding.astype(np.float32) for r in valid], axis=0)
        # Ensure L2 normalization
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        mat = mat / norms
    else:
        # Shape: (N, 4, D)
        mat4 = np.stack([r.embedding.astype(np.float32) for r in valid], axis=0)
        norms = np.linalg.norm(mat4, axis=2, keepdims=True)
        norms[norms == 0] = 1.0
        mat4 = mat4 / norms
        mat0 = mat4[:, 0, :]  # (N, D)
        mat_flat = mat4.reshape((n * 4, dim))  # (N*4, D)

    # Optionally use PyTorch CUDA for large N matrix blocks
    use_cuda = False
    torch_mod = None
    if n >= 500:
        try:
            import torch

            if torch.cuda.is_available():
                use_cuda = True
                torch_mod = torch
        except ImportError:
            pass

    uf = _UnionFind(n)
    edge_sims: Dict[Tuple[int, int], float] = {}

    if use_cuda and torch_mod is not None and not rot_mode:
        t_mat = torch_mod.from_numpy(mat).to("cuda")
        for i0 in range(0, n, block_size):
            if cancel_event and cancel_event.is_set():
                return []
            i1 = min(n, i0 + block_size)
            if progress_cb:
                progress_cb(i0, n, f"Comparing images {i0 + 1}–{i1} of {n}...")
            sims = torch_mod.mm(t_mat[i0:i1], t_mat[i0:].T)
            mask = sims >= threshold
            idx = torch_mod.nonzero(mask, as_tuple=False).cpu().numpy()
            if len(idx):
                sims_np = sims.cpu().numpy()
                for r_local, c_local in idx:
                    gi = i0 + int(r_local)
                    gj = i0 + int(c_local)
                    if gj <= gi:
                        continue
                    val = float(sims_np[r_local, c_local])
                    uf.union(gi, gj)
                    edge_sims[(gi, gj)] = val
        del t_mat
    else:
        for i0 in range(0, n, block_size):
            if cancel_event and cancel_event.is_set():
                return []
            i1 = min(n, i0 + block_size)
            if progress_cb:
                progress_cb(i0, n, f"Comparing images {i0 + 1}–{i1} of {n}...")

            if not rot_mode:
                sims = mat[i0:i1] @ mat[i0:].T
            else:
                # Compare 0° of block against all 4 rotations of tail
                tail_flat = mat_flat[i0 * 4 :]
                raw = mat0[i0:i1] @ tail_flat.T  # (B, (n - i0) * 4)
                sims = raw.reshape((i1 - i0, n - i0, 4)).max(axis=2)

            rows_idx, cols_idx = np.where(sims >= threshold)
            for r_local, c_local in zip(rows_idx.tolist(), cols_idx.tolist()):
                gi = i0 + r_local
                gj = i0 + c_local
                if gj <= gi:
                    continue
                val = float(sims[r_local, c_local])
                uf.union(gi, gj)
                edge_sims[(gi, gj)] = val

    if progress_cb:
        progress_cb(n, n, "Ranking candidate groups...")

    # Collect connected components with >= 2 images
    components: Dict[int, List[int]] = {}
    for idx in range(n):
        root = uf.find(idx)
        components.setdefault(root, []).append(idx)

    raw_groups: List[DuplicateGroup] = []
    for member_indices in components.values():
        if len(member_indices) < 2:
            continue
        comp_records = [valid[i] for i in member_indices]
        scores = score_group_candidates(comp_records, weights=weights)

        # Sort by quality score descending, tiebreak by megapixels then path
        sorted_pairs = sorted(
            zip(member_indices, comp_records),
            key=lambda pair: (
                scores.get(pair[1].path, 0.0),
                pair[1].megapixels,
                pair[1].sharpness,
            ),
            reverse=True,
        )

        best_idx, best_rec = sorted_pairs[0]
        candidates: List[CandidateItem] = []
        sims_to_best: List[float] = []

        for rank, (orig_idx, rec) in enumerate(sorted_pairs):
            if rank == 0:
                sim = 1.0
            else:
                pair_key = (min(best_idx, orig_idx), max(best_idx, orig_idx))
                sim = edge_sims.get(pair_key)
                if sim is None:
                    sim = _pairwise_similarity(best_rec.embedding, rec.embedding)
                sims_to_best.append(sim)

            candidates.append(
                CandidateItem(
                    record=rec,
                    quality_score=scores.get(rec.path, 0.0),
                    similarity=round(float(sim), 4),
                    is_best=(rank == 0),
                    decision="keep" if rank == 0 else "remove",
                )
            )

        apply_ai_edit_tags_and_defaults(candidates, set_decisions=True)

        max_sim = max(sims_to_best) if sims_to_best else 1.0
        min_sim = min(sims_to_best) if sims_to_best else 1.0
        raw_groups.append(
            DuplicateGroup(
                group_id=0,
                candidates=candidates,
                max_similarity=round(float(max_sim), 4),
                min_similarity=round(float(min_sim), 4),
            )
        )

    # Sort groups: highest similarity first, then largest cluster first
    raw_groups.sort(key=lambda g: (g.max_similarity, len(g.candidates)), reverse=True)
    for gid, grp in enumerate(raw_groups, start=1):
        grp.group_id = gid

    return raw_groups


def rerank_groups(
    groups: Sequence[DuplicateGroup],
    weights: QualityWeights,
    reset_unreviewed_decisions: bool = True,
) -> None:
    """Recompute quality scores and best-candidate badges using updated weights."""
    for grp in groups:
        records = [c.record for c in grp.candidates]
        scores = score_group_candidates(records, weights=weights)
        for c in grp.candidates:
            c.quality_score = scores.get(c.path, 0.0)

        grp.candidates.sort(
            key=lambda c: (c.quality_score, c.record.megapixels, c.record.sharpness),
            reverse=True,
        )
        best = grp.candidates[0]
        for idx, c in enumerate(grp.candidates):
            c.is_best = idx == 0
            if idx == 0:
                c.similarity = 1.0
            elif best.record.embedding is not None and c.record.embedding is not None:
                c.similarity = round(
                    _pairwise_similarity(best.record.embedding, c.record.embedding), 4
                )
        should_reset = reset_unreviewed_decisions and not grp.reviewed and not grp.applied
        apply_ai_edit_tags_and_defaults(grp.candidates, set_decisions=should_reset)


class ClusterWorker(QThread):
    """Background worker that loads embeddings from SQLite and builds review clusters."""

    progress = pyqtSignal(int, int, str)
    log_message = pyqtSignal(str)
    finished_clustering = pyqtSignal(list, str)  # List[DuplicateGroup], summary

    def __init__(
        self,
        db: Database,
        root_folders: Sequence[str],
        model_key: str,
        rot_invariant: bool,
        threshold: float,
        weights: QualityWeights,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.db = db
        self.root_folders = list(root_folders)
        self.model_key = model_key
        self.rot_invariant = rot_invariant
        self.threshold = threshold
        self.weights = weights
        self._cancel_event = threading.Event()

    def cancel(self) -> None:
        self._cancel_event.set()

    def run(self) -> None:
        t0 = time.time()
        try:
            self.progress.emit(0, 100, "Loading cached embeddings...")
            records = self.db.get_valid_images(
                self.root_folders,
                self.model_key,
                self.rot_invariant,
                verify_exists=True,
            )
            if self._cancel_event.is_set():
                self.finished_clustering.emit([], "Clustering cancelled.")
                return

            if len(records) < 2:
                msg = f"Loaded {len(records)} indexed image(s); need at least 2 to find matches."
                self.log_message.emit(msg)
                self.finished_clustering.emit([], msg)
                return

            self.log_message.emit(
                f"Clustering {len(records)} images at similarity threshold {self.threshold:.2f}..."
            )
            groups = build_clusters(
                records=records,
                threshold=self.threshold,
                weights=self.weights,
                cancel_event=self._cancel_event,
                progress_cb=lambda done, total, label: self.progress.emit(done, total, label),
            )
            if self._cancel_event.is_set():
                self.finished_clustering.emit([], "Clustering cancelled.")
                return

            elapsed = time.time() - t0
            total_matches = sum(len(g.candidates) for g in groups)
            msg = (
                f"Found {len(groups)} match group(s) covering {total_matches} image(s) "
                f"at threshold {self.threshold:.2f} ({elapsed:.2f}s)."
            )
            self.log_message.emit(msg)
            self.finished_clustering.emit(groups, msg)
        except Exception as exc:
            err = f"Clustering failed: {type(exc).__name__}: {exc}"
            self.log_message.emit(err)
            self.finished_clustering.emit([], err)
