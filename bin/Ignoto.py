"""Unexplained perceptual residual (`ignoto`) and demand-driven chunk manufacture.

Perception stays read-only on durable tables during a sentence. When a
reading's returned parts are too small (fragmented multi-part cover) or a
whole leaves unexplained residual relative to cognition's explanation,
:class:`ChunkDemandQueue` accumulates need so intersentence consolidation only
manufactures chunks that were repeatedly needed.
"""
from typing import NamedTuple

import torch


class IgnotoReading(NamedTuple):
    """Per-pole unexplained residual ``[..., 2]``, scalar magnitude, and active mask."""

    residual: torch.Tensor
    magnitude: torch.Tensor
    active: torch.Tensor


def ignoto_residual(observed, explained, *, covered=None, threshold=0.0):
    """Compute non-negative unexplained perceptual mass per For/Against pole.

    Pure-tensor and branchless for ``torch.compile(fullgraph=True)``. Unexamined
    cells (where ``covered`` is False) carry zero residual.
    """
    raw = (observed.float() - explained.float()).clamp_min(0.)
    if covered is not None:
        raw = torch.where(covered[..., None], raw, 0.)
    magnitude = raw.amax(-1)
    active = magnitude > threshold
    if covered is not None:
        active = active & covered
    return IgnotoReading(raw, magnitude, active)


def surface_ignoto(readout, *, covered=None, threshold=0.0):
    """Adapter for Stage 2 ``SensoryField.Readout(observed, imagined, ...)``."""
    return ignoto_residual(readout.observed, readout.imagined, covered=covered, threshold=threshold)


def part_cover_ignoto(tile_counts, active, *, max_parts=None):
    """Fragmentation residual when a unit is covered by too-small parts.

    Returns ``(residual, fragmented)``: ``0`` for single-whole covers
    (``tile_counts <= 1``) or inactive slots, ``1 - 1 / tile_counts`` for
    multi-part covers, and ``1.0`` where ``tile_counts > max_parts``.
    """
    counts = tile_counts.clamp_min(1).float()
    too_small = active & (tile_counts > 1)
    residual = torch.where(too_small, 1.0 - counts.reciprocal(), 0.0)
    if max_parts is not None:
        residual = torch.where(active & (tile_counts > int(max_parts)), 1.0, residual)
    return residual, too_small


class ChunkDemandQueue:
    """Deferred intersentence chunk-manufacture demand accumulator."""

    def __init__(self, *, threshold=3, min_ignoto=0.25, enabled=False, min_length=2):
        self.threshold = int(threshold)
        self.min_ignoto = float(min_ignoto)
        self.enabled = bool(enabled)
        self.min_length = int(min_length)
        if self.threshold < 0:
            raise ValueError(f"ChunkDemandQueue threshold must be non-negative, got {self.threshold}")
        if not 0.0 <= self.min_ignoto <= 1.0:
            raise ValueError(f"ChunkDemandQueue min_ignoto must lie in [0, 1], got {self.min_ignoto}")
        self._demand: dict[bytes, tuple[int, float]] = {}

    def __len__(self):
        return len(self._demand)

    def clear(self):
        self._demand.clear()

    def record_need(self, raw: bytes, ignoto: float) -> bool:
        """Record one sighting of unexplained/fragmented residual for ``raw``."""
        raw = bytes(raw)
        score = float(ignoto)
        if len(raw) < self.min_length or score < self.min_ignoto:
            return False
        prev_count, prev_max = self._demand.get(raw, (0, 0.0))
        self._demand[raw] = (prev_count + 1, max(prev_max, score))
        return True

    def record_spans(self, raw_spans, ignoto_values) -> int:
        """Record a batch of ``(raw_bytes, ignoto_score)`` pairs."""
        recorded = 0
        for raw, score in zip(raw_spans, ignoto_values, strict=True):
            if self.record_need(raw, float(score)):
                recorded += 1
        return recorded

    def has_need(self, raw: bytes) -> bool:
        return bytes(raw) in self._demand

    def need_count(self, raw: bytes) -> int:
        return self._demand.get(bytes(raw), (0, 0.0))[0]

    def is_due(self, raw: bytes, *, threshold: int | None = None) -> bool:
        limit = self.threshold if threshold is None else int(threshold)
        return self.need_count(raw) >= limit

    def retire_delimiters(self, delim_bytes: set[int]) -> int:
        """Drop queued demand crossing any active delimiter byte."""
        if not delim_bytes or not self._demand:
            return 0
        stale = [raw for raw in tuple(self._demand) if any(b in delim_bytes for b in raw)]
        for raw in stale:
            del self._demand[raw]
        return len(stale)

    def consume(self, promoted) -> int:
        """Remove keys handled by intersentence manufacture."""
        removed = 0
        for raw in promoted:
            if self._demand.pop(bytes(raw), None) is not None:
                removed += 1
        return removed

    def state_dict(self):
        return {
            'threshold': self.threshold,
            'min_ignoto': self.min_ignoto,
            'enabled': self.enabled,
            'min_length': self.min_length,
            'demand': dict(self._demand),
        }

    def load_state_dict(self, state):
        if not state:
            return
        self.threshold = int(state.get('threshold', self.threshold))
        self.min_ignoto = float(state.get('min_ignoto', self.min_ignoto))
        self.enabled = bool(state.get('enabled', self.enabled))
        self.min_length = int(state.get('min_length', self.min_length))
        self._demand = {bytes(k): (int(v[0]), float(v[1])) for k, v in state.get('demand', {}).items()}
