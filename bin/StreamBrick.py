"""Continuous lane-streaming multi-sentence brick planning and tensor helpers."""
from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import torch
import torch.nn.functional as F


@dataclass
class StreamBrickBatch:
    """Host-side manifest for one continuous lane-streaming multi-sentence brick."""
    joined_texts: list[str]
    lane_texts: list[list[str]]
    lane_sources: list[list[int]]
    lane_hard_eos: list[list[bool]]
    steps_after: list[list[int]]
    start_steps: list[int]
    start_stage: int | None
    stops_brick: list[bool]
    target: int
    separator: str = " "

    @property
    def counts(self) -> list[int]:
        return [len(items) for items in self.lane_texts]

    @property
    def all_sources(self) -> list[list[int]]:
        return [list(src) for src in self.lane_sources]

    @property
    def any_hard_eos(self) -> list[bool]:
        return [any(flags) if flags else True for flags in self.lane_hard_eos]

    def hard_eos_after(self, lane: int, completed: int) -> bool:
        """Document/window boundary flag after ``completed`` sentences on ``lane``."""
        flags = self.lane_hard_eos[lane]
        if completed <= 0 or not flags:
            return False
        idx = min(int(completed), len(flags)) - 1
        return bool(flags[idx])


class LaneStreamPlan(NamedTuple):
    """Per-lane sentence word-index boundaries for one contiguous stream brick."""
    starts: torch.Tensor       # [B, S] long: first unit index (inclusive) per packed sentence
    ends: torch.Tensor         # [B, S] long: last unit index (exclusive) per packed sentence
    count: torch.Tensor        # [B] long: number of packed sentences in each lane
    stops_brick: torch.Tensor  # [B] bool: True when finishing this lane signals brick stop
    target: int                # configured sentencesPerBrick
    max_packed: int            # max(1, max(count))

    def to(self, device) -> LaneStreamPlan:
        """Move tensor fields to ``device`` if needed."""
        if self.starts.device == device:
            return self
        return LaneStreamPlan(
            self.starts.to(device=device),
            self.ends.to(device=device),
            self.count.to(device=device),
            self.stops_brick.to(device=device),
            self.target,
            self.max_packed,
        )


def can_split_stream_separator(unit_span_fn, separator: str = " ") -> bool:
    """True iff ``unit_span_fn`` isolates adjacent sentences separated by ``separator``."""
    import Meronomy

    span_fn = unit_span_fn if unit_span_fn is not None else Meronomy.percept_spans
    sep_bytes = separator.encode("ascii", errors="replace")
    probe = f"a{separator}b".encode("ascii", errors="replace")
    spans = list(span_fn(probe))
    first = [k for k, (u_lo, u_hi) in enumerate(spans) if u_hi <= 1]
    second = [k for k, (u_lo, u_hi) in enumerate(spans) if u_lo >= 1 + len(sep_bytes)]
    return bool(first and second and second[0] > first[-1])


def build_lane_stream_plan(brick: StreamBrickBatch, *, unit_span_fn=None) -> LaneStreamPlan:
    """Compute word-index ``[starts, ends)`` spans aligned to the live unit tiler."""
    import Meronomy

    span_fn = unit_span_fn if unit_span_fn is not None else Meronomy.percept_spans
    B = len(brick.lane_texts)
    S = max(1, max((len(items) for items in brick.lane_texts), default=1))
    starts = torch.zeros((B, S), dtype=torch.long)
    ends = torch.zeros((B, S), dtype=torch.long)
    counts = torch.zeros((B,), dtype=torch.long)
    stops_brick = torch.tensor(brick.stops_brick, dtype=torch.bool)
    sep_bytes = brick.separator.encode("ascii", errors="replace")

    for b, items in enumerate(brick.lane_texts):
        counts[b] = len(items)
        if not items:
            continue
        encoded_items = [str(text).encode("ascii", errors="replace") for text in items]
        intervals = []
        offset = 0
        for j, raw_item in enumerate(encoded_items):
            if j > 0:
                offset += len(sep_bytes)
            lo = offset
            hi = offset + len(raw_item)
            intervals.append((lo, hi))
            offset = hi
        joined_bytes = sep_bytes.join(encoded_items)
        unit_spans = list(span_fn(joined_bytes))
        prev_end = 0
        for j, (lo, hi) in enumerate(intervals):
            inside = [k for k, (u_lo, u_hi) in enumerate(unit_spans) if lo <= u_lo and u_hi <= hi]
            if not inside:
                inside = [k for k, (u_lo, u_hi) in enumerate(unit_spans) if u_hi > lo and u_lo < hi]
            if inside:
                s_idx = max(prev_end, inside[0])
                e_idx = max(s_idx, inside[-1] + 1)
                starts[b, j] = s_idx
                ends[b, j] = e_idx
                prev_end = e_idx

    return LaneStreamPlan(
        starts=starts,
        ends=ends,
        count=counts,
        stops_brick=stops_brick,
        target=int(brick.target),
        max_packed=max(1, int(counts.max().item()) if counts.numel() else 1),
    )


def stream_round_budget(attention_budget: int, max_units: int, max_packed: int) -> int:
    """Shared compose-loop round budget for multi-sentence stream bricks."""
    packed = max(1, int(max_packed))
    cap = max(1, int(attention_budget)) * packed
    return min(cap, max(1, 4 * int(max_units) + 8 * packed))


def stream_sentence_limit(attention_budget: int, plan: LaneStreamPlan,
                          sent_idx: torch.Tensor) -> torch.Tensor:
    """Per-lane round cap for each lane's active packed sentence."""
    S = plan.starts.shape[1]
    safe_idx = sent_idx.clamp(0, S - 1)[:, None]
    units = (plan.ends.gather(1, safe_idx) - plan.starts.gather(1, safe_idx)).squeeze(1).clamp_min(0)
    in_range = sent_idx < plan.count
    per_sent = (4 * units + 8).clamp(min=1, max=max(1, int(attention_budget)))
    return torch.where(in_range, per_sent, per_sent.new_zeros(()))


def stream_active_live(full_live: torch.Tensor, word_slots: torch.Tensor,
                       plan: LaneStreamPlan, sent_idx: torch.Tensor) -> torch.Tensor:
    """Restrict ``full_live`` ``[B, W]`` to each lane's active sentence span."""
    S = plan.starts.shape[1]
    safe_idx = sent_idx.clamp(0, S - 1)[:, None]
    lo = plan.starts.gather(1, safe_idx)
    hi = plan.ends.gather(1, safe_idx)
    in_range = sent_idx < plan.count
    return full_live & in_range[:, None] & (word_slots >= lo) & (word_slots < hi)


def stream_active_own(base_own: torch.Tensor, occ_word_scope: torch.Tensor,
                      cur_live: torch.Tensor) -> torch.Tensor:
    """Zero out occurrences outside each lane's current active sentence words."""
    active_occ = (occ_word_scope & cur_live[:, :, None]).any(1)
    return torch.where(active_occ, base_own, base_own.new_zeros(()))


def step_stream_state(present: torch.Tensor, rounds_closed: torch.Tensor, plan: LaneStreamPlan,
                      sent_idx: torch.Tensor, completed: torch.Tensor,
                      lane_stopped: torch.Tensor, brick_stopping: torch.Tensor,
                      sent_rounds: torch.Tensor | None = None,
                      sent_limit: torch.Tensor | None = None):
    """Advance finished lanes to their next sentence and signal first-lane-done stop."""
    closed_eff = rounds_closed
    if sent_rounds is not None and sent_limit is not None:
        closed_eff = closed_eff | (sent_rounds >= sent_limit)
    finished = present & ~lane_stopped & closed_eff
    next_completed = completed + finished.long()
    hit_target = (finished & plan.stops_brick & (next_completed >= plan.count)).any()
    next_stopping = brick_stopping | hit_target
    can_advance = finished & ~next_stopping & (sent_idx + 1 < plan.count)
    next_sent_idx = sent_idx + can_advance.long()
    next_stopped = lane_stopped | (finished & ~can_advance) | next_stopping
    next_closed = torch.where(can_advance, torch.zeros_like(rounds_closed), closed_eff | next_stopping)
    return next_sent_idx, next_completed, next_stopped, next_stopping, can_advance, next_closed


def segment_remaining(taken: torch.Tensor, seg_id: torch.Tensor, max_segments: int) -> torch.Tensor:
    """Per-sentence remaining taken rounds ``[B, R]`` (inclusive, 0 when ``~taken``)."""
    B, _ = taken.shape
    max_s = max(1, int(max_segments))
    safe_seg = seg_id.clamp(0, max_s - 1)
    counts = taken.new_zeros((B, max_s), dtype=torch.long)
    counts.scatter_add_(1, safe_seg, taken.long())
    prior_segs = F.pad(counts.cumsum(1)[:, :-1], (1, 0))
    global_pos = taken.long().cumsum(1) - 1
    pos_in_seg = global_pos - prior_segs.gather(1, safe_seg)
    seg_len = counts.gather(1, safe_seg)
    rem = (seg_len - pos_in_seg).clamp_min(0)
    return torch.where(taken, rem, torch.zeros_like(rem))
