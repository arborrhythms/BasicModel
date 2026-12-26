"""Continuous lane-streaming multi-sentence brick planning and tensor helpers."""
from __future__ import annotations

from dataclasses import dataclass, replace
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
    continuous: bool = False
    batch_rounds: int = 0
    rounds_per_commit: int = 0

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


def interval_capacity(unit_spans, byte_count):
    """Bound distinct byte, bracket and property-run intervals.

    Singletons already have a byte seat. A two-byte run spanning its
    bracket also needs no extra seat. Longer brackets can add at most
    floor(length / 2) disjoint multi-byte property runs.
    """
    return byte_count + sum(1 + ((hi - lo) // 2 if hi - lo > 2 else 0)
                            for lo, hi in unit_spans if hi - lo > 1)


class LaneStreamPlan(NamedTuple):
    """Per-lane sentence word-index boundaries for one contiguous stream brick."""
    starts: torch.Tensor       # [B, S] long: first unit index (inclusive) per packed sentence
    ends: torch.Tensor         # [B, S] long: last unit index (exclusive) per packed sentence
    count: torch.Tensor        # [B] long: number of packed sentences in each lane
    stops_brick: torch.Tensor  # [B] bool: True when finishing this lane signals brick stop
    target: int                # configured sentencesPerBrick
    max_packed: int            # max(1, max(count))
    max_words: int = 0         # widest manifest interval, zero if unavailable
    max_occurrences: int = 0   # byte and property seats for one sentence
    round_bound: int = 0      # latest possible drain, computed while packing

    refill_until: int = 0
    document_end: torch.Tensor | None = None
    latest_start: torch.Tensor | None = None
    rounds_per_unit: int = 4
    wave_rounds: tuple[int, ...] = ()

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
            self.max_packed, self.max_words, self.max_occurrences, self.round_bound, self.refill_until,
            None if self.document_end is None else self.document_end.to(device),
            None if self.latest_start is None else self.latest_start.to(device), self.rounds_per_unit, self.wave_rounds,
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


def refill_deadline(depth, attention_budget):
    """Target 5/8 of the worst-case horizon including a 1/8 sentence drain."""
    return max(1, (5 * depth - 1) * attention_budget // 8)


def packed_horizon(widths, caps, ceiling, cutoff=0):
    """Choose a whole-sentence drain horizon from the admitted host manifest.

    Score only reachable FIFO endpoints, assuming each sentence uses its
    entire allowance. Never trade away the first sentence or start after
    cutoff. Earlier actual closes can still admit more work on that lane.
    A shorter barrier changes the learning prefix, so this is opt-in.
    """
    from collections import Counter
    finishes = Counter()
    floor = max((row[0] for row in caps if row), default=1)
    floor = max(floor, min(cutoff, ceiling))
    for units, lane in zip(widths, caps, strict=True):
        tick = 0
        for words, duration in zip(units, lane, strict=True):
            if (cutoff and tick >= cutoff) or tick + duration > ceiling:
                break
            tick += duration
            finishes[max(floor, tick)] += words
    # Maximize useful units per scheduled tick. Break ties in favor of
    # more work per update. Integer comparison avoids floating point ties.
    best, served, current = ceiling, 0, 0
    for tick, units in sorted(finishes.items()):
        current += units
        if current and current * best >= served * tick:
            best, served = tick, current
    return best


def build_lane_stream_plan(brick: StreamBrickBatch, *, unit_span_fn=None, attention_budget=None,
                           ring=False, pack_drain=False, rounds_per_unit=4, waves=False) -> LaneStreamPlan:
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

    widths = [[0] * len(items) for items in brick.lane_texts]
    max_words = max_occurrences = 1
    for b, items in enumerate(brick.lane_texts):
        counts[b] = len(items)
        if not items:
            continue
        encoded_items = [str(text).encode("ascii", errors="replace") for text in items]
        if ring:
            # No separator tokens in the sentence journal. Each source
            # receives its own tiling and a contiguous run of word IDs.
            offset = 0
            for j, raw in enumerate(encoded_items):
                spans = list(span_fn(raw))
                n = len(spans)
                starts[b, j], ends[b, j] = offset, offset + n
                offset += n
                widths[b][j] = n
                max_words = max(max_words, n)
                max_occurrences = max(max_occurrences, interval_capacity(spans, len(raw)))
            continue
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
                widths[b][j] = e_idx - s_idx
                max_words = max(max_words, e_idx - s_idx)
                units = unit_spans[s_idx:e_idx]
                if units:
                    extent = units[-1][1] - units[0][0]
                    max_occurrences = max(max_occurrences, interval_capacity(units, extent))
                prev_end = e_idx

    refill_until, documents = 0, None
    if ring:
        # Reserve the last slot of every lane for the drain. The final
        # possible admission is the sum of the preceding sentence caps.
        caps = [[min(attention_budget, rounds_per_unit * n + 8) for n in row] for row in widths]
        refill_until = max(refill_deadline(brick.target, attention_budget),
                           1 + max(sum(row[:-1]) for row in caps))
        if brick.continuous:
            # No shared admission deadline. Optional first-finisher drain
            # follows stops_brick and never changes another lane's index.
            refill_until = 0
        else:
            stops_brick.zero_()
        documents = torch.tensor([row + [False]*(S-len(row)) for row in brick.lane_hard_eos],
                                 dtype=torch.bool)

    latest_start = None
    if ring and not (brick.continuous and any(brick.stops_brick)):
        bound = max(map(sum, caps))
        if brick.rounds_per_commit:
            refill_until = brick.rounds_per_commit
            # Only starts strictly before the cutoff can enter the drain.
            bound = drain_bound_for_cutoff(caps, refill_until)
            # Reserve only the excess of the longest sentence over the
            # one-unit cap. A successor that cannot finish by the barrier
            # remains unread. Never truncate a first sentence or a short
            # interval which cannot even cover one sentence cap.
            durations = [n for lane in caps for n in lane]
            if durations and refill_until >= max(durations):
                bound = min(bound, refill_until + max(durations) - min(rounds_per_unit + 8, min(durations)))
                limits = (rounds_per_unit * (ends - starts) + 8).clamp_max(attention_budget)
                latest_start = (bound - limits).clamp_max(refill_until - 1)
        if brick.batch_rounds:
            # A lane owns its slot for a whole sentence. Its next start
            # depends only on its own close tick and next sentence cap.
            # Guarantee progress even for a long first sentence.
            first = max(row[0] for row in caps if row)
            bound = min(bound, max(first, brick.batch_rounds))
            latest_start = bound - (rounds_per_unit * (ends-starts).clamp_min(1) + 8).clamp_max(attention_budget)
    else:
        bound = drain_bound(widths, brick.stops_brick, attention_budget, rounds_per_unit) if attention_budget else 0
    if pack_drain and ring and latest_start is not None:
        bound = packed_horizon(widths, caps, bound, brick.rounds_per_commit)
        limits = (ends - starts).clamp_min(int(bool(brick.batch_rounds)))
        latest_start = torch.minimum(latest_start, bound - (rounds_per_unit * limits + 8).clamp_max(attention_budget))
    if ring and latest_start is not None:
        # Tighten execution only. Do not move the admission cut, which
        # would change the consumed prefix or the weight version.
        bound = last_possible_finish(caps, bound, refill_until if brick.rounds_per_commit else 0)
    wave_rounds = ()
    if waves and attention_budget:
        if not ring:
            caps = [[min(attention_budget, rounds_per_unit * n + 8) for n in row] for row in widths]
            documents = torch.tensor([row + [False]*(S-len(row)) for row in brick.lane_hard_eos],
                                     dtype=torch.bool)
        if brick.rounds_per_commit and latest_start is None:
            latest_start = torch.full_like(starts, refill_until - 1)
        # A barrier costs the longest sentence in each column, which can
        # belong to a different lane in every wave.
        wave_rounds = tuple(max(row[k] for row in caps if k < len(row)) for k in range(S))
        bound = sum(wave_rounds)
    return LaneStreamPlan(
        wave_rounds=wave_rounds, starts=starts,
        ends=ends,
        count=counts,
        stops_brick=stops_brick,
        target=int(brick.target),
        max_packed=S, max_words=max_words, max_occurrences=max_occurrences,
        refill_until=refill_until, document_end=documents,
        round_bound=bound, latest_start=latest_start, rounds_per_unit=rounds_per_unit,
    )


def last_possible_finish(caps, bound, cutoff=0):
    """Latest reachable finish, given an already fixed admission policy."""
    last = 0
    for lane in caps:
        prior = 0
        for i, duration in enumerate(lane):
            latest = bound - duration
            if cutoff:
                latest = min(latest, cutoff - 1)
            # At least one ordinary tick per previously admitted sentence.
            if i and i > latest:
                break
            prior = min(prior, latest) + duration
            last = max(last, prior)
    return max(1, last)


def drain_bound_for_cutoff(caps, cutoff):
    last = 0
    for lane in caps:
        prefix = 0
        for j, duration in enumerate(lane):
            if j >= cutoff:
                break
            last = max(last, min(prefix, cutoff-1) + duration)
            prefix += duration
    return max(1, last)


def drain_bound(widths, stops, attention_budget, rounds_per_unit=4):
    """Upper bound on executed rounds from the host packing manifest alone.

    Every target lane must finish by the sum of its sentence caps.
    The last admission is strictly before the earliest such deadline.
    A draining lane can spend at most one more sentence cap after admission.
    """
    caps = [[min(max(1, attention_budget), rounds_per_unit * n + 8) for n in lane] for lane in widths]
    deadline = min((sum(lane) for lane, stop in zip(caps, stops, strict=True) if stop and lane),
                   default=None)
    if deadline is None:
        return max(1, max(map(sum, caps), default=0))
    return drain_bound_for_cutoff(caps, deadline)


def stream_round_budget(attention_budget: int, max_units: int, max_packed: int, rounds_per_unit=4) -> int:
    """Shared compose-loop round budget for multi-sentence stream bricks."""
    packed = max(1, int(max_packed))
    cap = max(1, int(attention_budget)) * packed
    return min(cap, max(1, rounds_per_unit * int(max_units) + 8 * packed))


def sentence_limits(plan, budget):
    """Compile duration once per admission, including zero for absent slots."""
    slots = torch.arange(plan.max_packed, device=plan.starts.device)
    cap = (plan.rounds_per_unit * (plan.ends - plan.starts).clamp_min(0) + 8).clamp_max(max(1, budget))
    return torch.where(slots < plan.count[:, None], cap, 0)


def stream_sentence_limit(attention_budget: int, plan: LaneStreamPlan,
                          sent_idx: torch.Tensor) -> torch.Tensor:
    """Per-lane round cap for each lane's active packed sentence."""
    S = plan.starts.shape[1]
    safe_idx = sent_idx.clamp(0, S - 1)[:, None]
    units = (plan.ends.gather(1, safe_idx) - plan.starts.gather(1, safe_idx)).squeeze(1).clamp_min(0)
    in_range = sent_idx < plan.count
    per_sent = (plan.rounds_per_unit * units + 8).clamp(min=1, max=max(1, int(attention_budget)))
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
                      sent_limit: torch.Tensor | None = None, turn=None):
    """Admit until the first target closes, then drain each in-flight sentence once."""
    closed_eff = rounds_closed
    if sent_rounds is not None and sent_limit is not None:
        closed_eff = closed_eff | (sent_rounds >= sent_limit)
    finished = present & ~lane_stopped & closed_eff
    next_completed = completed + finished.long()
    if plan.latest_start is None:
        hit_target = (finished & plan.stops_brick & (next_completed >= plan.count)).any()
        next_stopping = brick_stopping | hit_target
        can_advance = finished & ~next_stopping & (sent_idx + 1 < plan.count)
    else:
        # Rebatch in place. A new sentence inherits its stream's physical
        # row, avoiding an STM gather or a global fastest-lane predicate.
        successor = sent_idx + 1
        slot = successor.clamp_max(plan.max_packed - 1)
        latest = plan.latest_start.gather(1, slot[:, None]).squeeze(1)
        can_advance = finished & (successor < plan.count) & (turn <= latest)
        next_stopping = brick_stopping
    next_sent_idx = sent_idx + can_advance.long()
    # Closing admission never interrupts a sentence already in progress.
    next_stopped = lane_stopped | (finished & ~can_advance)
    next_closed = torch.where(can_advance, torch.zeros_like(rounds_closed), closed_eff | next_stopped)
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


class StreamBankWindow(NamedTuple):
    """Per-lane packed active-sentence word and occurrence indices into a ``PerceptBank``."""
    word_idx: torch.Tensor         # [B, S, W_win] long
    word_valid: torch.Tensor       # [B, S, W_win] bool
    occ_idx: torch.Tensor          # [B, S, O_win] long
    occ_valid: torch.Tensor        # [B, S, O_win] bool
    occ_local_token: torch.Tensor  # [B, S, O_win] long
    W_full: int
    O_full: int
    W_win: int
    O_win: int
    token_pairs: torch.Tensor | None = None   # [B,S,O_win,2] original and local
    live: torch.Tensor | None = None
    occupied: torch.Tensor | None = None


def build_stream_window(bank, full_live: torch.Tensor, occ_word_scope: torch.Tensor,
                        plan: LaneStreamPlan | None) -> StreamBankWindow | None:
    """Build fixed per-sentence word and occurrence gather indices once before the compose loop."""
    if (plan is None or bank is None or full_live is None or occ_word_scope is None
            or getattr(bank, 'values', None) is not None
            or getattr(bank, 'image_offset', None) is not None):
        return None
    B, W_full = full_live.shape
    O_full = int(bank.token.shape[1])
    S = int(plan.starts.shape[1])
    if W_full == 0 or O_full == 0 or S <= 1:
        return None
    W_win = plan.max_words or W_full
    if W_win >= W_full:
        return None

    device = full_live.device
    lo = plan.starts[:, :, None]
    hi = plan.ends[:, :, None]
    s_ids = torch.arange(S, device=device)[None, :, None]
    in_plan = s_ids < plan.count[:, None, None]

    w_off = torch.arange(W_win, device=device)[None, None, :]
    word_valid = in_plan & (lo + w_off < hi)
    word_idx = (lo + w_off).clamp(0, max(0, W_full - 1))

    w_slots = torch.arange(W_full, device=device)[None, None, :]
    sent_live = full_live[:, None, :] & in_plan & (w_slots >= lo) & (w_slots < hi)
    occ_mask = (occ_word_scope[:, None, :, :] & sent_live[:, :, :, None]).any(2)  # [B, S, O_full]
    # A bank without opening geometry can still window the word axis.
    O_win = min(O_full, getattr(bank, 'stream_occurrences', 0) or O_full)
    if O_win < O_full:
        from Meaning import require_sentence_tensor
        require_sentence_tensor(occ_mask.sum(-1) <= O_win, 'sentence occurrence window overflow',
                                OverflowError, streams=True)

    o_slots = torch.arange(O_full, device=device)[None, None, :]
    order_key = torch.where(occ_mask, o_slots, O_full + o_slots)
    occ_idx = order_key.argsort(dim=-1)[:, :, :O_win]
    occ_valid = occ_mask.gather(2, occ_idx)

    raw_tok = bank.token[:, None, :].expand(B, S, O_full).gather(2, occ_idx)
    in_span = occ_valid & (raw_tok >= lo) & (raw_tok < hi)
    occ_local_token = torch.where(in_span, raw_tok - lo, raw_tok.new_full((), -1))

    # Indexing may be installed after this plan. Keep one pair table
    # with a view of the local column for the non-indexed path.
    token_pairs = torch.stack((raw_tok, occ_local_token), -1)
    return StreamBankWindow(
        word_idx=word_idx,
        word_valid=word_valid,
        occ_idx=occ_idx,
        occ_valid=occ_valid,
        occ_local_token=token_pairs[..., 1],
        token_pairs=token_pairs,
        live=sent_live,
        occupied=occ_mask,
        W_full=int(W_full),
        O_full=O_full,
        W_win=W_win,
        O_win=O_win,
    )


def slice_stream_bank(window, bank, sent_idx, own, *, expected=None, location=None, attachment=None):
    """Gather the active sentence and select at most one cortex of occurrences."""
    from BasicPercepts import _PERCEPT_BANK_FIELDS
    if window is None:
        w_idx = torch.arange(bank.where.size(1), device=own.device)[None].expand_as(bank.where[..., 0])
        w_valid = bank.where[..., 1] > bank.where[..., 0]
        o_idx = torch.arange(bank.token.size(1), device=own.device)[None].expand_as(bank.token)
        o_valid = bank.span[..., 1] > bank.span[..., 0]
    else:
        safe_s = sent_idx.clamp(0, window.word_idx.shape[1] - 1)
        lane = torch.arange(len(sent_idx), device=own.device)
        w_idx, w_valid, o_idx, o_valid = (t[lane, safe_s] for t in window[:4])
    chosen = None
    if bank.indexed is not None:
        from SensoryCortex import select
        o_idx, o_valid, chosen = select(bank, own, expected, location, attachment, o_idx, o_valid,
                                        bank.indexed.capacity, return_positions=True)
    source_token = None
    if window is None:
        source_token = o_tok = bank.token.gather(1, o_idx)
    elif bank.indexed is not None and window.token_pairs is not None:
        # The attention ranking changes, but its global and sentence-relative
        # addresses are fixed for this page. Read both with one selection.
        if chosen is None:
            tokens = window.token_pairs[lane, safe_s]
        else:
            tokens = window.token_pairs[lane[:, None], safe_s[:, None], chosen]
        source_token, o_tok = tokens.unbind(-1)
    elif bank.indexed is not None:
        source_token = bank.token.gather(1, o_idx)
        offset = source_token - w_idx[:, :1]
        o_tok = torch.where(o_valid & (offset >= 0) & (offset < w_valid.long().sum(1, keepdim=True)), offset, -1)
    else:
        o_tok = window.occ_local_token[lane, safe_s]

    span = bank.span.gather(1, o_idx[..., None].expand(-1, -1, 2)).masked_fill(~o_valid[..., None], 0)
    time = bank.time.gather(1, o_idx).masked_fill(~o_valid, -1)
    if bank.indexed is None:
        table = bank.table.gather(1, o_idx[..., None].expand(-1, -1, bank.table.shape[-1])) * o_valid[..., None]
    else:
        from SensoryCortex import materialize
        table = materialize(bank, o_idx, o_valid, span, source_token)
    activity = bank.activity.gather(1, o_idx) * o_valid
    win_own = own.gather(1, o_idx) * o_valid

    where = bank.where.gather(1, w_idx[..., None].expand(-1, -1, 2)).masked_fill(~w_valid[..., None], -1)
    when = bank.when.gather(1, w_idx[..., None].expand(-1, -1, 2)).masked_fill(~w_valid[..., None], 0)
    when_band = (
        None if bank.when_band is None else
        bank.when_band.gather(1, w_idx[..., None].expand(-1, -1, bank.when_band.shape[-1])) * w_valid[..., None]
    )

    scope = bank.scope
    if scope is not None:
        s_w = scope.gather(1, w_idx[..., None].expand(-1, -1, scope.shape[2]))
        scope = s_w.gather(2, o_idx[:, None, :].expand(-1, w_idx.size(1), -1))
        scope = scope & w_valid[:, :, None] & o_valid[:, None, :]

    part_support = bank.part_support if bank.indexed is None else None
    if part_support is not None:
        R_ps = part_support.shape[0]
        part_support = part_support.gather(2, o_idx[None].expand(R_ps, -1, -1)) & o_valid[None]

    cortex = bank.cortex if bank.indexed is None else bank.indexed.factors
    if cortex is not None:
        from SensoryCortex import expand_factors
        cortex = expand_factors(tuple(t.gather(2, o_idx[None].expand(t.size(0), -1, -1)) * o_valid[None]
                                      for t in cortex))
    read_basis = bank.read_basis if cortex is None else None
    if read_basis is not None:
        sliced = []
        for t in read_basis:
            R_b = t.shape[0]
            sliced.append(t.gather(2, o_idx[None].expand(R_b, -1, -1)) * o_valid[None])
        read_basis = tuple(sliced)

    place_axes = bank.place_axes
    if place_axes is not None:
        (os, oe), (rs, re) = place_axes
        o_exp = o_idx[..., None].expand(-1, -1, os.shape[-1])
        w_exp = w_idx[..., None].expand(-1, -1, rs.shape[-1])
        place_axes = (
            (os.gather(1, o_exp) * o_valid[..., None], oe.gather(1, o_exp) * o_valid[..., None]),
            (rs.gather(1, w_exp) * w_valid[..., None], re.gather(1, w_exp) * w_valid[..., None]),
        )

    win_bank = object.__new__(type(bank))
    for name in _PERCEPT_BANK_FIELDS:
        object.__setattr__(win_bank, name, getattr(bank, name))
    object.__setattr__(win_bank, 'indexed', None)
    object.__setattr__(win_bank, 'span', span)
    object.__setattr__(win_bank, 'token', o_tok)
    object.__setattr__(win_bank, 'source_token', source_token)
    object.__setattr__(win_bank, 'time', time)
    object.__setattr__(win_bank, 'table', table)
    object.__setattr__(win_bank, 'activity', activity)
    object.__setattr__(win_bank, 'where', where)
    object.__setattr__(win_bank, 'when', when)
    object.__setattr__(win_bank, 'when_band', when_band)
    object.__setattr__(win_bank, 'scope', scope)
    object.__setattr__(win_bank, 'part_support', part_support)
    object.__setattr__(win_bank, 'read_basis', read_basis)
    object.__setattr__(win_bank, 'cortex', cortex)
    object.__setattr__(win_bank, 'place_axes', place_axes)
    return win_bank, win_own, w_idx, w_valid, o_idx, o_valid


def _scatter_dim(src: torch.Tensor, idx: torch.Tensor, valid: torch.Tensor,
                 full_size: int, dim: int, fill_value=0) -> torch.Tensor:
    """Out-of-place collision-free scatter of ``src`` along ``dim`` via sentinel slot ``full_size``."""
    out_shape = list(src.shape)
    out_shape[dim] = full_size + 1
    out = src.new_full(out_shape, fill_value)

    # idx and valid have shape [B, win_size]; batch axis is always 0 for dim==1, or 1 for dim>=2.
    batch_dim = 0 if dim == 1 else (1 if src.ndim >= 3 and idx.shape[0] == src.shape[1] else 0)
    bcast_shape = [1] * src.ndim
    bcast_shape[batch_dim] = idx.shape[0]
    bcast_shape[dim] = idx.shape[1]

    dst = torch.where(valid, idx, full_size).reshape(bcast_shape).expand_as(src)
    valid_exp = valid.reshape(bcast_shape).expand_as(src)
    vals = src & valid_exp if src.dtype == torch.bool else torch.where(valid_exp, src, fill_value)
    return out.scatter(dim, dst, vals).narrow(dim, 0, full_size)


def unpad_conceptual_field(win_field, bank, owner, w_idx: torch.Tensor, w_valid: torch.Tensor,
                           W_full: int):
    """Scatter a windowed ``ConceptualField`` back onto full-brick word width."""
    updates = dict(
        evidence=_scatter_dim(win_field.evidence, w_idx, w_valid, W_full, dim=2, fill_value=0.),
        where=bank.where,
        when=bank.when,
        wires=owner._reading_wires(bank, None),
    )
    if win_field.primed is not None:
        updates['primed'] = _scatter_dim(win_field.primed, w_idx, w_valid, W_full, dim=2, fill_value=0.)
    if win_field.sums is not None:
        updates['sums'] = _scatter_dim(win_field.sums, w_idx, w_valid, W_full, dim=2, fill_value=0.)
    return replace(win_field, **updates)


def unpad_percept_field(win_percepts, bank, w_idx: torch.Tensor, w_valid: torch.Tensor,
                        o_idx: torch.Tensor, o_valid: torch.Tensor, W_full: int, O_full: int):
    """Scatter a windowed ``PerceptField`` back onto full-brick word and occurrence widths."""
    updates = dict(
        values=_scatter_dim(win_percepts.values, w_idx, w_valid, W_full, dim=2, fill_value=0.),
        events=_scatter_dim(win_percepts.events, o_idx, o_valid, O_full, dim=2, fill_value=0.),
        spans=bank.span,
        where=bank.where,
        when=bank.when,
        when_band=bank.when_band,
        reading=bank.token,
        index=torch.where(bank.token >= 0, torch.arange(O_full, device=bank.token.device), -1),
    )
    if win_percepts.boundaries is not None:
        # boundaries shape: [2, R, B, W_win, 2] -> batch is dim 2, reading is dim 3
        b_shape = [1, 1, w_idx.shape[0], w_idx.shape[1], 1]
        out_shape = list(win_percepts.boundaries.shape)
        out_shape[3] = W_full + 1
        out = win_percepts.boundaries.new_zeros(out_shape)
        dst = torch.where(w_valid, w_idx, W_full).reshape(b_shape).expand_as(win_percepts.boundaries)
        v_exp = w_valid.reshape(b_shape).expand_as(win_percepts.boundaries)
        vals = torch.where(v_exp, win_percepts.boundaries, 0.)
        updates['boundaries'] = out.scatter(3, dst, vals).narrow(3, 0, W_full)
    return replace(win_percepts, **updates)


def unpad_stream_narrow(window: StreamBankWindow, bank, owner,
                        w_idx: torch.Tensor, w_valid: torch.Tensor,
                        o_idx: torch.Tensor, o_valid: torch.Tensor,
                        look_field, extent: torch.Tensor, words: torch.Tensor,
                        looked: torch.Tensor, perceived, look_state, focus):
    """Restore full-brick tensor shapes from a windowed ``narrow_field`` call."""
    if bank.native_width is not None:
        def scatter(x, dim):
            return _scatter_dim(x, o_idx, o_valid, window.O_full, dim=dim)
        full_field = replace(look_field, evidence=scatter(look_field.evidence, 2),
                             where=bank.span, when=scatter(look_field.when, 1),
                             wires=scatter(look_field.wires, 1))
        full_perceived = replace(perceived, values=scatter(perceived.values, 2),
                                 events=scatter(perceived.events, 2), reading=bank.token,
                                 spans=bank.span, where=bank.span, when=full_field.when,
                                 when_band=scatter(perceived.when_band, 1),
                                 index=torch.arange(window.O_full, device=o_idx.device)[None].expand_as(bank.token))
    else:
        full_field = unpad_conceptual_field(look_field, bank, owner, w_idx, w_valid, window.W_full)
        full_perceived = unpad_percept_field(
            perceived, bank, w_idx, w_valid, o_idx, o_valid, window.W_full, window.O_full)
    full_extent = _scatter_dim(extent, w_idx, w_valid, window.W_full, dim=1, fill_value=False)
    full_words = _scatter_dim(words, w_idx, w_valid, window.W_full, dim=1, fill_value=-torch.inf)
    full_looked = _scatter_dim(looked, o_idx, o_valid, window.O_full, dim=1, fill_value=0.)
    full_look_state = look_state
    if focus is not None and isinstance(look_state, tuple) and len(look_state) == 2:
        stamps, expected_rows = look_state
        full_stamps = _scatter_dim(stamps, o_idx, o_valid, window.O_full, dim=1, fill_value=0.)
        full_look_state = (full_stamps, expected_rows)
    return full_field, full_extent, full_words, full_looked, full_perceived, full_look_state
