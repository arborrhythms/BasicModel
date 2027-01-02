"""Unified symbolic cognitive state carried across sentence looks and operations.

In BasicModel (``bin/Symbols.py``), every concept row ``0 <= r < V`` has a
pass-through principal symbol at row ``r`` that preserves the activation of its
concept (``pi.add(symbol, symbol, 1.)``). Multi-member symbols also live in the
same ``V``-row symbol basis. Representing the model's active semantic state as
one ``CognitiveState`` over the symbol rows therefore captures concepts and
symbols identically without maintaining duplicate concept/symbol maps.

When temporary ``Sigma`` (``bind()``) seats are reserved for bound identities
in the tree, they occupy a contiguous tail slice directly inside
``CognitiveState`` (``[V_base, V_base + bind_slots)``), so
``AttentionNetwork``, ``apply``, and ``enqueue`` read base and temporary symbols
uniformly.

The percepts of the sentence are rows of the same tensor, one for each
occurrence of the bank, after the binding seats (``percept_slots``).
``everything()`` and ``nothing()`` are attention fully open and closed over
them; the open look reads what ``everything()`` lit.
"""

from __future__ import annotations

from typing import NamedTuple, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from TemporaryPools import TreeSymbols

import torch
from torch.nn import functional as F


TEMPORAL_DEPTH = 8


class CognitiveState(NamedTuple):
    """Unified symbolic activation state over base and optional reserved-tail seats.

    Attributes:
        symbols: Current symbolic activation field ``[B, V_total, 2]``.
        primed: Unit-delay / spreading-activation priming trace ``[B, V_total, 2]``.
        observed: Latest look's observed symbolic activation ``[B, V_total, 2]``
            prior to spreading, or ``None``.
        previous: Prior look's observed symbolic activation ``[B, V_total, 2]`` for
            the temporal unit delay, or ``None``.
        opened: Wide-open opening symbolic field ``[B, V_total, 2]`` for the sentence.
        base_symbols: Count of base symbol rows before reserved tail seats
            (``0`` means the whole axis is treated as base rows).
        bind_slots: Number of reserved per-stream ``Sigma`` binding seats after
            ``base_symbols``.
        percept_slots: Number of rows after the binding seats that hold the
            percepts of the sentence, one row an occurrence of the bank
            (:meth:`with_percepts`). In ``opened`` a row holds the
            occurrence's own activity on both lanes; in ``symbols`` what
            attention has lit of it, sought and avoided.
        proprio_slots: Number of rows after the percepts that hold
            proprioception's record (:mod:`Proprioception`).
    """

    symbols: torch.Tensor
    primed: torch.Tensor
    observed: Optional[torch.Tensor]
    previous: Optional[torch.Tensor]
    opened: torch.Tensor
    base_symbols: int = 0
    bind_slots: int = 0
    proprio_slots: int = 0
    percept_slots: int = 0
    # Round-local graph view. The sentence owns its storage.
    tree: Optional[TreeSymbols] = None
    # B,T,V,2 and B,T,H,D+1. Binding and proprioception rows are transient.
    trace_bank: Optional[torch.Tensor] = None
    focus_bank: Optional[torch.Tensor] = None
    cursor: Optional[torch.Tensor] = None  # writes since reset; next slot modulo depth
    trace_summary: Optional[torch.Tensor] = None  # cached [B, T, 2] amax(2) per slice

    # Syntax addresses only. Each moves with its paired extension and point.
    syntax_bank: Optional[torch.Tensor] = None

    forest: Optional[tuple] = None
    pending_basic: Optional[torch.Tensor] = None

    @property
    def temporal_enabled(self):
        return self.forest is not None or self.focus_bank is not None

    def temporal(self, dim, heads=1, *, compact=False, prior=None):
        """Allocate once, after the opening has attached its occurrence rows."""
        field = self.stored().symbols
        if compact:
            from CompactSTM import Forest
            forest = Forest.empty(field, dim, heads) if prior is None else prior.resize(field)
            if forest.heads.shape[1:] != (heads, dim+1):
                raise ValueError('Incompatible STM head layout')
            return self._replace(forest=forest)
        trace = field.new_zeros(len(field), TEMPORAL_DEPTH, *field.shape[1:])
        focus = field.new_zeros(len(field), TEMPORAL_DEPTH, heads, dim + 1, dtype=torch.float32)
        summary = field.new_zeros(len(field), TEMPORAL_DEPTH, field.shape[-1], dtype=torch.float32)
        return self._replace(trace_bank=trace, focus_bank=focus,
                             cursor=torch.zeros(len(field), dtype=torch.long, device=field.device),
                             syntax_bank=torch.full(trace.shape[:2], -1, dtype=torch.long, device=field.device),
                             trace_summary=summary)

    @staticmethod
    def point(idea, order):
        return torch.cat((idea, order.to(idea).unsqueeze(-1)), -1)

    @staticmethod
    def unpack_point(point):
        idea, order = point.split((point.size(-1) - 1, 1), -1)
        return idea, order.squeeze(-1)

    def _index(self, tau):
        lanes = torch.arange(len(self.cursor), device=self.cursor.device)
        slot = (self.cursor + TEMPORAL_DEPTH - 1 - tau) % TEMPORAL_DEPTH
        return lanes * TEMPORAL_DEPTH + slot

    def _ordered(self, bank, fill=0.):
        """Gather in logical order only for exports and small summaries."""
        delays = torch.arange(TEMPORAL_DEPTH, device=self.cursor.device)
        slots = (self.cursor[:, None] + TEMPORAL_DEPTH - 1 - delays) % TEMPORAL_DEPTH
        lanes = torch.arange(len(self.cursor), device=self.cursor.device)
        live = (self.cursor[:, None] > delays).reshape(*bank.shape[:2], *([1] * (bank.ndim - 2)))
        return torch.where(live, bank[lanes[:, None], slots], fill)

    @property
    def trace(self):
        return None if self.trace_bank is None else self._ordered(self.trace_bank)

    @property
    def focus(self):
        return None if self.focus_bank is None else self._ordered(self.focus_bank)

    def _read(self, bank, tau):
        value = bank.flatten(0, 1).index_select(0, self._index(tau))
        return torch.where((self.cursor > tau)[:, None, None], value, 0.)

    def extension_at(self, tau=0):
        if self.forest is not None:
            if not isinstance(tau, int) or tau != 0:
                raise ValueError('Project compact history by content')
            return self.symbols
        return self._read(self.trace_bank, tau)

    def points_at(self, tau=None):
        if self.forest is not None:
            if tau is None:
                return self.forest.heads
            return self.forest.read(tau)[0][:, None]
        if tau is None:
            tau = 0
        return self._read(self.focus_bank, tau)

    def at_delay(self, tau):
        """Gather one complete pair per stream, even across wraparound."""
        return self.extension_at(tau), self.points_at(tau)

    def recency(self):
        return 1. - torch.arange(TEMPORAL_DEPTH, device=self.trace_bank.device,
                                 dtype=self.trace_bank.dtype) / TEMPORAL_DEPTH

    def attention_features(self):
        """Only structural occupancy crosses the fixed-width frontier port."""
        if self.forest is not None:
            # Content and slot metadata are private to the reader.
            return self.symbols.new_zeros(len(self.symbols), 32, dtype=torch.float32)
        live = self._ordered(self.syntax_bank, fill=-1) >= 0
        return torch.nn.functional.pad(live.float(), (0, 32 - self.syntax_bank.size(1)))

    def storable(self, native):
        """A signed outward request cannot serve as a native identity role."""
        idea, _ = self.unpack_point(self.points_at()[:, 0])
        live = idea.ne(0).any(-1)
        if native:
            return live & (idea.amin(-1) >= 0) & (idea.amax(-1) <= 1)
        return live

    def has_focus(self):
        if self.forest is not None:
            return (self.forest.slots[..., 0] > 0).any(1)
        ideas, _ = self.unpack_point(self.focus_bank.select(2, 0))
        slots = torch.arange(TEMPORAL_DEPTH, device=self.cursor.device)
        return (ideas.ne(0).any(-1) & (slots < self.cursor[:, None])).any(1)

    def nearest(self, cue, *, decay=True, blocked=False):
        if self.forest is not None:
            return self.forest.nearest(cue, decay, blocked)
        ideas, _ = self.unpack_point(self.focus_bank.select(2, 0))
        live = ideas.ne(0).any(-1)
        score = (ideas * (2 * cue[:, None] - ideas)).sum(-1)
        # Resolve equal matches newest first, regardless of physical position.
        ordered = self._ordered(score.masked_fill(~live, -torch.inf), -torch.inf)
        best, tau = ordered.max(1)
        return tau, best > -torch.inf

    def syntax_at(self, tau=None):
        if self.forest is not None:
            return self.forest.address-1 if tau is None else self.forest.read(tau)[2]
        if tau is None:
            tau = 0
        node = self.syntax_bank.flatten().index_select(0, self._index(tau))
        return torch.where(self.cursor > tau, node, -1)

    def linked(self, children):
        """Newest resident time of each operand. Never read its extension here."""
        if self.forest is not None:
            return self.forest.linked(children)
        addresses = self._ordered(self.syntax_bank, fill=-1)
        matches = (children[..., None] == addresses[:, None]) & (children >= 0)[..., None]
        return torch.where(matches.any(-1), matches.long().argmax(-1), -1)

    def advance(self, extension, points, active, *, syntax=None):
        """Write one paired slot per lane without shifting the other seven."""
        cursor = self.cursor + active.long()
        lanes = torch.arange(len(cursor), device=cursor.device)
        index = lanes * TEMPORAL_DEPTH + self.cursor % TEMPORAL_DEPTH

        def write(bank, entry):
            flat = bank.flatten(0, 1)
            mask = active.reshape(-1, *([1] * (entry.ndim - 1)))
            value = torch.where(mask, entry.to(bank), flat.index_select(0, index))
            return flat.index_copy(0, index, value).view_as(bank)

        summary = (None if self.trace_summary is None
                   else write(self.trace_summary, extension.amax(1).float()))
        if syntax is None:
            syntax = torch.full_like(cursor, -1)
        return self._replace(cursor=cursor, trace_bank=write(self.trace_bank, extension),
                             syntax_bank=write(self.syntax_bank, syntax),
                             focus_bank=write(self.focus_bank, points), trace_summary=summary)

    def activate(self, tau, active):
        extension, points = self.at_delay(tau)
        return self.advance(extension, points, active, syntax=self.syntax_at(tau))._replace(
            symbols=torch.where(active[:, None, None], extension, self.symbols))

    def prepare_recall(self, bank, memory, *, with_row=False):
        """Compute the nonresident candidate from the same state as the chooser."""
        from Memory import memory_candidates, infer_order
        cue, _ = self.unpack_point(self.points_at()[:, 0])
        _, _, _, weight, resident, proposed, row, available = memory_candidates(cue.detach(), bank, memory)
        value = bank[1][row]
        candidate = self.point(value, infer_order(value, bank[5])), weight, resident, proposed, available
        return (candidate, row) if with_row else candidate

    @staticmethod
    def commit_recall(candidate, selected):
        from Memory import commit_recall
        point, weight, resident, proposed, available = candidate
        following, hit = commit_recall(resident, proposed, available, selected)
        return point, hit, (weight, following)

    def recall(self, bank, memory, selected):
        return self.commit_recall(self.prepare_recall(bank, memory), selected)

    def contract(self, operator, pair, negate, weight=None, *, children=None, operands=None):
        """Use the shared ordered WFF contraction with the newest argument on the right."""
        from WffFrontier import compose
        # The left argument can predate an entire nested clause. Resolve
        # resident operands by provenance before falling back to recency.
        left_at, right_at = 1, 0
        if children is not None:
            first_at, second_at = self.linked(children).unbind(1)
            if self.forest is None:
                left_at = torch.where(first_at >= 0, first_at, 1)
                right_at = torch.where(pair, second_at, first_at).clamp_min(0)
            else:
                left_at, right_at = first_at, torch.where(pair, second_at, first_at)
        right_point = self.points_at(right_at)[:, 0]
        left_point = self.points_at(left_at)[:, 0]
        if self.forest is not None and operands is not None:
            # A parse operand may have outlived its independently resident
            # phrase. Use that exact witness, never a physical fallback slot.
            left_point = torch.where((left_at >= 0)[:, None], left_point, operands[:, 0])
            fallback = torch.where(pair[:, None], operands[:, 1], operands[:, 0])
            right_point = torch.where((right_at >= 0)[:, None], right_point, fallback)
        right, ro = self.unpack_point(right_point)
        left, lo = self.unpack_point(left_point)
        first = torch.where(pair[:, None], left, right)
        def rails(x):
            return torch.stack((x.relu(), (-x).relu()), -1)
        positive, negative = compose(rails(first), rails(right), operator, pair, negate, weight).unbind(-1)
        return self.point(positive - negative, torch.where(pair, torch.maximum(lo, ro), ro) + 1)


    @property
    def state(self):
        """Uncollapsed OA/FA for every concept, temporary node and percept seat."""
        from FieldLogic import node_state
        return node_state(self.opened, self.symbols)

    def alignment(self, speaker_attention=None):
        from FieldLogic import align, node_state
        state = self.state if speaker_attention is None else node_state(self.opened, speaker_attention)
        return align(state)

    def logic_lanes(self, *, mode='not-both', beta=1., negate=False):
        from FieldLogic import logic_lanes
        return logic_lanes(self.state, mode=mode, beta=beta, negate=negate)

    @classmethod
    def from_open(
        cls,
        opened: torch.Tensor,
        *,
        primed: Optional[torch.Tensor] = None,
        observed: Optional[torch.Tensor] = None,
        previous: Optional[torch.Tensor] = None,
        bind_slots: int = 0,
    ) -> "CognitiveState":
        """Build an initial ``CognitiveState``, optionally appending reserved tail seats."""
        v_base = int(opened.shape[1])
        b_slots = max(0, int(bind_slots))
        tail = b_slots

        def _pad_tail(t: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
            if t is None or tail == 0:
                return t
            return F.pad(t, (0, 0, 0, tail))

        opened_p = _pad_tail(opened)
        trace = torch.zeros_like(opened_p) if primed is None else _pad_tail(primed)
        return cls(
            symbols=opened_p,
            primed=trace,
            observed=_pad_tail(observed),
            previous=_pad_tail(previous),
            opened=opened_p,
            base_symbols=(v_base if tail > 0 else 0),
            bind_slots=b_slots,
        )

    @property
    def total_symbols(self) -> int:
        return int(self.symbols.shape[1])

    @property
    def effective_base(self) -> int:
        return int(self.base_symbols) if self.base_symbols > 0 else int(self.symbols.shape[1])

    @property
    def bind_range(self) -> slice:
        start = self.effective_base
        return slice(start, start + int(self.bind_slots))

    @property
    def bind_slice(self) -> torch.Tensor:
        return self.symbols[:, self.bind_range, :]

    @property
    def proprio_slice(self) -> torch.Tensor:
        start = self.effective_base + int(self.bind_slots) + int(self.percept_slots)
        return self.symbols[:, start:start + int(self.proprio_slots), :]

    @property
    def percept_range(self) -> slice:
        start = self.effective_base + int(self.bind_slots)
        return slice(start, start + int(self.percept_slots))

    @property
    def percept_own(self) -> torch.Tensor:
        """Each occurrence's own activity ``[B, O]``."""
        return self.opened[:, self.percept_range, 0]

    def with_percepts(self, own: torch.Tensor) -> "CognitiveState":
        """The state with the sentence's percepts on rows of their own
        after the binding seats: ``own`` ``[B, O]`` is each occurrence's own
        activity. Attention has lit none of them yet (:meth:`nothing`)."""
        if self.percept_slots or self.proprio_slots:
            raise ValueError('the percepts are seated once, before proprioception')
        rows = own.to(device=self.symbols.device, dtype=self.symbols.dtype)[..., None].expand(-1, -1, 2)
        silent = torch.zeros_like(rows)
        widen = lambda field, tail: None if field is None else torch.cat((field, tail.to(field)), dim=1)
        return self._replace(
            symbols=widen(self.symbols, silent), primed=widen(self.primed, silent),
            observed=widen(self.observed, silent), previous=widen(self.previous, silent),
            opened=widen(self.opened, rows), base_symbols=self.effective_base,
            percept_slots=int(own.shape[1]))

    def with_own(self, own: torch.Tensor) -> "CognitiveState":
        """The state with each occurrence's own activity ``[B, O]`` replaced."""
        span = self.percept_range
        rows = own.to(self.opened)[..., None].expand(-1, -1, 2)
        return self._replace(opened=torch.cat(
            (self.opened[:, :span.start], rows, self.opened[:, span.stop:]), dim=1))

    def light(self, activity: torch.Tensor, state: Optional[torch.Tensor] = None) -> "CognitiveState":
        """The state with the percepts lit as a look lit them: each
        occurrence's ``activity`` ``[B, O]`` on the lanes of ``state``
        (sought, avoided), ``[B, 2]`` for the look or ``[B, O, 2]`` for each
        occurrence; with no ``state``, sought alone."""
        activity = activity.detach().to(self.symbols)
        if state is None:
            rows = torch.stack((activity, torch.zeros_like(activity)), -1)
        else:
            state = state.detach().to(self.symbols)
            rows = activity[..., None] * (state[:, None] if state.ndim == 2 else state)
        return self._lit(rows)

    def conceptual_fields(self):
        """Committed concepts and their priming trace, in the same seat order.

        Both are views. Occurrences, temporary seats and the raw opening
        are outside the conceptual input to the menu.
        """
        base = self.effective_base
        return self.symbols[:, :base, :], self.primed[:, :base, :]

    def for_attention(self):
        """Hide the opening residual while retaining occurrence seats for Look."""
        return self.with_opened(torch.zeros_like(self.opened[:, :self.effective_base]))

    def with_opened(self, opened: torch.Tensor) -> "CognitiveState":
        """The state with the base rows of the opening replaced."""
        base = self.effective_base
        if self.total_symbols == base:
            return self._replace(opened=opened)
        return self._replace(opened=torch.cat((opened.to(self.opened), self.opened[:, base:]), dim=1))

    def execute_roots(self, stm, executor, selected=None, *, ticks=1,
                      concurrent=False, dependencies=None):
        """Advance selected entries in the current ordered STM root array.

        A selection is a boolean mask over root positions, not node numbers.
        Use the returned field and tree together at the next boundary.
        """
        return executor(self, stm, selected, ticks=ticks, concurrent=concurrent,
                        dependencies=dependencies)

    def with_tree(self, state, identities=None):
        """Seat the MTM-managed graph after explicit bindings for this round.

        The sentence owns the functional node bank. The two activation
        lanes enter the field. Root and operand symbols address the
        same differentiable values used by grammar and attention.
        """
        from TemporaryPools import BindSymbolLinks
        offset = 0 if identities is None else identities.shape[1]
        bank = BindSymbolLinks.tree_symbols(state, self.effective_base + offset)
        seats = bank.evidence if identities is None else torch.cat((identities, bank.evidence), 1)
        live = self.with_bind_seats(seats)
        bank = bank._replace(evidence=live.bind_slice[:, offset:])
        return live._replace(tree=bank), bank

    def with_bind_seats(self, seats: torch.Tensor) -> "CognitiveState":
        """The state with the temporary ``Sigma`` seats ``[B, K, 2]`` put
        after the base rows, before the percepts."""
        if self.bind_slots or self.proprio_slots:
            raise ValueError('the binding seats are put once, before proprioception')
        base = self.effective_base
        seats = seats.to(device=self.symbols.device, dtype=self.symbols.dtype)
        silent = torch.zeros_like(seats)
        put = lambda field, rows: None if field is None else torch.cat(
            (field[:, :base], rows.to(field), field[:, base:]), dim=1)
        return self._replace(
            symbols=put(self.symbols, seats), primed=put(self.primed, silent),
            observed=put(self.observed, silent), previous=put(self.previous, silent),
            opened=put(self.opened, silent), base_symbols=base, bind_slots=int(seats.shape[1]))

    def stored(self) -> "CognitiveState":
        """The state as a path carries it from round to round: the base
        rows and the percepts, without the binding seats (the pool's) and
        without proprioception's record (the round's)."""
        if not (self.bind_slots or self.proprio_slots):
            return self
        base, span = self.effective_base, self.percept_range
        keep = lambda field: None if field is None else torch.cat((field[:, :base], field[:, span]), dim=1)
        return self._replace(
            symbols=keep(self.symbols), primed=keep(self.primed), observed=keep(self.observed),
            previous=keep(self.previous), opened=keep(self.opened),
            base_symbols=base if self.percept_slots else 0, bind_slots=0, proprio_slots=0, tree=None)

    def base(self, field: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        """The base rows of one of the state's fields."""
        if field is None or int(field.shape[1]) == self.effective_base:
            return field
        return field[:, :self.effective_base]

    def _lit(self, rows: torch.Tensor) -> "CognitiveState":
        span = self.percept_range
        return self._replace(symbols=torch.cat(
            (self.symbols[:, :span.start], rows, self.symbols[:, span.stop:]), dim=1))

    def everything(self) -> "CognitiveState":
        """Attention fully open: every percept lit at its own activity,
        sought and avoided alike. The concepts are what a reading of the
        percepts so lit returns."""
        return self._lit(self.opened[:, self.percept_range])

    def nothing(self) -> "CognitiveState":
        """Attention closed: no percept lit, and no concept."""
        span = self.percept_range
        dark = torch.zeros_like(self.symbols[:, :span.stop])
        keep = torch.arange(span.stop, device=dark.device)[None, :, None]
        seats = (keep >= self.effective_base) & (keep < span.start)
        return self._replace(symbols=torch.cat(
            (torch.where(seats, self.symbols[:, :span.stop], dark), self.symbols[:, span.stop:]), dim=1))

    def lit_percepts(self):
        """What attention has lit of the percepts: each occurrence's
        activity ``[B, O]`` and its ``.state`` ``[B, O, 2]`` (sought,
        avoided), the lanes of its row over that activity."""
        rows = self.symbols[:, self.percept_range]
        activity = rows.amax(-1)
        state = torch.where(activity[..., None] > 0, rows / activity[..., None].clamp_min(1e-30), 0.)
        return activity, state

    def with_proprioception(self, seats: torch.Tensor) -> "CognitiveState":
        """The state with proprioception's record ``[B, R, 2]`` on rows of
        its own after every other. The record is of the present round only:
        the trace, the opening and the observed fields hold nothing there.
        The rows are taken as given."""
        if self.proprio_slots:
            raise ValueError('the cognitive state already holds a proprioceptive record')
        seats = seats.to(device=self.symbols.device, dtype=self.symbols.dtype)
        silent = torch.zeros_like(seats)
        widen = lambda field, rows: None if field is None else torch.cat((field, rows.to(field)), dim=1)
        return self._replace(
            symbols=widen(self.symbols, seats), primed=widen(self.primed, silent),
            observed=widen(self.observed, silent), previous=widen(self.previous, silent),
            opened=widen(self.opened, silent), base_symbols=self.effective_base,
            proprio_slots=int(seats.shape[1]))

    def with_symbols(self, symbols: torch.Tensor) -> "CognitiveState":
        """Return an updated ``CognitiveState`` carrying ``symbols``: the
        whole axis, or the base rows alone (the rows after them stand)."""
        base = self.effective_base
        if int(symbols.shape[1]) == base and self.total_symbols > base:
            symbols = torch.cat((symbols, self.symbols[:, base:].to(symbols)), dim=1)
        tree = self.tree
        if tree is not None:
            tree = tree._replace(evidence=symbols[:, tree.base:self.bind_range.stop])
        return self._replace(symbols=symbols, tree=tree)

    def write_bind_seats(
        self,
        values: torch.Tensor,
        gate: Optional[torch.Tensor] = None,
    ) -> "CognitiveState":
        """Update the reserved temporary ``Sigma`` binding tail seats out-of-place."""
        b_slots = int(self.bind_slots)
        if b_slots <= 0:
            raise ValueError("CognitiveState has no reserved bind_slots")
        base = self.effective_base
        target = values.to(device=self.symbols.device, dtype=self.symbols.dtype)
        if gate is not None:
            g = gate.reshape(-1, 1, 1).bool()
            target = torch.where(g, target, self.symbols[:, base:base + b_slots, :])
        prefix = self.symbols[:, :base, :]
        suffix = self.symbols[:, base + b_slots:, :]
        return self.with_symbols(torch.cat((prefix, target, suffix), dim=1))

    def advance_look(
        self,
        symbols: torch.Tensor,
        primed: torch.Tensor,
        observed: Optional[torch.Tensor] = None,
        previous: Optional[torch.Tensor] = None,
    ) -> "CognitiveState":
        """Advance state after a sensory look while preserving ``opened``."""
        return self.with_symbols(symbols)._replace(
            primed=primed,
            observed=observed,
            previous=previous,
        )

    def detached(self) -> "CognitiveState":
        """Return a copy with every tensor detached from autograd."""
        return CognitiveState(
            symbols=self.symbols.detach(),
            primed=self.primed.detach(),
            observed=None if self.observed is None else self.observed.detach(),
            previous=None if self.previous is None else self.previous.detach(),
            opened=self.opened.detach(),
            base_symbols=self.base_symbols,
            bind_slots=self.bind_slots,
            proprio_slots=self.proprio_slots,
            percept_slots=self.percept_slots,
            tree=None if self.tree is None else self.tree.detached(),
            pending_basic=None if self.pending_basic is None else self.pending_basic.detach(),
            forest=None if self.forest is None else self.forest.detached(),
            trace_bank=None if self.trace_bank is None else self.trace_bank.detach(),
            focus_bank=None if self.focus_bank is None else self.focus_bank.detach(),
            cursor=None if self.cursor is None else self.cursor.detach(),
            syntax_bank=self.syntax_bank,
            trace_summary=None if self.trace_summary is None else self.trace_summary.detach(),
        )

    def lit_symbols(self, owner) -> torch.Tensor:
        """Dense concept/symbol readout ``[B, D]`` from base ``symbols``."""
        from LookNetwork import lit_symbols

        return lit_symbols(owner, self.symbols[:, :self.effective_base, :])


NON_MIGRATABLE_AUDIT: tuple[tuple[str, str], ...] = (
    (
        "PerceptBank ([B, O] rows of what, where, when, [state])",
        "Holds each occurrence's binding so repeated occurrences of one symbol "
        "stay distinct. Its activity is not held apart: each occurrence has a "
        "row of CognitiveState (percept_slots), which a path carries.",
    ),
    (
        "AttendBuffer.percepts / AttendBuffer.activity ([B, A])",
        "Holds pre-symbolic first-Pi sensory cortex activations before promotion; "
        "unpromoted percepts/delimiters have no row in [0, V). Bridged into "
        "CognitiveState.symbols via conceptualize / intuit_sensory.",
    ),
    (
        "ParseFrontier / DecayingSTM & LTM Ideas/Relations stores",
        "Temporary bind() Sigma concepts occupy reserved tail seats in CognitiveState "
        "([B, V_base + K_bind, 2]) with refcount tracking in MTM BindSymbolLinks; "
        "STM parse trees and durable Ideas/Relations remain explicit.",
    ),
    (
        "ConceptualField.evidence ([S, B, W, 2])",
        "Stores per-reading W-indexed evidence for SentenceField.charge and "
        "LookForecast.after_look rather than a field-pooled [B, V, 2] summary.",
    ),
)
