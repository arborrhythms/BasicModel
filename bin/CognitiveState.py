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
    trace: Optional[torch.Tensor] = None
    focus: Optional[torch.Tensor] = None

    def temporal(self, dim, heads=1):
        """Allocate once, after the opening has attached its occurrence rows."""
        field = self.stored().symbols
        trace = field.new_zeros(len(field), TEMPORAL_DEPTH, *field.shape[1:])
        focus = field.new_zeros(len(field), TEMPORAL_DEPTH, heads, dim + 1, dtype=torch.float32)
        return self._replace(trace=trace, focus=focus)

    @staticmethod
    def point(idea, order):
        return torch.cat((idea, order.to(idea).unsqueeze(-1)), -1)

    @staticmethod
    def unpack_point(point):
        idea, order = point.split((point.size(-1) - 1, 1), -1)
        return idea, order.squeeze(-1)

    def at_delay(self, tau):
        """Gather a complete cached pair, with one address per stream."""
        if isinstance(tau, int):
            return self.trace[:, tau], self.focus[:, tau]
        lanes = torch.arange(len(tau), device=tau.device)
        return self.trace[lanes, tau], self.focus[lanes, tau]

    def recency(self):
        return 1. - torch.arange(TEMPORAL_DEPTH, device=self.trace.device,
                                 dtype=self.trace.dtype) / TEMPORAL_DEPTH

    def attention_features(self):
        """Four signals per delay for the 32 existing Summit inputs."""
        ideas, orders = self.unpack_point(self.focus)
        strength = ideas.abs().amax(-1)
        level = torch.where(strength > 0, orders, 0.).amax(-1)
        signals = torch.cat((self.trace.amax(2).float(), strength.amax(-1, keepdim=True),
                             level.unsqueeze(-1)), -1)
        return (signals * self.recency()[None, :, None]).flatten(1)

    def storable(self, native):
        """A signed outward request cannot serve as a native identity role."""
        idea, _ = self.unpack_point(self.focus[:, 0, 0])
        live = idea.ne(0).any(-1)
        if native:
            return live & (idea.amin(-1) >= 0) & (idea.amax(-1) <= 1)
        return live

    def nearest(self, cue):
        ideas, _ = self.unpack_point(self.focus.select(2, 0))
        live = ideas.ne(0).any(-1)
        score = (ideas * (2 * cue[:, None] - ideas)).sum(-1)
        return score.masked_fill(~live, -torch.inf).argmax(1), live.any(1)

    def advance(self, extension, points, active):
        """One functional shift. No computation on descending history."""
        def shift(old, entry):
            moved = torch.cat((entry.to(old).unsqueeze(1), old[:, :-1]), 1)
            return torch.where(active[:, None, None, None], moved, old)
        return self._replace(trace=shift(self.trace, extension), focus=shift(self.focus, points))

    def activate(self, tau, active):
        extension, points = self.at_delay(tau)
        return self.advance(extension, points, active)._replace(
            symbols=torch.where(active[:, None, None], extension, self.symbols))

    def recall(self, bank, memory, selected):
        """Query one whole focus against nonresident LTM. Return a fresh point."""
        from Memory import prime_memory, infer_order
        cue, _ = self.unpack_point(self.focus[:, 0, 0])
        off = torch.zeros_like(selected)
        memory, row, hit = prime_memory(cue.detach(), bank, memory, off, off, recall=selected)
        value = bank[1][row]
        return self.point(value, infer_order(value, bank[5])), hit, memory

    def contract(self, operator, pair, negate, weight=None):
        """Use the shared ordered WFF contraction with the newest argument on the right."""
        from WffFrontier import compose
        right, ro = self.unpack_point(self.focus[:, 0, 0])
        left, lo = self.unpack_point(self.focus[:, 1, 0])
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
            trace=None if self.trace is None else self.trace.detach(),
            focus=None if self.focus is None else self.focus.detach(),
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
