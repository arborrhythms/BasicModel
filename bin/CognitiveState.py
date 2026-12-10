"""Unified symbolic cognitive state carried across sentence looks and operations.

In BasicModel (``bin/Symbols.py``), every concept row ``0 <= r < V`` has a
pass-through principal symbol at row ``r`` that preserves the activation of its
concept (``pi.add(symbol, symbol, 1.)``). Multi-member symbols also live in the
same ``V``-row symbol basis. Representing the model's active semantic state as
one ``CognitiveState`` over the symbol rows therefore captures concepts and
symbols identically without maintaining duplicate concept/symbol maps.

When temporary ``Sigma`` (``bind()``) or ``Pi`` (``dequeue()``) pool seats are
reserved, they occupy a contiguous tail slice directly inside
``CognitiveState`` (``[V_base, V_base + bind_slots + compile_slots)``), so
``AttentionNetwork``, ``apply``, and ``enqueue`` read base and temporary symbols
uniformly.
"""

from __future__ import annotations

from typing import NamedTuple, Optional

import torch
from torch.nn import functional as F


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
        compile_slots: Number of reserved per-stream ``Pi`` compilation seats
            after ``base_symbols + bind_slots``.
    """

    symbols: torch.Tensor
    primed: torch.Tensor
    observed: Optional[torch.Tensor]
    previous: Optional[torch.Tensor]
    opened: torch.Tensor
    base_symbols: int = 0
    bind_slots: int = 0
    compile_slots: int = 0

    @classmethod
    def from_open(
        cls,
        opened: torch.Tensor,
        *,
        primed: Optional[torch.Tensor] = None,
        observed: Optional[torch.Tensor] = None,
        previous: Optional[torch.Tensor] = None,
        bind_slots: int = 0,
        compile_slots: int = 0,
    ) -> "CognitiveState":
        """Build an initial ``CognitiveState``, optionally appending reserved tail seats."""
        v_base = int(opened.shape[1])
        b_slots = max(0, int(bind_slots))
        c_slots = max(0, int(compile_slots))
        tail = b_slots + c_slots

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
            compile_slots=c_slots,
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
    def compile_range(self) -> slice:
        start = self.effective_base + int(self.bind_slots)
        return slice(start, start + int(self.compile_slots))

    @property
    def bind_slice(self) -> torch.Tensor:
        return self.symbols[:, self.bind_range, :]

    @property
    def compile_slice(self) -> torch.Tensor:
        return self.symbols[:, self.compile_range, :]

    def with_symbols(self, symbols: torch.Tensor) -> "CognitiveState":
        """Return an updated ``CognitiveState`` carrying ``symbols``."""
        return self._replace(symbols=symbols)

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
        return self._replace(symbols=torch.cat((prefix, target, suffix), dim=1))

    def write_compile_seats(
        self,
        values: torch.Tensor,
        gate: Optional[torch.Tensor] = None,
    ) -> "CognitiveState":
        """Update the reserved temporary ``Pi`` compilation tail seats out-of-place."""
        c_slots = int(self.compile_slots)
        if c_slots <= 0:
            raise ValueError("CognitiveState has no reserved compile_slots")
        start = self.effective_base + int(self.bind_slots)
        target = values.to(device=self.symbols.device, dtype=self.symbols.dtype)
        if gate is not None:
            g = gate.reshape(-1, 1, 1).bool()
            target = torch.where(g, target, self.symbols[:, start:start + c_slots, :])
        prefix = self.symbols[:, :start, :]
        suffix = self.symbols[:, start + c_slots:, :]
        return self._replace(symbols=torch.cat((prefix, target, suffix), dim=1))

    def advance_look(
        self,
        symbols: torch.Tensor,
        primed: torch.Tensor,
        observed: Optional[torch.Tensor] = None,
        previous: Optional[torch.Tensor] = None,
    ) -> "CognitiveState":
        """Advance state after a sensory look while preserving ``opened``."""
        return self._replace(
            symbols=symbols,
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
            compile_slots=self.compile_slots,
        )

    def lit_symbols(self, owner) -> torch.Tensor:
        """Dense concept/symbol readout ``[B, D]`` from base ``symbols``."""
        from RequestRead import lit_symbols

        return lit_symbols(owner, self.symbols[:, :self.effective_base, :])


NON_MIGRATABLE_AUDIT: tuple[tuple[str, str], ...] = (
    (
        "PerceptBank & LookInputs.own ([B, O])",
        "Holds per-occurrence (what, where, when, [state]) bindings so repeated "
        "occurrences of the same symbol remain spatially distinct for salience, "
        "reconstruction credit, and lowering read words.",
    ),
    (
        "AttendBuffer.percepts / AttendBuffer.activity ([B, A])",
        "Holds pre-symbolic first-Pi sensory cortex activations before promotion; "
        "unpromoted percepts/delimiters have no row in [0, V). Bridged into "
        "CognitiveState.symbols via conceptualize / intuit_sensory.",
    ),
    (
        "STMChunks / DecayingSTM & LTM M0/M1 relational stores",
        "Temporary bind() Sigma symbols and dequeue() Pi symbols now occupy "
        "reserved tail seats in CognitiveState ([B, V_base + K_bind + K_comp, 2]); "
        "STM parse trees and durable M0/M1 relational edges remain explicit.",
    ),
    (
        "ConceptualField.evidence ([S, B, W, 2])",
        "Stores per-reading W-indexed evidence for SentenceField.charge and "
        "LookForecast.after_look rather than a field-pooled [B, V, 2] summary.",
    ),
)
