"""Unified symbolic cognitive state carried across sentence looks and operations.

In BasicModel (``bin/Symbols.py``), every concept row ``0 <= r < V`` has a
pass-through principal symbol at row ``r`` that preserves the activation of its
concept (`pi.add(symbol, symbol, 1.)`). Multi-member symbols also live in the
same ``V``-row symbol basis. Representing the model's active semantic state as
one ``CognitiveState`` over the ``V`` symbol rows therefore captures concepts and
symbols identically without maintaining duplicate concept/symbol maps.

Buffers that structurally cannot collapse into a flat ``[B, V, 2]`` tensor
(per-occurrence coordinates, pre-symbolic sensory cortex percepts, ordered
tree/relational working memory, per-reading evidence, and transient unpromoted
pair nodes) are documented in :data:`NON_MIGRATABLE_AUDIT`.
"""

from __future__ import annotations

from typing import NamedTuple, Optional

import torch


class CognitiveState(NamedTuple):
    """Unified symbolic activation state over the ``V`` symbol rows.

    Attributes:
        symbols: Current symbolic activation field ``[B, V, 2]`` over the ``V``
            symbols (plus/minus truth channels).
        primed: Unit-delay / spreading-activation priming trace ``[B, V, 2]``.
        observed: Latest look's observed symbolic activation ``[B, V, 2]``
            prior to spreading, or ``None``.
        previous: Prior look's observed symbolic activation ``[B, V, 2]`` for
            the temporal unit delay, or ``None``.
        opened: Wide-open opening symbolic field ``[B, V, 2]`` for the sentence.
    """

    symbols: torch.Tensor
    primed: torch.Tensor
    observed: Optional[torch.Tensor]
    previous: Optional[torch.Tensor]
    opened: torch.Tensor

    @classmethod
    def from_open(
        cls,
        opened: torch.Tensor,
        *,
        primed: Optional[torch.Tensor] = None,
        observed: Optional[torch.Tensor] = None,
        previous: Optional[torch.Tensor] = None,
    ) -> "CognitiveState":
        """Build an initial sentence ``CognitiveState`` from the open look's field."""
        trace = torch.zeros_like(opened) if primed is None else primed
        return cls(
            symbols=opened,
            primed=trace,
            observed=observed,
            previous=previous,
            opened=opened,
        )

    def with_symbols(self, symbols: torch.Tensor) -> "CognitiveState":
        """Return an updated ``CognitiveState`` carrying ``symbols``."""
        return self._replace(symbols=symbols)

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
        )

    def lit_symbols(self, owner) -> torch.Tensor:
        """Dense concept/symbol readout ``[B, D]`` from ``symbols``."""
        from RequestRead import lit_symbols

        return lit_symbols(owner, self.symbols)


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
        "STMChunks trees & MTM/LTM M0/M1 relational stores",
        "Ordered M1 relations over M0 ideas do carry explicit structure and "
        "temporal/causal order. CognitiveState ([B, V, 2]) holds the transient "
        "activations of promoted symbols, whereas unpromoted in-flight parse "
        "trees (STMChunks) and durable M0/M1 relational edges (MTM/LTM) store "
        "that ordered structure itself.",
    ),
    (
        "ConceptualField.evidence ([S, B, W, 2])",
        "Stores per-reading W-indexed evidence for SentenceField.charge and "
        "LookForecast.after_look rather than a field-pooled [B, V, 2] summary.",
    ),
)
