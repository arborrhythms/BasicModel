"""Single source of truth for the converged architecture's fixed per-space_role
shape. .where/.when are no longer config options: every space's spatial/
temporal widths come from canonical_shape(section).

Per the 2026-06-06 dim-convention unification: the INTERIOR space_roles all carry
the SAME band so the dimensional formula is uniform:
``nDim = nWhat + nWhere + nWhen``. The only difference between interior space_roles
is whether the band slots are actively muxed (carry per-event where/when
values) or ride along as inert padding — the bookkeeping is identical. This
SUPERSEDES the earlier convention that gave WS/SymbolSpace ``(0, 0)`` and
demuxed at the CS->WS boundary (now a no-op identity reshape), which
simplifies the constructor chain and makes ``space[i].nOutputDim ==
space[i+1].nInputDim`` directly comparable for handoff validation.

2026-07-09 multi-rung pass: the band is (nWhere=4, nWhen=4) — `.when` is the
4-dim 2-rung start ladder (WhenStartDurationEncoding; slots [-4..-1]) and
`.where` uses the same 2-rung shape for registry addresses
(WhereEncoding; slots [-8..-5]). One model-level ladder covers input positions,
parts, wholes and symbol occurrences. Its periods derive from the total
registry capacity; the shared `.when` ladder derives from LTM capacity.
The endpoint-sum bracket is
retired from the muxed band; the standalone endpoint-sum analyzer is retired too.

The TWO principled exceptions stay ``(0, 0)``: there is no positional
encoding BEFORE the input or AFTER the output. OutputSpace (the terminal
prediction / answer) is one — a scalar/answer has no .where/.when to mux,
and the loss would otherwise slice empty where/when segments and NaN.

The `.where` is a 2-place ``[start, end]`` region in a space of three
dimensions (sigma-pi §19.132): each place is ``(x, y, z)``, each axis the four
wires of the ladder (``POINT_WIRES = AXIS_WIRES * WHERE_AXES``), so the band's
`.where` is ``WHERE_WIRES = 2 * POINT_WIRES`` wide. Those products are computed
here and nowhere else; ``architecture.whereAxes`` is read from ``data/model.xml``."""
from util import TheXMLConfig

#: The wires of one axis of a place: the two rungs of the ladder.
AXIS_WIRES = 4
#: The axes of the `.where` (``architecture.whereAxes``).
WHERE_AXES = int(TheXMLConfig.get('architecture.whereAxes'))
#: The width of one place corner ``(x, y, z)``: the wires of an axis on every axis.
POINT_WIRES = AXIS_WIRES * WHERE_AXES
#: The width of a 2-place ``[start, end]`` `.where` code.
WHERE_WIRES = 2 * POINT_WIRES
#: The width of the `.when` band.
WHEN_WIRES = 4
#: Node `.state`: perception (t,f), attention (t,f).
STATE_WIRES = NODE_STATE_WIRES = 4

_CANONICAL_SHAPE = {
    "InputSpace":      (WHERE_WIRES, WHEN_WIRES),
    "PartSpace": (WHERE_WIRES, WHEN_WIRES),
    # ModalSpace is the demuxed perceptual-space_role composite (Spaces.ModalSpace):
    # it routes what/where/when through sub-PartSpaces and shares the
    # perceptual shape. No live config currently enables demuxed mode.
    "ModalSpace":      (WHERE_WIRES, WHEN_WIRES),
    # Concepts are generally characterised: a concept is one opaque code
    # (a codebook lookup that has generalised over where and when as well),
    # with no separate localising dimensions.  Percepts, and symbols as a
    # kind of percept, are specifically characterised and keep .where and
    # .when as coordinates (Alec, 2026-09-14; doc/Architecture.md,
    # "Concepts are opaque; percepts and symbols are located").
    "ConceptualSpace": (0, 0),
    "PropertySpace":   (WHERE_WIRES, WHEN_WIRES),
    "WholeSpace":   (WHERE_WIRES, WHEN_WIRES),
    # Exception: the terminal output carries no positional encoding -- the
    # answer has no .where/.when (see module docstring).
    "OutputSpace":     (0, 0),
    "SymbolSpace":       (WHERE_WIRES, WHEN_WIRES),
}
# 2026-06-04: no space_role's codebook is mandatory. A config opts into a codebook
# explicitly via <codebook>quantize</codebook>; any space_role may resolve to
# <codebook>none</codebook>. This restores compatibility with the pre-modality
# exact-XOR reconstruction smoke test, where PartSpace / ConceptualSpace
# / WholeSpace are full-width INVERTIBLE PASSTHROUGHS (no VQ snap) so the
# forward<->reverse chain round-trips exactly and the butterfly pi computes
# XOR with cross-slot reach. Reverts the modality re-architecture's
# mandatory-PS/WS-codebook constraint.
MANDATORY_CODEBOOK_SPACE_ROLES = set()


def require_what_where():
    """Read per model, since a process can load several architecture XMLs."""
    return bool(TheXMLConfig.get('architecture.requireWhatWhere', default=False))


def canonical_shape(section):
    """(nWhere, nWhen) for a space section. Raises on an unknown section so a
    new space_role cannot silently default to a wrong shape."""
    try:
        return _CANONICAL_SHAPE[section]
    except KeyError:
        raise ValueError(f"canonical_shape: unknown section {section!r}")
