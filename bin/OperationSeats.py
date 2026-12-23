"""Primitive identities and execution interfaces, with learned concept content."""
from dataclasses import dataclass
from enum import Enum


class OperatorTier(Enum):
    """Execution tier for each declared operator (Alec, 2026-12-23).

    - ``WFF_DESCENT`` (Tier 1): extensional / WFF operators only; live inside
      the STM AST/WFF and execute in lock-step with Descent (``apply()`` /
      ``visualize()`` under the operator node; order-2 graph nodes above
      order-1 POS word classes).
    - ``THOUGHT_DESCENT`` (Tier 2): thinking operators (not interleaved in the
      WFF) that orchestrate traversal, order, or mode to produce the final
      ``CognitiveState``, which then undergoes Descent (and Ascent for model
      error).
    - ``SUMMIT_CONTROL`` (Tier 3): thinking/control operators performed at
      Summit (sensory cursor, STM vine, MTM/LTM memory, motor strokes,
      delimiters, halt), decoupled from order-2 POS verb seats.
    """

    WFF_DESCENT = 1
    THOUGHT_DESCENT = 2
    SUMMIT_CONTROL = 3


TIER1_WFF_DESCENT = frozenset((
    'intersection', 'union', 'conjunction', 'disjunction',
    'not', 'non',
    'overlap', 'underlap', 'complement', 'connected',
    'part', 'whole',
    'internalIdentity', 'externalIdentity', 'referentialIdentity',
    'implies', 'modifier', 'surface', 'project',
    'equal', 'generic', 'assertPart', 'boundary',
    'is-a', 'has-a', 'define',
    'nothing', 'everything',
    'add', 'subtract', 'multiply', 'divide',
))

TIER2_THOUGHT_DESCENT = frozenset((
    'symbolize', 'interpret', 'sign',
    'lift', 'lower',
    'conceptualize', 'visualize',
    'parts', 'wholes', 'cognize',
    'extend', 'intend', 'imagine',
    'measure', 'infer', 'inferBackward', 'intuit',
    'noun', 'verb',
))

TIER3_SUMMIT_CONTROL = frozenset((
    'look', 'enqueue', 'dequeue', 'apply', 'swap',
    'pending', 'marker',
    'remember', 'recall', 'bind',
    'act', 'done',
    *(f'Delimiter{i}' for i in range(1, 17)),
))

assert TIER1_WFF_DESCENT.isdisjoint(TIER2_THOUGHT_DESCENT), 'Tier 1 and Tier 2 overlap'
assert TIER1_WFF_DESCENT.isdisjoint(TIER3_SUMMIT_CONTROL), 'Tier 1 and Tier 3 overlap'
assert TIER2_THOUGHT_DESCENT.isdisjoint(TIER3_SUMMIT_CONTROL), 'Tier 2 and Tier 3 overlap'

OPERATOR_TIERS: dict[str, OperatorTier] = {
    **{name: OperatorTier.WFF_DESCENT for name in TIER1_WFF_DESCENT},
    **{name: OperatorTier.THOUGHT_DESCENT for name in TIER2_THOUGHT_DESCENT},
    **{name: OperatorTier.SUMMIT_CONTROL for name in TIER3_SUMMIT_CONTROL},
}


def operator_tier(name: str) -> OperatorTier | None:
    """Return the :class:`OperatorTier` for ``name``, or ``None`` if unclassified."""
    return OPERATOR_TIERS.get(name)


def is_wff_operator(name: str) -> bool:
    """True only for Tier 1 extensional/WFF operators executed in lock-step with Descent."""
    return operator_tier(name) is OperatorTier.WFF_DESCENT


def is_thinking_operator(name: str) -> bool:
    """True for Tier 2 (``THOUGHT_DESCENT``) and Tier 3 (``SUMMIT_CONTROL``) operators."""
    return operator_tier(name) in (OperatorTier.THOUGHT_DESCENT, OperatorTier.SUMMIT_CONTROL)


@dataclass(frozen=True)
class Seat:
    concept: int
    name: str
    fixed: bool
    native: object = None
    tier: OperatorTier | None = None


class OperationSeats:
    def __init__(self, owner, names):
        from PartsOfSpeech import FIXED_OPERATIONS
        concepts = owner.prebuild_operator_concepts(names)
        self.by_name = {name: Seat(concept, name, name in FIXED_OPERATIONS, tier=operator_tier(name))
                        for name, concept in concepts.items()}
        self.by_concept = {seat.concept: seat for seat in self.by_name.values()}

    def configure(self, rules, implementations):
        from PartsOfSpeech import operation_name
        from dataclasses import replace
        for rule, implementation in zip(rules, implementations, strict=True):
            name = operation_name(rule)
            if name is None:
                continue
            if name not in self.by_name:
                raise ValueError(f'primitive operation has no concept seat: {name}')
            seat = replace(self.by_name[name], native={**(self.by_name[name].native or {}), rule.canonical: implementation})
            self.by_name[name] = self.by_concept[seat.concept] = seat

    def __getitem__(self, name_or_concept):
        return self.by_name[name_or_concept] if isinstance(name_or_concept, str) else self.by_concept[name_or_concept]
