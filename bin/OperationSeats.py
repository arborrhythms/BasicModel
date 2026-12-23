"""Primitive identities and execution interfaces, with learned concept content."""
from dataclasses import dataclass
from enum import Enum


class OperatorTier(Enum):
    """Execution tier for each declared operator (Alec, 2026-12-23).

    - ``WFF``: extensional operators that live inside the STM AST/WFF and
      execute in lock-step with Descent (``apply()`` / ``visualize()`` under
      the operator node; order-2 graph nodes above order-1 POS word classes).
    - ``THINKING``: operators executed at Summit during thought to transform
      ``CognitiveState``, STM, MTM, LTM, or motor state before final Descent
      (and Ascent for model error), decoupled from order-2 POS verb seats.
    """

    WFF = 1
    THINKING = 2


WFF_OPERATORS = frozenset((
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

THINKING_OPERATORS = frozenset((
    'symbolize', 'interpret', 'sign',
    'lift', 'lower',
    'conceptualize', 'visualize',
    'parts', 'wholes', 'cognize',
    'extend', 'intend', 'imagine',
    'measure', 'infer', 'inferBackward', 'intuit',
    'noun', 'verb',
    'look', 'enqueue', 'dequeue', 'apply', 'swap',
    'pending', 'marker',
    'remember', 'recall', 'bind',
    'act', 'done',
))

assert WFF_OPERATORS.isdisjoint(THINKING_OPERATORS), 'WFF and THINKING operator sets overlap'

OPERATOR_TIERS: dict[str, OperatorTier] = {
    **{name: OperatorTier.WFF for name in WFF_OPERATORS},
    **{name: OperatorTier.THINKING for name in THINKING_OPERATORS},
}


def operator_tier(name: str) -> OperatorTier | None:
    """Return the :class:`OperatorTier` for ``name``, or ``None`` if unclassified."""
    return OPERATOR_TIERS.get(name)


def is_wff_operator(name: str) -> bool:
    """True only for ``WFF`` operators executed in lock-step with Descent."""
    return operator_tier(name) is OperatorTier.WFF


def is_thinking_operator(name: str) -> bool:
    """True only for ``THINKING`` operators executed at Summit before final Descent."""
    return operator_tier(name) is OperatorTier.THINKING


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
