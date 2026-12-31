"""The per-call ``Understanding`` produced by one bottom-up ``forward()``.

What spec Step 1 (doc/specs/2026-07-27-teaching-modes-and-next-iteration.md
section 5.1): one analysis pass yields one immutable value holding the live
perceptual context, the terminal conceptual state, the symbolic state, and
the routing/binding handles reconstruction needs to invert the analysis.
Both downward paths consume it -- ``Model.reverseReconstruct()`` (input-associated
inverse) and ``Model.reverseOutput()`` (answer synthesis) -- without either path
overwriting the other's carriers.

It contains no desired answer and no pre-analysis surface payload: the
forward input is a scoring target held by the caller, never a carrier.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Any, Mapping

import torch
from architecture import WHERE_WIRES


@dataclass(frozen=True)
class Reading:
    """Temporary operations and values of one open sentence reading.

    Tensor copies retain the current forward's gradients while insulating
    the reading from subsequent staging. ``targets`` describe reconstruction
    only; output generation never follows them. ``word_rows`` identify the
    presented WORDs separately from ``rows``, which identify their interpreted
    concepts (OBJECTs when associated).
    """

    rows: Any
    word_rows: Any
    activations: Any
    leaves: Any
    actions: Any
    targets: Any
    end_state: Any
    # Native allocator identities are addresses, never dictionary rows or
    # numerical semantic features. Older programs have unknown identities.
    concept_ids: Any = None
    # Word identity survives unary row replacement and synonymy during reading.
    word_ids: Any = None
    # A lexical infix may name one grammar-spelled structural form even when
    # that form shares a canonical native VP with a converse.  This is frozen
    # grammar provenance (for example ``whole``), never a raw surface, row,
    # address, or numerical feature.  Older programs remain explicitly
    # unprovenanced rather than guessing a first form.
    lexical_forms: Any = None
    # Grammar-selected identities are semantic addresses. Original ids and
    # leaves retain the tied reconstruction's presented-word provenance.
    reference_ids: Any = None
    reference_orders: Any = None
    symbol_where: Any = None
    symbol_when: Any = None
    # Native input extents beside the encoded address of each word's start.
    word_extents: Any = None
    reference_values: Any = None
    reference_relations: Any = None
    # Actual left/right operands and result, only while this reading is open.
    operation_values: Any = None
    action_records: Any = None
    operation_refs: Any = None
    operation_relations: Any = None
    binding_choices: bool = False
    close_references: bool = False
    interpret_forced: bool = True
    operation_probabilities: Any = None
    leaf_orders: Any = None
    leaf_evidence: Any = None
    # Trial identity locations and recorded operations; never stored in LTM.
    identity_origins: Any = None
    identity_ids: Any = None
    identity_actions: Any = None
    identity_values: Any = None
    identity_leaves: Any = None
    timeline_actions: Any = None
    timeline_values: Any = None
    # Occurrence-local inverse witnesses; never written into LTM.
    operand_counts: Any = None
    form_wholes: Any = None
    form_whole_counts: Any = None
    form_whole_presence: Any = None
    # One bounded compose bank per path; comprehension rebuilds each case view.
    # Unmasked span witness: the comprehended object can have a different order.
    form_whole_counts_raw: Any = None
    # Requested orders beside the recorded operand references (-1: none).
    operation_orders: Any = None
    operation_resolved: Any = None
    # The read's pending name is the fallback when referent still returns
    # the word at comprehension. These are identities/rows, not cached meanings.
    staged_object_ids: Any = None
    staged_object_rows: Any = None
    held_initial: Any = None
    held_refresh: Any = None
    held_bind: Any = None
    held_writes: Any = None
    held_round_reads: Any = None
    held_final: Any = None
    # Chooser-written parse: static pair rows and native typed stack heads.
    parse_pairs: Any = None
    parse_roots: Any = None
    parse_words: Any = None
    parse_order: Any = None
    tree: Any = field(default=None, repr=False)
    action_index: Any = field(default=None, repr=False)
    # Structural fact from this reading's input inventory. Later admission
    # can add words to the model but cannot change the source inventory.
    empty_lexicon: bool = False
    # Physical input positions survive even before a word has a durable ID.
    source_positions: Any = None

    @property
    def _tensor_fields(self):
        core = ("rows", "word_rows", "activations", "leaves", "actions",
                "targets", "end_state", "concept_ids")
        return core + tuple(name for name in ("word_ids", "reference_ids", "reference_orders", "symbol_where", "symbol_when", "word_extents",
                                             "reference_values", "reference_relations", "operation_values", "action_records", "operation_refs", "operation_relations", "operation_probabilities", "leaf_orders", "leaf_evidence",
                                             "identity_origins", "identity_ids", "identity_actions", "identity_values", "identity_leaves",
                                             "timeline_actions", "timeline_values", "operand_counts",
                                             "form_wholes", "form_whole_counts", "form_whole_presence",
                                             "form_whole_counts_raw", "operation_orders", "operation_resolved",
                                             "staged_object_ids", "staged_object_rows", "held_refresh", "held_bind",
                                             "held_writes", "held_round_reads", "parse_pairs", "parse_roots", "parse_words", "parse_order", "source_positions")
                            if getattr(self, name) is not None)

    def __post_init__(self) -> None:
        # Validate shapes before indexing, then submit one device assertion
        # per input device. Read individual diagnostics only for a bad input.
        checks = {}

        def require(valid, message):
            checks.setdefault(valid.device, []).append((valid, message))

        def in_range(values, low, high):
            return ((values >= low) & (values <= high)).all()

        ids = self.concept_ids
        if ids is None:
            ids = self.rows.new_full(self.rows.shape, -1)
        def check_indices(value, valid, message):
            if value is None:
                return
            if not torch.is_tensor(value) or value.dtype != torch.long or value.shape != self.rows.shape:
                raise ValueError(message)
            require(valid(value).all(), message)

        check_indices(ids, lambda value: value != 0,
                      'program concept IDs must be native addresses or -1, aligned to leaves')
        object.__setattr__(self, 'concept_ids', ids)
        check_indices(self.source_positions, lambda value: value >= 0,
                      'source positions must be nonnegative and aligned to leaves')
        check_indices(self.word_ids, lambda value: (value > 0) | (value == -1),
                      'program word IDs must be positive identities or -1, aligned to leaves')
        if self.empty_lexicon and self.word_ids is not None:
            require((self.word_ids == -1).all(), 'empty lexicon supplied a word identity')
        check_indices(self.reference_ids, lambda value: value != 0,
                      'program reference IDs must be native addresses or -1, aligned to leaves')
        check_indices(self.reference_orders, lambda value: value >= -1,
                      'program reference orders must be nonnegative or -1, aligned to leaves')
        for name, wires in (('symbol_where', WHERE_WIRES), ('symbol_when', 4)):
            value = getattr(self, name)
            if value is not None and (not torch.is_tensor(value) or value.shape != (*ids.shape, wires)
                                      or not value.is_floating_point()):
                raise ValueError('symbol occurrence bands must align to program leaves')
        if self.reference_values is not None and self.reference_values.shape != self.leaves.shape:
            raise ValueError('semantic reference values must align with word leaves')
        if self.reference_relations is not None and (self.reference_relations.shape != ids.shape
                or self.reference_relations.dtype != torch.bool):
            raise ValueError('relation reference flags must align with native identities')
        if self.operation_values is not None and self.operation_values.shape != (
                self.actions.shape[0], 3, self.leaves.shape[-1]):
            raise ValueError('operation values must hold two operands and a result per action')
        if self.action_records is not None and self.action_records.shape != (
                self.actions.shape[0], self.leaves.shape[-1] + 3):
            raise ValueError('action records must hold the forward object, presence, group and validity per action')
        if self.operation_refs is not None and (self.operation_refs.shape != (self.actions.shape[0], 2)
                or self.operation_refs.dtype != torch.long):
            raise ValueError('operation references must hold two operand addresses per action')
        def check_probability(value, shape, message):
            if value is None:
                return
            if value.shape != shape:
                raise ValueError(message)
            require(in_range(value, 0, 1), message)

        check_probability(self.operation_probabilities, (self.actions.shape[0],),
                          'formation probabilities must align to the selected actions')
        if self.operation_relations is not None and (self.operation_relations.shape != (self.actions.shape[0],2)
                or self.operation_relations.dtype != torch.bool):
            raise ValueError('operation reference kinds must align to operand addresses')
        check_indices(self.leaf_orders, lambda value: value >= -1,
                      'leaf orders must align with the open reading')
        check_probability(self.leaf_evidence, (*ids.shape, 2), 'leaf evidence requires two finite poles in [0, 1]')
        identity = (self.identity_origins, self.identity_actions,
                    self.identity_values, self.identity_leaves)
        if any(value is not None for value in identity):
            if not all(torch.is_tensor(value) for value in identity):
                raise ValueError('identity correspondence requires all four tensor fields')
            origins, events, values, handles = identity
            count = values.shape[0] if values.ndim == 2 else 0
            if (values.shape != (count, self.leaves.shape[-1]) or
                    not values.is_floating_point() or
                    origins.shape != (count, 3) or origins.dtype != torch.long or
                    events.shape != (self.actions.shape[0], 6) or events.dtype != torch.long or
                    handles.shape != ids.shape or handles.dtype != torch.long):
                raise ValueError('identity correspondence must align with values, actions and leaves')
            require(torch.isfinite(values).all(), 'identity correspondence must align with values, actions and leaves')
            message = 'identity correspondence contains an invalid location or event'
            require(in_range(origins[:, 0], 0, 6) & in_range(origins[:, 2], 0, 1), message)
            require(in_range(handles, 0, count), message)
            require(in_range(events[:, :3], 0, count) & in_range(events[:, 4], -1, count)
                    & in_range(events[:, 5], 0, 1), message)
        if self.timeline_actions is not None or self.timeline_values is not None:
            actions, values = self.timeline_actions, self.timeline_values
            if (self.identity_actions is None or not torch.is_tensor(actions) or
                    actions.shape != (self.actions.shape[0],4) or actions.dtype != torch.long or
                    not torch.is_tensor(values) or values.shape != self.identity_values.shape or
                    not values.is_floating_point()):
                raise ValueError('timeline correspondence must align with identities and selected actions')
            message = 'timeline correspondence must align with identities and selected actions'
            limit = torch.arange(1, len(self.actions) + 1, device=actions.device)
            require(torch.isfinite(values).all(), message)
            require((actions[:, 0] >= -1).all() & in_range(actions[:, 1], 0, 1)
                    & in_range(actions[:, 2], 0, limit) & in_range(actions[:, 3], 0, 1), message)
        from Meaning import require_sentence_tensor
        for group in checks.values():
            verdicts = torch.stack([valid for valid, _ in group])
            try:
                require_sentence_tensor(verdicts.all(), 'invalid reading tensor values')
            except ValueError:
                for ok, (_, message) in zip(verdicts.tolist(), group, strict=True):
                    if not ok:
                        raise ValueError(message) from None
                raise
        forms = self.lexical_forms
        if forms is None:
            forms = (None,) * int(self.rows.numel())
        else:
            try:
                forms = tuple(forms)
            except TypeError as error:
                raise TypeError(
                    "program lexical forms must be an aligned iterable") from error
            if len(forms) != int(self.rows.numel()):
                raise ValueError(
                    "program lexical forms must align to its retained leaves")
            if any(value is not None and not isinstance(value, str)
                   for value in forms):
                raise TypeError(
                    "program lexical forms must be grammar-form strings or None")
        object.__setattr__(self, "lexical_forms", forms)
        for name in self._tensor_fields:
            value = getattr(self, name)
            object.__setattr__(self, name, None if value is None else value.clone())

    def detached(self, **admissions):
        """Own the admitted values on their device after the selected backward."""
        values = {name: getattr(self, name) for name in self._tensor_fields}
        values.update(admissions)
        values = {name: value.detach() if torch.is_tensor(value) else value
                  for name, value in values.items()}
        for name in ('held_initial','held_final'):
            value = getattr(self,name)
            values[name] = None if value is None else value.detached()
        return replace(self, **values)


@dataclass(frozen=True)
class InputReconstruction:
    """Owned products of the completed input's single tied traversal.

    These are reconstructed values and scores, never input/answer targets.
    Clones preserve the current step's gradients and survive later staging.
    """

    ideas: Any
    event: Any
    idea_cost: Any
    byte_cost: Any
    truncated: Any
    sentence_costs: Any
    percepts: Any = None

    def __post_init__(self) -> None:
        for name in ("ideas", "event", "idea_cost", "byte_cost", "truncated", "sentence_costs", "percepts"):
            value = getattr(self, name)
            object.__setattr__(self, name, value.clone() if value is not None else None)


@dataclass(frozen=True)
class SentenceEndState:
    """A completed field, independent of how its grammar produced it.

    An idea has one occupied slot; a relation has three. The two operand
    addresses cached by an idea do not restore its pre-fusion target.
    A selected question is a typed semantic request, never a compose program.
    """

    meaning: Any
    refs: tuple = (-1, -1, -1)
    row_id: int = -1
    where: Any = None
    when: Any = None
    query: Any = None
    order: int = 0
    evidence: tuple = (0., 0.)
    trust: float | torch.Tensor = 0.
    thought_completed: bool = False

    def __post_init__(self):
        from Meaning import ConceptualMeaning
        import math
        if type(self.order) is not int or self.order < -1:
            raise ValueError('completed field order must be nonnegative or unknown (-1)')
        from Meaning import require_sentence_tensor
        def bounded(value, lower, message):
            if not torch.is_tensor(value):
                if not math.isfinite(float(value)) or not lower <= float(value) <= 1:
                    raise ValueError(message)
                return value
            if value.numel() != 1:
                raise ValueError(message)
            scalar = value.detach().reshape(()).clone()
            require_sentence_tensor(torch.isfinite(scalar) & (scalar >= lower) & (scalar <= 1), message)
            return scalar

        poles = 'completed evidence requires two finite poles in [0, 1]'
        if len(self.evidence) != 2:
            raise ValueError(poles)
        object.__setattr__(self, 'evidence', tuple(bounded(x, 0., poles) for x in self.evidence))
        object.__setattr__(self, 'trust', bounded(self.trust, -1.,
            'completed source trust must be a finite scalar in [-1, 1]'))
        if not isinstance(self.meaning, ConceptualMeaning):
            raise TypeError('a sentence end state requires a conceptual field')
        if len(self.refs) != 3 or any(type(ref) is not int or ref == 0 for ref in self.refs):
            raise ValueError('completed references must be native addresses or -1')
        if self.query is not None and not isinstance(self.query, ConceptualMeaning):
            raise ValueError('a completed question requires a conceptual field')
        object.__setattr__(self, 'meaning', self.meaning.snapshot())
        if self.query is not None:
            object.__setattr__(self, 'query', self.query.snapshot())
        for name, wires in (('where', WHERE_WIRES), ('when', 4)):
            value = getattr(self, name)
            if value is not None:
                if not torch.is_tensor(value) or value.shape != (wires,):
                    raise ValueError('a completed field band has its band\'s coordinates')
                object.__setattr__(self, name, value.clone())

    @property
    def end_state(self):
        return self.meaning.roles

    def detached(self):
        return type(self)(self.meaning.detached(), self.refs, self.row_id,
            None if self.where is None else self.where.detach(),
            None if self.when is None else self.when.detach(),
            None if self.query is None else self.query.detached(), self.order, self.evidence, self.trust,
            self.thought_completed)


@dataclass(frozen=True)
class ConceptualField:
    """One field's reading and native attribution, addressed by concept id.

    The where/when belong to the field. Percept events own their coordinates;
    no concept-by-position evidence or input byte trace is stored.
    """

    concept_ids: Any
    evidence: Any
    where: Any
    when: Any
    percepts: Any
    # Each reading's own .where wires ``[B, readings, wires]``: its
    # percept's, muxed in at the lookup; read on the way back (FieldReverse).
    wires: Any = None
    # Percepts said with no concept row, each at its own start ``[B, S, 2]``
    # (percept row, start; ``-1`` where none): the delimiters held between
    # the readings, pasted whole on the way back.
    said: Any = None
    # Each concept's two lanes at its inventory row after the open pass's
    # priming ``[V, B, readings, 2]``, every concept whether it has a seat
    # or not; the reconstruction goes down from it where it is given.
    primed: Any = None
    # Each order-zero concept's sum before its chart ``[len(ids), B,
    # readings]``, where the field was read by the order-zero Sigma: the
    # way back reads it where the chart saturates (NumericPercepts.reverse).
    sums: Any = None
    # The basic percept rows the order-zero Sigma read with an occurrence,
    # in its input order ``[rows]`` (long), as they stood at the read: the
    # way back goes down to these, not to rows admitted since
    # (NumericPercepts.reverse).
    sensory: Any = None
    what: Any = field(default=None, kw_only=True)
    attention: Any = field(default=None, kw_only=True)
    perception: Any = field(default=None, kw_only=True)

    @property
    def state(self):
        from FieldLogic import node_state
        return node_state(self.evidence if self.perception is None else self.perception, self.attention)

    def __post_init__(self) -> None:
        for name in self.__dataclass_fields__:
            value = getattr(self, name)
            object.__setattr__(self, name, None if value is None else value.clone())


    def with_changes(self, **changes):
        """Share unchanged frozen receipts. Snapshot only incoming tensors."""
        if changes.keys() - self.__dataclass_fields__.keys():
            raise TypeError('unknown conceptual field')
        result = object.__new__(type(self))
        for name in self.__dataclass_fields__:
            old = getattr(self, name)
            value = changes.get(name, old)
            if value is not old and value is not None:
                value = value.clone()
            object.__setattr__(result, name, value)
        return result

    @classmethod
    def from_composition(cls, names, evidence, where, when, wires):
        """Take sole ownership of the freshly composed field, snapshot shared metadata."""
        value = cls(names, None, where, when, None, wires)
        object.__setattr__(value, 'evidence', evidence)
        return value

    def focused(self, evidence, *, primed=None):
        """Keep the original observation through successive attention updates."""
        value = self.with_changes(evidence=evidence, primed=primed, sums=None if primed is None else self.sums)
        # Share immutable snapshots rather than cloning two additional fields.
        object.__setattr__(value, 'perception', self.evidence if self.perception is None else self.perception)
        object.__setattr__(value, 'attention', value.evidence)
        return value

    def event_speech(self, states):
        """Only individual and event descriptions may reach event-level speech."""
        permitted = [getattr(state.meaning, 'sentence_kind', None) not in ('relation', 'R')
                     and 0 <= state.order <= 1 if state is not None else True
                     for state in states]
        if all(permitted):
            return self
        weights = self.evidence.new_tensor(permitted)[:, None].expand(self.where.shape[:2])
        return self.scaled_at_locations(weights)

    def scaled_at_locations(self, weights):
        """A fresh evidence product over this snapshot's unchanged attribution."""
        return self.focused(self.evidence * weights.to(self.evidence)[None, :, :, None])

    def detached(self):
        """Detach tensor fields without cloning large primed/evidence slabs."""
        value = object.__new__(type(self))
        for name in self.__dataclass_fields__:
            item = getattr(self, name)
            object.__setattr__(value, name, item.detach() if torch.is_tensor(item) else item)
        return value


@dataclass(frozen=True)
class HeldField(ConceptualField):
    """The readings STM holds at ``done``, side by side: each slot a look
    made one reading, of the rows of the first Pi it holds
    (:func:`SentenceAttends.slot_readings`). Its readings overlap (the
    opening's and a look's), so on the way back where two paste at one place
    the stronger stands (:func:`FieldReverse._reverse_core`)."""


@dataclass(frozen=True)
class MotorCortex(HeldField):
    """Brush-stroke buffer accumulated by ``act()`` across rounds until close.

    Holds opaque motor points ``[stream, reading, dim]``, scalar pressure and
    their ``.where`` locations; expressed at sentence close as output.
    """
    motor_activity: Any = None
    motor_values: Any = None

    def scaled_at_locations(self, weights):
        scaled = super().scaled_at_locations(weights)
        object.__setattr__(scaled, 'motor_activity', self.motor_activity * weights[None])
        object.__setattr__(scaled, 'when', torch.where(weights[..., None] > 0, self.when, -1))
        return scaled

    @classmethod
    def silent(cls, opened, registry=None):
        """No activity, with valid motor stamps even on unread openings."""
        if opened is None:
            return None
        batch, width = opened.where.shape[:2]
        if registry is None:
            from WhereRegistry import WhereRegistry
            registry = WhereRegistry([('motor', max(1, width))])
        lo, hi = registry.motor_text
        slots = torch.arange(width, device=opened.where.device) % (hi - lo)
        stamps = registry.band(lo + slots).detach().expand(batch, -1, -1)
        return cls(opened.concept_ids, torch.zeros_like(opened.evidence),
                   torch.full_like(opened.where, -1), torch.full_like(opened.when, -1),
                   None, stamps,
                   motor_activity=opened.evidence.new_zeros(0, *opened.where.shape[:2]))


@dataclass(frozen=True)
class Understanding:
    """Immutable logical products of one ``forward()`` call."""

    perceptual_context: Any = None
    conceptual_state: Any = None
    symbolic_state: Any = None
    reconstruction_carriers: Mapping[str, Any] = field(
        default_factory=lambda: MappingProxyType({}))
    execution: Any = field(default=None, repr=False, compare=False)
    # The serial path owns completed fields. Other topologies retain their
    # dense answer seed.
    answer_seed: Any = field(default=None, repr=False, compare=False)
    sentence_states: tuple = field(default_factory=tuple, repr=False, compare=False)
    sentence_records: tuple = field(default_factory=tuple, repr=False, compare=False)
    sentence_fields: Mapping[int, tuple] = field(
        default_factory=lambda: MappingProxyType({}), repr=False, compare=False)
    input_reconstruction: InputReconstruction | None = field(
        default=None, repr=False, compare=False)

    motor_cortex: MotorCortex | None = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "sentence_states", tuple(self.sentence_states))
        object.__setattr__(self, "sentence_records", tuple(self.sentence_records))
        object.__setattr__(self, "sentence_fields", MappingProxyType({
            int(slot): tuple(rows) for slot, rows in self.sentence_fields.items()}))
        carriers = self.reconstruction_carriers
        if not isinstance(carriers, MappingProxyType):
            object.__setattr__(
                self, "reconstruction_carriers",
                MappingProxyType(dict(carriers or {})))
        for forbidden in ("desired", "answer", "target", "surface"):
            if forbidden in self.reconstruction_carriers:
                raise ValueError(
                    f"reconstruction carriers may not hold {forbidden!r}")

    @property
    def has_conceptual_state(self) -> bool:
        return self.conceptual_state is not None
