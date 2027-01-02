"""Answer derivation and construction values for ``Model.reverseOutput()``.

Question resolution produces an ``AnswerDerivation`` with owned conceptual
ideas, the selected row sentence_states, target-free question context, and named
synthesis references. Thinking transforms these ideas before realization
through the answer path. ``answer_symbol`` remains the dense compatibility
seed for topologies without indexed programs. Neither value carries a
desired ``Data`` answer.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Optional, Tuple

import torch

from Meaning import ConceptualMeaning


def no_thought_rules(model):
    """A grammar with no thought rule: nothing is concluded at a closing, so
    the answer can only say the sentence's own meaning (the echo, 19.137)."""
    registry = getattr(model, 'grammatical_thoughts', None)
    if registry is None:
        registry = getattr(getattr(model, 'symbolSpace', None), 'grammatical_thoughts', None)
    return registry is not None and getattr(registry, 'operations', None) == ()


def witness(model, meaning, reading, *, row=0):
    """The lexical occurrences retained by this reading, in native position order."""
    from dataclasses import replace
    from ThoughtReferences import bindings
    if not (no_thought_rules(model) and getattr(model, 'answer_synthesis', False)):
        return meaning
    if reading is None or reading.word_ids is None or reading.word_extents is None:
        return meaning
    ids, places = reading.word_ids, reading.word_extents
    live = (ids >= 0) & (places[:, 1] > places[:, 0])
    if not bool(live.any()):
        return meaning
    # The native cut can give a separator its own percept and symbol.
    # It contributes to spelling but does not identify a referent.
    from SentenceField import staged_bytes
    from WordSurfaces import delimiter_spans
    raw = staged_bytes(model)
    whole = getattr(model, 'wholeSpace', None)
    if raw is not None and hasattr(whole, 'delimiter_values'):
        separators = delimiter_spans(raw[row:row + 1].to(places.device), places[None],
                                    whole.delimiter_values(places.device))[0]
        live = live & ~separators
    starts, witnesses = places[live, 0], ids[live]
    if len(starts.unique()) < len(starts):
        draw = torch.randperm(len(starts), device=starts.device)
        starts, witnesses = starts[draw], witnesses[draw]
    words = tuple(witnesses[starts.argsort(stable=True)].tolist())
    return replace(meaning, bindings=dict(bindings(meaning), _perceived_words=words))


def perceived_meanings(owner, meaning, words, row):
    """Each heard occurrence names an existing concept; its dictionary owns its form."""
    from dataclasses import replace
    addresses = [(cid, owner._concept_row_of(cid)) for cid in words]
    known = [(cid, address) for cid, address in addresses if address is not None]
    if not known:
        return ()
    ids, rows = zip(*known)
    rows = torch.tensor(rows, device=meaning.roles.device)
    with torch.no_grad():
        codes = owner.similarity_codebook.lookup_rows(rows, stream=row)
        codes = owner.interpret.lexical_atoms(rows, codes, stream=row)
    width = meaning.roles.shape[-1]
    points = torch.nn.functional.pad(codes[:, :width], (0, max(0, width - codes.shape[-1])))
    return tuple(replace(ConceptualMeaning.from_description(point),
                         role_refs=(('sym', cid), None, None), bindings={'_evidence_kind': 'perception'})
                 for cid, point in zip(ids, points, strict=True))


def concluded_meanings(meaning, *, perception_owner=None, row=0):
    """Realize filled variables, or the complete proposition when none was asked.

    The question's fixed operands remain in its proof. They are not extra
    answers to its open referent, and require no second lookup to remove.
    """
    from dataclasses import replace
    from ThoughtReferences import bindings, open_slots
    from BindingAnswers import references
    words = bindings(meaning).get('_perceived_words')
    if perception_owner is not None and words is not None:
        if not words:
            return ()
        # Perceiving the terms of a question witnesses those lexical ideas
        # even while the question's referent remains open.
        witnessed = perceived_meanings(perception_owner, meaning, words, row)
        if witnessed:
            return witnessed
    if open_slots(meaning):
        return ()
    values = references(meaning)
    if not values:
        return (meaning,)
    data = bindings(meaning)
    provenance = {name: data[name] for name in ('_evidence_pair', '_evidence_kind',
        '_producing_operation', '_thought_witnesses', '_query_occurrence') if name in data}
    return tuple(replace(ConceptualMeaning.from_description(value),
        role_refs=(reference, None, None), bindings=provenance,
        constituents=meaning.constituents, scope=meaning.scope, sentence_kind='idea',
        _evidence_pair_t=None if '_evidence_pair' in provenance else getattr(meaning, '_evidence_pair_t', None))
        for reference, value in values)


def _decode_text(ids):
    return tuple(bytes(row).rstrip(b'\0').decode('utf8', 'replace') for row in ids.tolist())


class _AnswerBytes:
    """A single final text receipt shared by detached copies of an answer."""
    def __init__(self, ids, packet):
        self.ids = ids
        self.copies = []
        packet.report_tensors([ids], self.finish)

    def finish(self, fields):
        texts = _decode_text(fields[0])
        for ref in self.copies:
            output = ref()
            if output is not None:
                object.__setattr__(output, 'texts', texts)
        self.copies.clear()

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, row):
        # Only mixed-source reports consumed before the barrier need this.
        if not hasattr(self, '_early'):
            self._early = _decode_text(self.ids.cpu())
        return self._early[row]


def single_output(model, derivation, field):
    """Render one output field through the perceptual decoder.

    A MotorCortex supplies whole points, pressures and output locations. An
    ordinary conceptual field first takes the learned inverse down to basic
    percepts. Both use the same native percept spelling and placement, with
    gradients on the strengths that produced the answer.
    """
    with model.attention.control.generation_scope(), model._synthesis_guard():
        realized = model.reverse(model.conceptualSpace.subspace.carrier_like(), field=field)
    surface = realized.materialize()
    activity = realized._radix_activity
    amounts = activity.amounts
    from BreakPacket import current
    packet = current()
    ids = surface[:, 0].detach()
    if (getattr(packet, 'mlx_scan', None) is not None and getattr(packet, 'mlx_page', None) is None
            and not packet._was_read and packet._queue_on_close):
        texts = _AnswerBytes(ids.byte(), packet)
    else:
        queued = getattr(getattr(model, 'environment', None), 'packet', None)
        if getattr(queued, 'mlx_scan', None) is not None and getattr(queued, 'mlx_page', None) is None:
            texts = _decode_text(queued.final_ids(ids.byte()))
        else:
            texts = _decode_text(ids.long().cpu())
    return AnswerConstruction(actual=surface, derivation=derivation, byte_amounts=amounts,
        # No walk names concepts: the one output is the field's own reversal.
        concepts=surface.new_zeros(len(surface), 0, 1, dtype=torch.float32),
        percepts=realized._reconstruction_percepts, surface=surface,
        trace=derivation.grammar_trace + ({'operation': 'output:single'},), texts=texts)


def with_field(model, construction, field):
    """``construction`` with the conceptual field its answer is made from:
    the field from which its answer of values is read (:func:`intensity`)."""
    if field is None:
        return construction
    from dataclasses import replace
    return replace(construction, answer_field=field)


def _read_values(model, field, owner):
    """Resolve opaque motor points against the numeric readout's own seats."""
    if getattr(field, 'motor_values', None) is not None and model.outputSpace.field_readout is not None:
        from FieldProjection import inventory
        from MotorCortex import match_points, content, address_start
        excluded = {seat for row, seat in owner._concept_allocator.brought.items()
                    if owner.basic_percepts.dorsal(row)}
        seats = [seat for seat in inventory(owner) if seat not in excluded]
        if seats:
            points = field.motor_values
            codes = owner.similarity_codebook.lookup_rows(seats).to(points)
            start = address_start(owner)
            codes = content(codes, start)
            rows = match_points(content(points, start), codes)
            ids = rows.new_tensor([owner.concept_id_at_row(seat) for seat in seats])
            power = field.motor_activity.clamp(0., 1.) * codes.any(-1)[rows]
            positive = power.new_zeros(len(ids), *rows.shape).scatter(0, rows[None], power)
            field = field.with_changes(concept_ids=ids,
                                       evidence=torch.stack((positive, torch.zeros_like(positive)), -1))
    return model.outputSpace.read_field(field, owner)


def values_only(model, derivation, field, forward):
    """A sentence's answer where no bytes are made
    (``architecture.outputText`` 0): its values alone, the field ``field``
    at ``done`` read by the output's readout
    (:meth:`Spaces.OutputSpace.read_field`), as the numeric stem's answer
    is read; ``forward``, the forward's own readout, where no field was
    kept. With ``architecture.outputIntensity`` 0 the output has no readout
    and the values read are zeros: the answer holds nothing."""
    actual = forward if field is None else _read_values(model, field, model._concept_owner())
    return with_field(model, AnswerConstruction(actual=actual, derivation=derivation,
        concepts=None, percepts=None, surface=None,
        # Each row says no words.
        trace=derivation.grammar_trace + ({'operation': 'output:values'},), texts=('',) * len(actual)), field)


def teach_intensity(model, optimizer, construction, values, mask):
    """The local update of the readout by the intensities asked of
    ``construction``. A row learns only where its answer is the readout's own
    value: one that said nothing, or whose value an atom gave, does not."""
    asked = [value is not None and not isinstance(value, str) for value in values]
    if not any(asked) or model.outputSpace.field_readout is None:
        return
    read = intensity(model, construction)
    if read is None or optimizer.numeric is None:
        return
    raw = optimizer.numeric[2].detach()
    target = raw.clone()
    for row, value in enumerate(values):
        if asked[row]:
            target[row] = model.outputSpace.prepOutput([value]).to(raw).reshape(-1)
    taught = torch.tensor(asked, device=raw.device) & mask.to(raw.device)
    taught = taught & (read.detach().reshape(raw.shape).to(raw) == raw).all(-1)
    optimizer.numeric_target(target, taught)


def intensity(model, construction):
    """The answer of values of ``construction``, ``[batch, *outputShape]``:
    the field it is made from read by the output's readout
    (:meth:`Spaces.OutputSpace.read_field`), as the numeric stem's answer is
    read; zeros where the output has no readout
    (``architecture.outputIntensity`` 0). A text model's answer has its
    bytes and these values from the one field; the kind of the answer asked
    chooses which is scored (:meth:`Models.BasicModel._output_target_cost`),
    so no desired answer enters the making. The field is read attached, so
    the cost reaches the readout and what the field was read from. ``None``
    where the answer carries no field."""
    if construction.answer_field is None:
        return None
    owner = model._concept_owner()
    values = _read_values(model, construction.answer_field, owner)
    from Understanding import MotorCortex
    if isinstance(construction.answer_field, MotorCortex):
        field = construction.answer_field
        from MotorCortex import decode
        activity = decode(owner, field) if field.motor_values is not None else field.motor_activity
        spoken = activity.any(dim=(0, 2))
        # A motor stroke can paint the native atom of an intensity as
        # well as a word. Its learned centroid is the scalar it emits.
        basic = owner.basic_percepts
        grounded = [source == 'grounded' for source in getattr(construction.derivation, 'row_sources', ())]
        if (getattr(model, 'answers_intensity', False) and len(grounded) == len(values) and any(grounded)
                and values[0].numel() == 1 and len(activity)):
            atoms = [r for r in basic.promoted_rows if r < len(activity) and basic.is_value(r)]
            if atoms and activity.shape[2]:
                strength = activity[atoms].amax(2).to(torch.float32)
                peak = strength.amax(0)
                from util import TheXMLConfig
                sharpness = float(TheXMLConfig.get('architecture.reconstructionWhatSharpness'))
                # Decode competing native values with the spelling decoder's
                # graded selectivity, so numeric error reaches the stroke.
                weights = (strength / peak.clamp_min(torch.finfo(strength.dtype).tiny)).pow(sharpness)
                felt = (weights * basic.felt(atoms).to(weights)[:, None]).sum(0) / weights.sum(0).clamp_min(1.)
                live = values.new_tensor(grounded, dtype=torch.bool) & (peak > 0)
                values = torch.where(live.reshape_as(values), felt.to(values).reshape_as(values), values)
        spoken_list = spoken.tolist()
        for row, is_grounded in enumerate(grounded):
            if not is_grounded or (row < len(spoken_list) and spoken_list[row]):
                continue
            meanings = getattr(construction.derivation, 'answer_meanings', ())
            if row >= len(meanings) or not meanings[row]:
                continue
            concept = meanings[row][0].role_refs[0][1]
            from PerceptCollections import members
            percepts = members(owner, concept) or owner.percepts_of_concept(concept)
            if len(percepts) == 1 and basic.is_value(percepts[0]):
                val = basic.felt(percepts).to(values)
                values = values.index_copy(0, torch.tensor([row], device=values.device), val.reshape_as(values[row:row+1]))
                spoken = spoken | (torch.arange(len(spoken), device=spoken.device) == row)
        return torch.where(spoken.reshape(-1, *([1] * (values.ndim - 1))), values, 0.).clamp(0., 1.)
    if not getattr(model, 'answers_intensity', False) or not len(values) or values[0].numel() != 1:
        return values.clamp(0., 1.)
    # An explicitly resolved atomic intensity already owns a learned inverse
    # in the percept alphabet. Other concepts use the dense field readout.
    for row, source in enumerate(getattr(construction.derivation, 'row_sources', ())):
        if source != 'grounded':
            continue
        meaning, = construction.derivation.answer_meanings[row]
        concept = meaning.role_refs[0][1]
        from PerceptCollections import members
        percepts = members(owner, concept) or owner.percepts_of_concept(concept)
        if len(percepts) == 1 and owner.basic_percepts.is_value(percepts[0]):
            values = values.index_copy(0, torch.tensor([row], device=values.device),
                owner.basic_percepts.felt(percepts).to(values).reshape_as(values[row:row+1]))
    return values.clamp(0., 1.)


def emitted_meanings(episode):
    """Each executed production contributes its operand once, in execution order."""
    return tuple(record.result.evidence['emission'] for record in getattr(episode, 'records', ())
                 if record.kind == 'thought' and record.result is not None
                 and record.result.semantic_id == 'act' and 'emission' in record.result.evidence)


def thought_answer_meanings(selected):
    """Adapt owned checked results without a reader or another execution.

    A set remains an ordered tuple of complete members. Codes are unary
    concepts; subgoals carry the child's typed result. The live path keeps its concluded tensors attached. Stored results already
    carry their storage boundary; realization adds no new gradient cut.
    """
    from Queries import ThoughtResult
    from Layers import MeaningExpectation
    checked = getattr(selected, "result", None)
    meaning = getattr(selected, "meaning", None)
    from ThoughtReferences import bindings, open_slots
    if isinstance(meaning, ConceptualMeaning) and '_open_references' in bindings(meaning):
        # The concluded binding is the answer, even when the last operation
        # was only one link in its proof. An exhausted question is unanswered.
        return concluded_meanings(meaning)
    seen = set()
    while isinstance(checked, ThoughtResult) and checked.result_kind == "subgoal":
        if id(checked) in seen or len(seen) >= 64:
            raise ValueError("cyclic or over-deep thought result")
        seen.add(id(checked))
        checked = checked.value
        meaning = checked.request if isinstance(checked, ThoughtResult) else None
    if not isinstance(checked, ThoughtResult):
        return ()
    request = checked.request
    width = int(request.roles.shape[-1])
    if checked.result_kind == "truth":
        if not isinstance(meaning, ConceptualMeaning):
            raise TypeError("truth answer requires its complete selected meaning")
        return (meaning,)
    if checked.result_kind == "prediction":
        value = checked.value
        if value is None:
            return ()
        if not isinstance(value, MeaningExpectation):
            raise TypeError("prediction answer requires a MeaningExpectation")
        if (value.roles.shape != request.roles.shape
                or value.presence_logits.shape != (3,)
                or not bool(torch.isfinite(value.presence_logits).all())):
            raise ValueError("prediction answer differs from the full role shape")
        return (ConceptualMeaning(value.roles,
                (True, True, True),
                bindings=value.bindings, scope=value.scope),)
    if checked.result_kind in ("code", "concept"):
        value = checked.value
        if value is None:
            return ()
        if not torch.is_tensor(value) or value.shape != (width,):
            raise ValueError("code answer requires one full-width conceptual value")
        roles = torch.stack((value, torch.zeros_like(value),
                             torch.zeros_like(value)))
        return (ConceptualMeaning(
            roles, (True, False, False),
            role_refs=(checked.evidence.get("reference"), None, None),
            bindings=request.bindings, scope=request.scope),)
    if checked.result_kind != "set":
        raise ValueError(f"unsupported thought answer kind {checked.result_kind!r}")
    answers = []
    for member in checked.value or ():
        stored = member.get("meaning")
        if isinstance(stored, ConceptualMeaning):
            if stored.roles.shape != request.roles.shape:
                raise ValueError("set member differs from the conceptual width")
            answers.append(stored)
            continue
        value, reference = member.get("value"), member.get("reference")
        if not torch.is_tensor(value) or value.shape != (width,) or reference is None:
            raise ValueError("set answer member requires its owned payload and reference")
        req_flags = request.role_mask_flags()
        opened = [slot for slot in (0, 2) if not req_flags[slot]]
        if len(opened) != 1:
            raise ValueError("reference set answer requires one open operand role")
        slot = opened[0]
        roles, refs = request.roles.clone(), list(request.role_refs)
        mask_flags = list(req_flags)
        mask_flags[slot] = True
        roles[slot], refs[slot] = value, reference
        answers.append(ConceptualMeaning(roles, tuple(mask_flags),
            polarity=request.polarity, role_refs=tuple(refs),
            bindings=request.bindings, scope=request.scope))
    return tuple(answers)


@dataclass(frozen=True)
class StepChoice:
    """One row's hard resolve-step choice (mathematical thinking spec 6.3).

    ``kind`` is ``"answer"`` (answer the active question) or ``"open"``
    (defer it and pose the subquestion ``operand``, a presented referent).  ``role`` says which question was
    active: ``"root"`` (the presented question), ``"pending"`` (the
    subquestion posed at the previous iteration) or ``"open"`` (the newest
    unanswered LTM input).  ``referent`` names it (``None`` for the root);
    ``question_rep`` is its QUERY representation. ``log_prob`` is the chooser's log
    probability of this choice (a tensor while the graph is live) for the
    policy objective; ``candidates`` are the labels it chose among.
    """

    kind: str
    row: int = 0
    role: str = "root"
    referent: Optional[str] = None
    operand: Any = None
    question_rep: Any = field(default=None, repr=False, compare=False)
    log_prob: Any = field(default=None, repr=False, compare=False)
    index: int = 0
    candidates: Tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if self.kind not in ("answer", "open"):
            raise ValueError(f"unknown step kind {self.kind!r}")
        object.__setattr__(self, "candidates", tuple(self.candidates))


@dataclass(frozen=True)
class PreparedGeneration:
    """The one generation read and bounded lexical bank of a resolved answer."""

    materialized: tuple
    root: torch.Tensor
    bank: Any
    attention: Any
    with_grad: bool


@dataclass(frozen=True)
class AnswerDerivation:
    """A resolved conceptual answer plus its owned derivation record.

    ``conceptual_answer`` retains the full-width result of resolution and
    thinking. ``answer_symbol`` serves only topologies without row programs.
    ``step`` carries one :class:`StepChoice` per batch row when the
    thinking resolve step ran (``None`` per row otherwise); ``exact_steps``
    is retained for trace-shape compatibility and is always empty (the
    runtime carries no exact primitives).
    """

    answer_symbol: Any
    grammar_trace: Tuple[Any, ...] = field(default_factory=tuple)
    bindings: Mapping[str, Any] = field(default_factory=dict)
    synthesis_references: Tuple[int, ...] = field(default_factory=tuple)
    sentence_location: Optional[int] = None
    prefix: Any = None
    resolved: bool = True
    source: str = "identity"
    row_sources: Tuple[str, ...] = field(default_factory=tuple)
    step: Tuple[Optional[StepChoice], ...] = field(default_factory=tuple)
    exact_steps: Tuple[Any, ...] = field(default_factory=tuple)
    sentence_states: Tuple[Any, ...] = field(default_factory=tuple, repr=False, compare=False)
    conditioning_context: Any = field(default=None, repr=False, compare=False)
    conceptual_answer: Any = field(default=None, repr=False, compare=False)
    # Presentation metadata is owned before realization. It carries no target
    # and does not cause another query or another conditioning pass.
    questions: Tuple[Any, ...] = field(default_factory=tuple, repr=False, compare=False)
    # Completed selected grammatical questions are ordinary-thought episodes,
    # not a second answer representation.  The live records remain owned by
    # WhatInteractionMemory; this tuple links a realized response to the
    # actual boundary execution that supplied its evidence.
    selected_thoughts: Tuple[Any, ...] = field(
        default_factory=tuple, repr=False, compare=False)
    # Per-row typed answer members, including every member of a checked set.
    # These are views of the prepared answer, not another memory owner.
    answer_meanings: Tuple[Tuple[ConceptualMeaning, ...], ...] = field(
        default_factory=tuple, repr=False, compare=False)
    # Replacing a conceptual answer creates a new read of its own root.
    generation: Optional[PreparedGeneration] = field(
        default=None, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "grammar_trace", tuple(self.grammar_trace))
        object.__setattr__(self, "synthesis_references",
                           tuple(int(i) for i in self.synthesis_references))
        object.__setattr__(self, "bindings", dict(self.bindings or {}))
        object.__setattr__(self, "row_sources", tuple(self.row_sources))
        object.__setattr__(self, "step", tuple(self.step))
        object.__setattr__(self, "exact_steps", tuple(self.exact_steps))
        object.__setattr__(self, "sentence_states", tuple(self.sentence_states))
        object.__setattr__(self, "questions", tuple(self.questions))
        object.__setattr__(self, "selected_thoughts", tuple(self.selected_thoughts))
        object.__setattr__(self, "answer_meanings", tuple(
            tuple(row) for row in self.answer_meanings))
        if self.conditioning_context is not None:
            object.__setattr__(self, "conditioning_context",
                               self.conditioning_context.clone())
        if self.conceptual_answer is not None:
            object.__setattr__(self, "conceptual_answer", self.conceptual_answer.clone())


@dataclass(frozen=True)
class AnswerConstruction:
    """The realized answer and every stage it passed through."""

    actual: Any
    derivation: AnswerDerivation
    concepts: Any = None
    percepts: Any = None
    surface: Any = None          # input-event realization for text scoring
    trace: Tuple[Any, ...] = field(default_factory=tuple)
    texts: Tuple[Optional[str], ...] = field(default_factory=tuple)
    byte_amounts: Any = None         # graded writer output [batch, place, byte]
    answer_field: Any = None         # the conceptual field the answer is made from
    # (words [batch], capacity) where the generate walk made the answer: the
    # words it said of those the answer holds room for (SentencePath.answer_length).
    length: Any = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "trace", tuple(self.trace))
        if isinstance(self.texts, _AnswerBytes):
            from weakref import ref
            self.texts.copies.append(ref(self))
        else:
            object.__setattr__(self, "texts", tuple(self.texts))
