"""Levelled execution records over the existing What memory owner.

No memory is allocated here. The mixin uses WhatInteractionMemory._what_slots,
the one chronological history, and ``_thought_held``, each row's progress
(:class:`ThoughtProgress`), which each stored record advances by one step;
there is no second planner stack. ConceptualMeaning remains the semantic value.
"""

from dataclasses import dataclass, field, fields, replace
import collections
from collections.abc import Mapping
import math

import torch

from Meaning import ConceptualMeaning, _freeze_metadata, require_sentence_tensor
from Queries import THOUGHT_EXECUTORS, ThoughtResult
from What import LTMSlot, WhatSlotOperation


# Native operations declare the evidence they can put in the chronology.
# Keep additional evidence emitted by individual results and older records.
_RECORD_EVIDENCE_KINDS = frozenset(d.evidence_kind for d in THOUGHT_EXECUTORS.values()) | {
    "fact", "question", "observation", "estimate", "concept-codebook", "implication",
    "conceptual-presence", "pervasion", "existence",
    # An exhausted context, and a premise backward inference still seeks.
    "subgoal",
}


@dataclass(frozen=True)
class ThoughtRecord:
    id: int
    episode: int
    kind: str
    level: int
    meaning: ConceptualMeaning | None = None
    operation: str = ""
    cost: int = 0
    budget: int = 0
    pressure: float = 0.0
    forced: bool = False
    support_true: float = 0.0
    support_false: float = 0.0
    evidence_kind: str = "unverified"
    sources: tuple = ()
    reason: str = ""
    semantic_delta: float = 0.0
    result: ThoughtResult | None = None
    address: tuple | None = None
    opened_by_chooser: bool = False

    def __getattribute__(self, name):
        value = object.__getattribute__(self, name)
        if name in ("semantic_delta", "support_true", "support_false") and torch.is_tensor(value):
            value = float(value)
            object.__setattr__(self, name, value)
        return value

    def _copy_with(self, **changes):
        clone = object.__new__(type(self))
        for field_info in fields(self):
            name = field_info.name
            val = changes[name] if name in changes else object.__getattribute__(self, name)
            object.__setattr__(clone, name, val)
        return clone

    def __post_init__(self):
        for name in ("id", "episode", "level", "cost", "budget"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 0:
                raise ValueError(f"thought {name} must be a non-negative integer")
        if self.kind not in (
            "begin",
            "thought",
            "descend",
            "return",
            "cutoff",
            "finish",
        ):
            raise ValueError("unknown thought transition")
        if self.meaning is not None and not isinstance(self.meaning, ConceptualMeaning):
            raise TypeError("thought content requires a complete ConceptualMeaning")
        if self.kind in ("begin", "thought", "descend") and self.meaning is None:
            raise ValueError("thought content cannot be empty")
        from ThoughtReferences import has_open_slots
        if self.kind in ("begin", "descend") and not (has_open_slots(self.meaning)
                or (self.kind == "begin" and self.opened_by_chooser)):
            raise ValueError(
                "a thinking context requires an open slot or a chooser-opened root"
            )
        for name in ("support_true", "support_false"):
            raw_val = object.__getattribute__(self, name)
            if torch.is_tensor(raw_val):
                require_sentence_tensor(
                    torch.isfinite(raw_val) & (raw_val >= 0) & (raw_val <= 1),
                    "thought evidence degrees must be finite and between zero and one",
                )
            else:
                value = float(raw_val)
                if not math.isfinite(value) or not 0 <= value <= 1:
                    raise ValueError(
                        "thought evidence degrees must be finite and between zero and one"
                    )
        if self.meaning is None:
            for name in ("support_true", "support_false"):
                raw_val = object.__getattribute__(self, name)
                if torch.is_tensor(raw_val):
                    require_sentence_tensor(
                        raw_val == 0,
                        "thought support requires its complete grammatical proposition",
                    )
                elif raw_val:
                    raise ValueError(
                        "thought support requires its complete grammatical proposition"
                    )
        if not math.isfinite(float(self.pressure)) or self.pressure < 0:
            raise ValueError("thought pressure must be finite and non-negative")
        raw_delta = object.__getattribute__(self, "semantic_delta")
        if torch.is_tensor(raw_delta):
            require_sentence_tensor(torch.isfinite(raw_delta) & (raw_delta >= 0),
                                    "thought semantic delta must be finite and non-negative")
        elif not math.isfinite(float(raw_delta)) or raw_delta < 0:
            raise ValueError("thought semantic delta must be finite and non-negative")
        if self.evidence_kind not in _RECORD_EVIDENCE_KINDS:
            raise ValueError(f"unknown thought evidence kind {self.evidence_kind!r}")
        if self.result is not None:
            if not isinstance(self.result, ThoughtResult):
                raise TypeError("thought result requires a checked ThoughtResult")
            if self.kind not in ("thought", "return", "finish"):
                raise ValueError("only executed/returned/finished thoughts carry a result")
            if self.meaning is None:
                raise ValueError("thought result requires its complete grammatical meaning")
            if self.result.request.roles.shape != self.meaning.roles.shape:
                raise ValueError("thought result changed the episode conceptual width")
        object.__setattr__(self, "sources", _freeze_metadata(self.sources))
        if self.address is not None:
            if len(self.address) != 4 or not all(math.isfinite(float(x)) for x in self.address):
                raise ValueError('thought address requires four finite coordinates')
            object.__setattr__(self, 'address', tuple(float(x) for x in self.address))

    def snapshot(self, *, detach):
        meaning = self.meaning
        if meaning is not None:
            meaning = meaning.detached() if detach else replace(meaning)
        result = self.result
        if result is not None and detach:
            result = result.detached()
        return self._copy_with(meaning=meaning, result=result)


@dataclass(frozen=True)
class ThoughtContextView:
    """A derived view, with no parent pointer or independent mutable state."""

    initial: ConceptualMeaning
    meaning: ConceptualMeaning
    results: tuple = ()


@dataclass(frozen=True)
class ThoughtState:
    episode: int
    contexts: tuple
    work_budget: int
    work_spent: int
    pressure: float
    finished: bool = False
    cutoff_depth: int | None = None
    drain_count: int = 0
    focus_when: tuple | None = None

    @property
    def level(self):
        return len(self.contexts) - 1

    @property
    def work_remaining(self):
        return self.work_budget - self.work_spent

    @property
    def forced(self):
        return self.cutoff_depth is not None


@dataclass(frozen=True)
class ThoughtProgress:
    """A row's thinking as its records leave it: the current episode's
    state (``None`` before any episode), the id of the last record, and the
    pervasion pairs found in the current episode, by the role references of
    the meaning they judge. The owner holds one per row and advances it by
    each record it stores (:func:`advance`)."""

    state: ThoughtState | None = None
    previous: int = -1
    implicit: Mapping = field(default_factory=dict)


def advance(progress, record):
    """The progress after one more record: the record is checked against
    the progress it follows, and a record that does not follow it is
    refused (``ValueError``); the progress given is not changed."""
    state, previous, implicit = progress.state, progress.previous, dict(progress.implicit)
    def judged(pair, record):
        from ThoughtReferences import bindings
        if record.kind == 'finish' and bindings(record.meaning).get('_implicit_judgements'):
            if record.meaning.role_refs not in implicit:
                raise ValueError('implicit judgement has no replayed pervasion')
            return tuple(max(a, b) for a, b in zip(pair, implicit[record.meaning.role_refs]))
        return pair
    if record.id <= previous:
        raise ValueError("thought occurrences must be strictly chronological")
    previous = record.id
    if record.result is not None and 'pervasion_derivation' in record.result.evidence:
        from Intuition import pervade
        proof = record.result.evidence['pervasion_derivation']
        pair = tuple(pervade(proof['parts'], proof['property']).tolist())
        key = record.result.evidence['meaning'].role_refs
        implicit[key] = tuple(max(a, b) for a, b in zip(pair, implicit.get(key, (0., 0.))))
        if any(abs(a-b) > 1e-6 for a, b in zip(judged(pair, record),
                (record.support_true, record.support_false))):
            raise ValueError('pervasion pair differs from its parts')
    if record.result is not None and 'derivation' in record.result.evidence:
        from ThoughtInference import replay_pair
        computed = replay_pair(record.result.evidence)
        # replay_pair already joins the alternatives held at this event.
        # A later serial write may have replaced an earlier conclusion.
        if any(abs(x-y) > 1e-6 for x, y in zip(judged(computed, record),
                (record.support_true, record.support_false))):
            raise ValueError('thought derivation pair differs from replayed supports')
    if record.result is not None and 'intuition_derivation' in record.result.evidence:
        from Intuition import replay
        proofs = record.result.evidence['intuition_derivation']
        computed = tuple(replay(proofs)[1].tolist()) if proofs else (0., 0.)
        for _, pair in record.result.evidence.get('alternatives', ()):
            computed = tuple(max(a, b) for a, b in zip(computed, pair))
        if any(abs(x-y) > 1e-6 for x, y in zip(judged(computed, record),
                (record.support_true, record.support_false))):
            raise ValueError('intuition pair differs from replayed rule firings: '
                f'event={record.kind}/{record.operation}, replay={judged(computed, record)}, '
                f'recorded={(record.support_true, record.support_false)}, '
                f'references={record.meaning.role_refs}')
    if record.result is not None and 'operand_pair' in record.result.evidence:
        computed = tuple(float(x) for x in record.result.evidence['operand_pair'][::-1])
        if any(abs(x-y) > 1e-6 for x, y in zip(judged(computed, record),
                (record.support_true, record.support_false))):
            raise ValueError('thought negation pair differs from replayed supports')
    if record.kind == "begin":
        implicit = {}
        if state is not None and not state.finished:
            raise ValueError("new thought episode overlaps an active context")
        if (
            record.level != 0
            or record.episode != record.id
            or record.cost
            or record.forced
        ):
            raise ValueError("invalid root thought episode")
        state = ThoughtState(
            record.episode,
            (ThoughtContextView(record.meaning, record.meaning),),
            record.budget,
            0,
            0.0,
            focus_when=record.address,
        )
    else:
        if state is None or state.finished or record.episode != state.episode:
            raise ValueError("thought event has no matching active episode")
        if record.budget:
            raise ValueError("only the root begin event may declare a work budget")
        if (
            record.meaning is not None
            and record.meaning.roles.shape != state.contexts[0].initial.roles.shape
        ):
            raise ValueError("thought meaning changed the episode conceptual width")
        if record.kind == "cutoff":
            if (
                state.forced
                or record.level != state.level
                or record.cost
                or not record.forced
            ):
                raise ValueError("invalid or repeated thought cutoff")
            state = replace(state, cutoff_depth=state.level)
        else:
            if state.forced:
                if (
                    record.kind not in ("return", "finish")
                    or record.cost
                    or not record.forced
                ):
                    raise ValueError(
                        "budget cutoff permits only one bounded return/finish drain"
                    )
                state = replace(state, drain_count=state.drain_count + 1)
                if state.drain_count > state.cutoff_depth + 1:
                    raise ValueError("thought termination drain exceeded its bound")
            else:
                if (
                    record.cost < 1
                    or record.forced
                    or record.cost > state.work_remaining
                ):
                    raise ValueError(
                        "ordinary thought work exceeded the shared budget"
                    )
                spent = state.work_spent + record.cost
                state = replace(
                    state,
                    work_spent=spent,
                    pressure=spent / max(1, state.work_budget),
                )
            contexts = list(state.contexts)
            if record.kind == "thought":
                if record.level != state.level:
                    raise ValueError(
                        "ordinary thought cannot change execution level"
                    )
                contexts[-1] = replace(contexts[-1], meaning=record.meaning)
            elif record.kind == "descend":
                if record.level != state.level + 1:
                    raise ValueError("thought descent skipped a level")
                contexts.append(ThoughtContextView(record.meaning, record.meaning))
            elif record.kind == "return":
                if state.level == 0 or record.level != state.level - 1:
                    raise ValueError("thought return underflow or non-LIFO level")
                contexts.pop()
                contexts[-1] = replace(
                    contexts[-1], results=contexts[-1].results + (record,)
                )
            elif record.kind == "finish":
                if state.level != 0 or record.level != 0:
                    raise ValueError("only the root context can finish an episode")
                if record.meaning is not None:
                    contexts[0] = replace(contexts[0], meaning=record.meaning)
                state = replace(state, finished=True)
            state = replace(state, contexts=tuple(contexts))
    if abs(float(record.pressure) - state.pressure) > 1e-9:
        raise ValueError("thought pressure differs from the shared work history")
    return ThoughtProgress(state, previous, implicit)


def settled(progress):
    """Refuse progress whose budget is spent with no cutoff recorded: a
    stored run of records must end with its cutoff."""
    state = progress.state
    if (
        state is not None
        and not state.finished
        and not state.work_remaining
        and not state.forced
    ):
        raise ValueError("exhausted thought history is missing its cutoff event")
    return progress


def _meaning_checkpoint(meaning):
    """A meaning as a checkpoint holds it: detached cpu tensors beside its
    tensor-free metadata; ``ConceptualMeaning(**value)`` rebuilds it."""
    meta = meaning.metadata()
    ev_t = getattr(meaning, '_evidence_pair_t', None)
    src_t = getattr(meaning, '_source_evidence_t', None)
    if ev_t is not None or src_t is not None:
        from ThoughtReferences import bindings, evidence_pair
        b = bindings(meaning)
        if ev_t is not None:
            b['_evidence_pair'] = evidence_pair(meaning)
        if src_t is not None:
            b['_source_evidence'] = tuple(float(x) for x in src_t.detach().tolist())
        meta = dict(meta, bindings=_freeze_metadata(b))
    return {
        "roles": meaning.roles.detach().cpu().clone(),
        "role_mask": meaning.role_mask.detach().to(device="cpu", copy=True),
        **meta,
    }


def _held_checkpoint(records, progress):
    """Row progress as a checkpoint holds it beside the row's records.

    The state's scalars are saved as they are. A context's ``initial`` and
    ``meaning`` are saved as ``{"record": id}`` when the meaning is the one
    a record of the row holds, otherwise as ``{"meaning": value}``; its
    results are saved as record ids."""
    owners, meanings = {}, {}
    for record in records:
        if isinstance(record, ThoughtRecord):
            owners[id(record)] = record.id
            if record.meaning is not None:
                meanings.setdefault(id(record.meaning), record.id)
    def meaning(value):
        if id(value) in meanings:
            return {"record": meanings[id(value)]}
        return {"meaning": _meaning_checkpoint(value)}
    def result(record):
        if id(record) not in owners:
            raise ValueError("held thought result is not a record of its row")
        return owners[id(record)]
    state = progress.state
    if state is not None:
        saved = {name.name: getattr(state, name.name) for name in fields(ThoughtState)
                 if name.name != "contexts"}
        saved["pressure"] = float(saved["pressure"])
        saved["contexts"] = [
            {"initial": meaning(context.initial), "meaning": meaning(context.meaning),
             "results": [result(record) for record in context.results]}
            for context in state.contexts]
        state = saved
    return {
        "state": state,
        "previous": progress.previous,
        "implicit": {key: tuple(float(x) for x in pair)
                     for key, pair in progress.implicit.items()},
    }


def _is_count(value):
    return type(value) is int and value >= 0


def _is_degree(value):
    return type(value) in (int, float) and math.isfinite(value)


def _held_from_checkpoint(saved, records):
    """The row progress ``saved`` describes, its contexts reading the loaded
    ``records``. Checks the saved progress's own shape and types, and that
    each record it names by id is a record of the row; nothing is derived
    from the records' order. Refuses (``ValueError``) anything else."""
    thought = [record for record in records if isinstance(record, ThoughtRecord)]
    by_id = {record.id: record for record in thought}
    if not isinstance(saved, dict) or set(saved) != {"state", "previous", "implicit"}:
        raise ValueError("invalid held thought progress")
    previous = saved["previous"]
    if type(previous) is not int or previous != (thought[-1].id if thought else -1):
        raise ValueError("held thought progress does not end at the row's last record")
    implicit = saved["implicit"]
    if not isinstance(implicit, dict):
        raise ValueError("invalid held pervasion pairs")
    for key, pair in implicit.items():
        if (not isinstance(key, tuple) or not isinstance(pair, (tuple, list))
                or len(pair) != 2 or not all(_is_degree(x) for x in pair)):
            raise ValueError("invalid held pervasion pair")
    implicit = {key: tuple(float(x) for x in pair) for key, pair in implicit.items()}
    raw = saved["state"]
    if raw is None:
        if thought or implicit:
            raise ValueError("held thought progress has no state for its records")
        return ThoughtProgress(None, previous, implicit)
    names = {name.name for name in fields(ThoughtState)}
    if not isinstance(raw, dict) or set(raw) != names:
        raise ValueError("invalid held thought state")
    def record(identifier):
        if type(identifier) is not int or identifier not in by_id:
            raise ValueError("held thought state names a record outside its row")
        return by_id[identifier]
    def meaning(value):
        if not isinstance(value, dict) or len(value) != 1:
            raise ValueError("invalid held thought meaning")
        if "record" in value:
            found = record(value["record"]).meaning
            if found is None:
                raise ValueError("held thought meaning names a record without one")
            return found
        if not isinstance(value.get("meaning"), dict):
            raise ValueError("invalid held thought meaning")
        return ConceptualMeaning(**value["meaning"]).detached()
    def result(identifier):
        found = record(identifier)
        if found.kind != "return":
            raise ValueError("held thought result names a record that is not a return")
        return found
    contexts = raw["contexts"]
    if not isinstance(contexts, list) or not contexts:
        raise ValueError("invalid held thought contexts")
    views = []
    for context in contexts:
        if (not isinstance(context, dict) or set(context) != {"initial", "meaning", "results"}
                or not isinstance(context["results"], list)):
            raise ValueError("invalid held thought context")
        views.append(ThoughtContextView(
            meaning(context["initial"]), meaning(context["meaning"]),
            tuple(result(identifier) for identifier in context["results"])))
    shape = views[0].initial.roles.shape
    if any(view.initial.roles.shape != shape or view.meaning.roles.shape != shape
           for view in views):
        raise ValueError("held thought contexts differ in conceptual width")
    level = len(views) - 1
    budget, spent, pressure = raw["work_budget"], raw["work_spent"], raw["pressure"]
    if not (_is_count(budget) and _is_count(spent) and spent <= budget
            and type(pressure) is float
            and abs(pressure - spent / max(1, budget)) <= 1e-9):
        raise ValueError("invalid held thought work")
    finished, cutoff, drain = raw["finished"], raw["cutoff_depth"], raw["drain_count"]
    if type(finished) is not bool or (finished and level):
        raise ValueError("invalid held thought finish")
    if cutoff is not None and not (_is_count(cutoff) and level <= cutoff <= level + drain):
        raise ValueError("invalid held thought cutoff depth")
    if not _is_count(drain) or drain > (0 if cutoff is None else cutoff + 1):
        raise ValueError("invalid held thought drain count")
    when = raw["focus_when"]
    if when is not None and not (isinstance(when, tuple) and len(when) == 4
                                 and all(type(x) is float and math.isfinite(x) for x in when)):
        raise ValueError("invalid held thought focus address")
    if record(raw["episode"]).kind != "begin":
        raise ValueError("held thought episode does not name its begin record")
    state = ThoughtState(raw["episode"], tuple(views), budget, spent, pressure,
                         finished=finished, cutoff_depth=cutoff, drain_count=drain,
                         focus_when=when)
    return settled(ThoughtProgress(state, previous, implicit))


def _thought_references(value, namespace):
    """Find semantic occurrence references; arbitrary integers are not IDs."""
    if isinstance(value, dict):
        value = tuple(value.values())
    if isinstance(value, (tuple, list)):
        if (
            len(value) == 3
            and value[0] == "thought"
            and value[1] == namespace
            and type(value[2]) is int
        ):
            return {value[2]}
        out = set()
        for child in value:
            out.update(_thought_references(child, namespace))
        return out
    return set()


def _legacy_prefix_pressure(records):
    """Validate the retained compatibility prefix without inferring ordinary levels."""
    pending = 0
    pressure = 0.0
    ordinary = False
    for record in records:
        if isinstance(record, ThoughtRecord):
            if pending:
                raise ValueError("ordinary history overlaps an open legacy interaction")
            ordinary = True
            continue
        if not isinstance(record, LTMSlot) or ordinary:
            raise ValueError("legacy records must precede ordinary thought history")
        if not math.isfinite(float(record.closure_pressure)):
            raise ValueError("legacy closure pressure must be finite")
        if pending and record.closure_pressure < pressure:
            raise ValueError(
                "legacy closure pressure decreased while an input remained open"
            )
        if record.operation is WhatSlotOperation.OPEN:
            pending += 1
        elif record.operation is WhatSlotOperation.CLOSE:
            if not pending:
                raise ValueError("legacy return underflow: no open input")
            pending -= 1
        pressure = float(record.closure_pressure) if pending else 0.0
    return pressure


class LevelledThoughtHistory:
    """Methods on the existing interaction owner; `_what_slots` owns all records."""

    def _thought_row(self, b):
        if type(b) is not int or not 0 <= b < self.batch:
            raise IndexError("thought row is outside the current batch")
        return b

    def thought_history(self, b=0):
        return [
            record
            for record in self._what_slots[self._thought_row(b)]
            if isinstance(record, ThoughtRecord)
        ]

    def thought_window(self, b=0, limit=4):
        """At most ``limit`` recent owned slots, without a full-history scan."""
        if type(limit) is not int or limit < 0:
            raise ValueError("thought window requires a non-negative bound")
        slots = self._what_slots[self._thought_row(b)]
        from itertools import islice
        window = tuple(islice(reversed(slots), limit))
        return tuple(record for record in reversed(window)
                     if isinstance(record, ThoughtRecord))

    def retrieved_frames(self, b=0, limit=32):
        """Only the still-resident recalled slots enter this view."""
        from ThoughtChunks import recalled
        stm = getattr(self, '_thought_stm', None)
        return () if stm is None else recalled(stm, b)[-limit:]

    def thought_state(self, b=0):
        """The current episode's state, as the row holds it."""
        return self._thought_held[self._thought_row(b)].state

    def _held_after_detach(self, b, pairs):
        """Row ``b``'s held progress with each record of ``pairs`` (``(old,
        new)``) replaced by its new record: its meanings and its results."""
        progress = self._thought_held[b]
        state = progress.state
        if state is None or not pairs:
            return progress
        records = {id(old): new for old, new in pairs}
        meanings = {id(old.meaning): new.meaning for old, new in pairs if old.meaning is not None}
        def meaning(value):
            return meanings.get(id(value), value)
        contexts = tuple(
            replace(context, initial=meaning(context.initial), meaning=meaning(context.meaning),
                    results=tuple(records.get(id(record), record) for record in context.results))
            for context in state.contexts)
        return replace(progress, state=replace(state, contexts=contexts))

    def retained_ltm_occurrences(self, namespace):
        """Derive LTM roots from retained ordinary thought records.

        This walks the existing chronological owner at the moment retention is
        requested; it does not allocate a reference-count table or inspect
        content tensors.  Roles, bindings, scopes and recorded sources may all
        name durable LTM occurrences.  Finished records remain roots while
        their history remains retained.
        """
        if not isinstance(namespace, str):
            raise TypeError("LTM occurrence namespace must be a string")
        found, pending = set(), []
        for row in range(self.batch):
            for record in self.thought_history(b=row):
                pending.append(record.sources)
                pending.append(record.result)
                if record.meaning is not None:
                    pending.append(record.meaning.metadata())
        while pending:
            value = pending.pop()
            if isinstance(value, ThoughtResult):
                pending.append(value.evidence)
                continue
            if isinstance(value, ConceptualMeaning):
                pending.append(value.metadata())
                continue
            if isinstance(value, Mapping):
                pending.extend(value.values())
                continue
            if not isinstance(value, (tuple, list)):
                continue
            if (len(value) == 3 and value[0] == "ltm"
                    and value[1] == namespace
                    and type(value[2]) is int and value[2] >= 0):
                found.add(tuple(value))
                continue
            pending.extend(value)
        return tuple(sorted(found))

    def thought_reference(self, record, b=0):
        if not isinstance(record, ThoughtRecord) or not any(
            record is item for item in self.thought_history(b=b)
        ):
            raise ValueError(
                "thought reference requires an occurrence owned by this row"
            )
        return ("thought", self._thought_namespace, record.id + 1)

    def resolve_thought(self, reference, *, b=0, max_records=1024, work=None):
        if (
            not isinstance(reference, tuple)
            or len(reference) != 3
            or reference[:2] != ("thought", self._thought_namespace)
            or type(reference[2]) is not int
            or reference[2] in (-1, 0)
        ):
            raise ValueError("thought occurrence reference is unavailable")
        if type(max_records) is not int or max_records < 0:
            raise ValueError("thought read limit must be a non-negative integer")
        records = self._what_slots[self._thought_row(b)]
        iterator = iter(records)
        for index in range(min(len(records), max_records)):
            if work is not None:
                work.require("record")
            record = next(iterator)
            if isinstance(record, ThoughtRecord) and record.id + 1 == reference[2]:
                if record.meaning is None:
                    raise ValueError("transition occurrence has no grammatical content")
                return record.meaning, index + 1
        raise ValueError(
            "thought occurrence is unavailable within this row and read limit"
        )

    def _retain_thought_history(self, records, reserve=0):
        """Evict only whole closed prefixes with no retained semantic dependents."""
        records = list(records)
        while len(records) + reserve > self.capacity:
            cut = None
            if isinstance(records[0], LTMSlot):
                level = 0
                for index, record in enumerate(records):
                    if not isinstance(record, LTMSlot):
                        break
                    level += int(record.operation is WhatSlotOperation.OPEN)
                    level -= int(record.operation is WhatSlotOperation.CLOSE)
                    if level == 0:
                        cut = index + 1
                        break
            else:
                for index, record in enumerate(records):
                    if isinstance(record, ThoughtRecord) and record.kind == "finish":
                        cut = index + 1
                        break
            if cut is None:
                raise OverflowError(
                    "thought capacity cannot evict active contexts or their drain reserve"
                )
            removed = {
                record.id + 1
                for record in records[:cut]
                if isinstance(record, ThoughtRecord)
            }
            needed = set()
            for record in records[cut:]:
                if isinstance(record, ThoughtRecord):
                    needed.update(
                        _thought_references(record.sources, self._thought_namespace)
                    )
                    if record.meaning is not None:
                        needed.update(
                            _thought_references(
                                record.meaning.metadata(), self._thought_namespace
                            )
                        )
            if removed & needed:
                raise OverflowError(
                    "thought capacity cannot evict referenced semantic occurrences"
                )
            del records[:cut]
        return records

    def _store_thought_events(self, events, *, b, reserve=0):
        current = list(self._what_slots[b])
        live = self.detach_mode == "episode" and b in self._episode_live
        progress = self._thought_held[b]
        active = progress.state
        when = events[0].address or (active.focus_when if active is not None else None)
        addressed = [record._copy_with(address=record.address or when) for record in events]
        stored = [record.snapshot(detach=not live) for record in addressed]
        # Each record advances the row's progress; validation precedes every
        # owner mutation.
        for record in stored:
            progress = advance(progress, record)
        settled(progress)
        candidate = self._retain_thought_history(current + stored, reserve)
        # Eviction takes whole closed prefixes. Only when it takes every
        # record is there no episode left to hold.
        self._thought_held[b] = progress if candidate else ThoughtProgress()
        self._what_slots[b] = collections.deque(candidate)
        self._thought_next_id += len(stored)
        if live:
            self._episode_live[b].extend(stored)
        return stored[0]

    def begin_thought_episode(self, meaning, *, b=0, work_budget=32, opened_by_chooser=False, point=False):
        b = self._thought_row(b)
        state = self.thought_state(b=b)
        if state is not None and not state.finished:
            raise RuntimeError("a thought episode is already active")
        if b in self._episode_live:
            raise RuntimeError(
                "end the previous episode credit before starting another episode"
            )
        if self.open_what_slots(b=b):
            raise RuntimeError(
                "legacy unanswered interactions must close before ordinary thought execution"
            )
        if type(work_budget) is not int or work_budget < 0:
            raise ValueError("thought work budget must be a non-negative integer")
        identifier = self._thought_next_id
        from ThoughtChunks import begin
        record = ThoughtRecord(
            identifier, identifier, "begin", 0, meaning, budget=work_budget,
            opened_by_chooser=opened_by_chooser
        )
        events = [record]
        if work_budget == 0:
            events.append(
                ThoughtRecord(
                    identifier + 1,
                    identifier,
                    "cutoff",
                    0,
                    forced=True,
                    reason="work_budget",
                )
            )
        # Reserve a cutoff and the one root finish, or just the pending finish.
        reserve = 1 if work_budget == 0 else 2
        self._retain_thought_history(list(self._what_slots[b]) + events, reserve)
        when = begin(self, meaning, b, point=point)
        events[0] = events[0]._copy_with(address=when)
        self._episode_live[b] = []
        try:
            return self._store_thought_events(events, b=b, reserve=reserve)
        except Exception:
            self._episode_live.pop(b, None)
            raise

    def _thought_event(
        self,
        kind,
        meaning=None,
        *,
        b=0,
        operation="",
        work=1,
        support_true=0.0,
        support_false=0.0,
        evidence_kind="unverified",
        sources=(),
        reason="",
        result=None,
    ):
        b = self._thought_row(b)
        state = self.thought_state(b=b)
        if state is None or state.finished:
            raise RuntimeError("thought episode is absent or finished")
        if (
            meaning is not None
            and isinstance(meaning, ConceptualMeaning)
            and meaning.roles.shape != state.contexts[0].initial.roles.shape
        ):
            raise ValueError("thought meaning changed the episode conceptual width")
        if kind == "return" and state.level == 0:
            raise ValueError("thought return underflow at root level")
        if kind == "finish" and state.level != 0:
            raise ValueError("only root level can finish a thought episode")
        if state.forced and kind not in ("return", "finish"):
            raise RuntimeError("budget cutoff permits only return and finish")
        if type(work) is not int or work < 1:
            raise ValueError("ordinary thought work must be a positive integer")
        cost = 0 if state.forced or kind == "cutoff" else work
        if cost > state.work_remaining:
            raise RuntimeError(
                "selected work exceeds the remaining shared thought budget"
            )
        level = state.level + (kind == "descend") - (kind == "return")
        spent = state.work_spent + cost
        pressure = spent / max(1, state.work_budget)
        delta = 0.0
        if (
            meaning is not None
            and state.contexts[-1].meaning.roles.shape == meaning.roles.shape
        ):
            delta = (
                (meaning.roles.detach() - state.contexts[-1].meaning.roles.detach())
                .square()
                .mean()
                .sqrt()
            )
        # A checked result is hard-boundary evidence even while the ordinary
        # episode keeps its selected grammatical meanings live for one
        # optimizer step.  Preserve an owned snapshot here rather than letting
        # a history record alias the controller's transient return object.
        if result is not None:
            if not isinstance(result, ThoughtResult):
                raise TypeError("thought result requires a checked ThoughtResult")
            result = result.detached()
        record = ThoughtRecord(
            self._thought_next_id,
            state.episode,
            kind,
            level,
            meaning,
            operation=operation,
            cost=cost,
            pressure=pressure,
            forced=state.forced or kind == "cutoff",
            support_true=support_true,
            support_false=support_false,
            evidence_kind=evidence_kind,
            sources=sources,
            reason=reason,
            semantic_delta=delta,
            result=result,
        )
        events = [record]
        forced = state.forced or kind == "cutoff"
        if spent == state.work_budget and not forced and kind != "finish":
            events.append(
                ThoughtRecord(
                    record.id + 1,
                    state.episode,
                    "cutoff",
                    level,
                    pressure=pressure,
                    forced=True,
                    reason="work_budget",
                )
            )
            forced = True
        # Room for one cutoff if needed, all LIFO returns and one root finish.
        reserve = 0 if kind == "finish" else level + 1 + (not forced)
        return self._store_thought_events(events, b=b, reserve=reserve)

    def commit_thought(self, meaning, *, operation="refine", **kwargs):
        return self._thought_event("thought", meaning, operation=operation, **kwargs)

    def descend_thought(self, meaning, **kwargs):
        return self._thought_event("descend", meaning, operation="descend", **kwargs)

    def return_thought(self, meaning=None, **kwargs):
        return self._thought_event("return", meaning, operation="return", **kwargs)

    def finish_thought(self, meaning=None, **kwargs):
        return self._thought_event("finish", meaning, operation="finish", **kwargs)

    def cutoff_thought(self, *, reason="work_budget", **kwargs):
        return self._thought_event(
            "cutoff", operation="cutoff", reason=reason, **kwargs
        )

    def thought_extras(self):
        """Detached versioned snapshot: each row's records in ``rows`` and,
        at the same index of ``held``, the progress the row holds after
        them (:func:`_held_checkpoint`)."""
        by_dev = {}
        for row in self._what_slots:
            for record in row:
                if isinstance(record, LTMSlot):
                    continue
                for fname in ("semantic_delta", "support_true", "support_false"):
                    raw = object.__getattribute__(record, fname)
                    if torch.is_tensor(raw):
                        by_dev.setdefault(raw.device, []).append((record, fname, raw))
        for dev, items in by_dev.items():
            if dev.type != "cpu" and len(items) > 1:
                vals = torch.stack([t.detach().float() for _, _, t in items]).tolist()
                for (record, fname, _), val in zip(items, vals):
                    object.__setattr__(record, fname, float(val))
        rows = []
        for row in self._what_slots:
            _legacy_prefix_pressure(row)
            values = []
            for record in row:
                if isinstance(record, LTMSlot):
                    values.append(
                        {
                            "legacy": replace(
                                record,
                                input=self._detach_what_value(record.input),
                                output=self._detach_what_value(record.output),
                                question=self._detach_what_value(record.question),
                                grammar_trace=self._detach_what_value(
                                    record.grammar_trace
                                ),
                            )
                        }
                    )
                    continue
                value = dict(record.__dict__)
                value["semantic_delta"] = float(record.semantic_delta)
                value["support_true"] = float(record.support_true)
                value["support_false"] = float(record.support_false)
                meaning = value.pop("meaning")
                result = value.pop("result")
                value["meaning"] = (
                    None if meaning is None else _meaning_checkpoint(meaning)
                )
                value["result"] = (
                    None if result is None else result.checkpoint()
                )
                values.append(value)
            rows.append(values)
        held = [_held_checkpoint(row, progress)
                for row, progress in zip(self._what_slots, self._thought_held)]
        return {
            "version": 7,
            "namespace": self._thought_namespace,
            "next_id": self._thought_next_id,
            "batch": self.batch,
            "rows": rows,
            "held": held,
        }

    def load_thought_extras(self, extras):
        """Validate every row before restoring history; each row's progress
        is the saved progress beside its records."""
        if not isinstance(extras, dict) or extras.get("version") != 7:
            raise ValueError("unsupported thought history checkpoint")
        rows = extras.get("rows")
        saved_held = extras.get("held")
        batch = extras.get("batch")
        if (
            type(batch) is not int
            or batch < 1
            or not isinstance(rows, list)
            or len(rows) != batch
            or not isinstance(saved_held, list)
            or len(saved_held) != batch
        ):
            raise ValueError("invalid thought history rows")
        namespace = extras.get('namespace')
        if namespace != self._thought_namespace:
            raise ValueError('invalid thought address format')
        counter = extras.get("next_id")
        if type(counter) is not int or counter < 0:
            raise ValueError("invalid thought occurrence counter")
        candidate = []
        held = []
        legacy_pressure = []
        identifiers = set()
        for row, saved in zip(rows, saved_held):
            records = []
            for raw in row:
                value = dict(raw)
                if set(value) == {"legacy"}:
                    if not isinstance(value["legacy"], LTMSlot):
                        raise ValueError("invalid legacy thought checkpoint prefix")
                    legacy = value["legacy"]
                    records.append(
                        replace(
                            legacy,
                            input=self._detach_what_value(legacy.input),
                            output=self._detach_what_value(legacy.output),
                            question=self._detach_what_value(legacy.question),
                            grammar_trace=self._detach_what_value(legacy.grammar_trace),
                        )
                    )
                    continue
                meaning = value.pop("meaning")
                if meaning is not None:
                    meaning = ConceptualMeaning(**meaning).detached()
                raw_result = value.pop("result", None)
                if raw_result is not None:
                    result = ThoughtResult.from_checkpoint(raw_result)
                else:
                    result = None
                record = ThoughtRecord(meaning=meaning, result=result, **value)
                if record.id in identifiers or record.id >= counter:
                    raise ValueError("invalid or reused thought occurrence identity")
                identifiers.add(record.id)
                records.append(record)
            legacy_pressure.append(_legacy_prefix_pressure(records))
            # The row's progress is the saved one, its contexts reading the
            # loaded records; every check precedes any owner mutation.
            progress = _held_from_checkpoint(saved, records)
            state = progress.state
            reserve = (
                0
                if state is None or state.finished
                else state.level + 1 + (not state.forced)
            )
            if len(records) + reserve > self.capacity:
                raise OverflowError(
                    "thought checkpoint exceeds capacity including active drain reserve"
                )
            candidate.append(collections.deque(records))
            held.append(progress)
        self.batch = batch
        self._what_slots = candidate
        self._what_closure_pressure = legacy_pressure
        self._thought_held = held
        self._episode_live = {
            b: []
            for b, progress in enumerate(held)
            if progress.state is not None and not progress.state.finished
        }
        self._thought_namespace = namespace
        self._thought_next_id = counter
