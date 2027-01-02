"""Read native sentence trees without retaining any effect of the probe."""

from ReadingIndex import steps as recorded_steps
from contextlib import contextmanager, nullcontext
from pathlib import Path
import json
import re
import resource
import sys
import time

import torch


SPEED_PROBE_SENTENCES = (
    'the cat sat.',
    'the dog ran.',
    'a red ball.',
    'one plus one is two.',
)

DEFAULT_CURRICULUM_MANIFEST = Path(__file__).resolve().parents[1] / 'data/corpus/assembly-01/manifest.json'
SUSTAINED_SPEED_SECONDS = 600.0


def _model_device(model):
    for tensor in model.parameters():
        return tensor.device
    for tensor in model.buffers():
        return tensor.device
    return torch.device('cpu')


def _sync_device(model):
    device = _model_device(model)
    if device.type == 'mps' and torch.backends.mps.is_available():
        torch.mps.synchronize()
    elif device.type == 'cuda' and torch.cuda.is_available():
        torch.cuda.synchronize(device)


def format_speed(speed):
    if not speed or not speed.get('sentences'):
        return 'unavailable'
    if speed.get('unique_sentences') is not None:
        stages = (f"stages {speed['first_stage']}..{speed['last_stage']}"
                  if speed.get('first_stage') is not None else 'stages none')
        return (f"{speed['sentences_per_second']:.2f} sentences/s "
                f"({speed['sentences']} unique sentences in {speed['seconds']:.2f}s, "
                f"{stages}, {int(speed.get('repeated', 0))} repeats)")
    return f"{speed['sentences_per_second']:.2f} sentences/s ({speed['sentences']} sentences in {speed['seconds']:.2f}s)"


def _stage_for_age(min_age):
    if min_age is None or float(min_age) < 1.25:
        return 15
    age = float(min_age)
    if age < 3.0:
        return max(15, int(round(age * 12.0)))
    return 100


def curriculum_speed_sentences(manifest_path=None, *, min_age=None, min_stage=None,
                               max_stage=105, split='train', limit=None, max_bytes=None):
    """Stream unique age-appropriate curriculum sentences in chronological order."""
    path = DEFAULT_CURRICULUM_MANIFEST if manifest_path is None else Path(manifest_path)
    manifest = json.loads(path.read_text())
    start_stage = _stage_for_age(min_age) if min_stage is None else int(min_stage)
    seen = set()
    emitted = 0
    for shard in manifest.get('shards', ()):
        name = Path(shard['path']).name
        match = re.search(r'stage-(\d+)\.jsonl$', name)
        if match:
            shard_stage = int(match.group(1))
            if shard_stage < start_stage or (max_stage is not None and shard_stage > int(max_stage)):
                continue
        shard_path = path.parent / shard['path']
        with shard_path.open() as source:
            for line in source:
                row = json.loads(line)
                if split is not None and row.get('split') != split:
                    continue
                stage = int(row['stage'])
                if stage < start_stage or (max_stage is not None and stage > int(max_stage)):
                    continue
                text = str(row.get('text', '')).strip()
                if not text:
                    continue
                if max_bytes is not None and len(text.encode('utf-8')) > int(max_bytes):
                    continue
                if text in seen:
                    continue
                seen.add(text)
                yield stage, text
                emitted += 1
                if limit is not None and emitted >= int(limit):
                    return


def _rss_bytes():
    rss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return rss if sys.platform == 'darwin' else rss * 1024


def measure_sustained_speed(model, *, duration_seconds=SUSTAINED_SPEED_SECONDS, warmup=1,
                            manifest_path=None, min_age=None, min_stage=None, max_stage=105,
                            split='train', max_sentences=None, progress_every=None, preserve=True):
    """Measure non-mutating throughput over unique age-appropriate curriculum sentences."""
    if float(duration_seconds) < 0:
        raise ValueError('duration_seconds must be non-negative')
    if int(warmup) < 0:
        raise ValueError('warmup must be non-negative')
    from Spaces import SentenceTooLong
    warmup_count = int(warmup)
    target_seconds = float(duration_seconds)
    start_stage = _stage_for_age(min_age) if min_stage is None else int(min_stage)
    input_shape = getattr(getattr(model, 'inputSpace', None), 'inputShape', None)
    max_bytes = int(input_shape[0]) if input_shape and int(input_shape[0]) > 0 else None
    stream = curriculum_speed_sentences(
        manifest_path, min_age=min_age, min_stage=start_stage, max_stage=max_stage,
        split=split, max_bytes=max_bytes)
    device = str(_model_device(model))
    stages_visited = set()
    first_stage = None
    last_stage = None
    skipped_too_long = 0
    exhausted = False
    count = 0
    warmup_done = 0

    def _step_sentence(text):
        model.understand(model.inputSpace.prepInput([text]))
        model.End()
        model.flush_word_buffers()
        model.dispatch_soft_reset()
        model.post_tick_compact()

    ctx = preserved(model) if preserve else nullcontext()
    with ctx:
        t_warm0 = time.perf_counter()
        while warmup_done < warmup_count:
            try:
                _, text = next(stream)
            except StopIteration:
                exhausted = True
                break
            try:
                _step_sentence(text)
                warmup_done += 1
            except SentenceTooLong:
                skipped_too_long += 1
        _sync_device(model)
        warmup_seconds = time.perf_counter() - t_warm0
        t0 = time.perf_counter()
        next_progress = float(progress_every) if progress_every and float(progress_every) > 0 else None
        while not exhausted:
            if max_sentences is not None and count >= int(max_sentences):
                break
            if count > 0 and (time.perf_counter() - t0) >= target_seconds:
                break
            try:
                stage, text = next(stream)
            except StopIteration:
                exhausted = True
                break
            try:
                _step_sentence(text)
            except SentenceTooLong:
                skipped_too_long += 1
                continue
            count += 1
            stages_visited.add(stage)
            if first_stage is None:
                first_stage = stage
            last_stage = stage
            now = time.perf_counter() - t0
            if next_progress is not None and now >= next_progress:
                print(
                    f"[sustained_speed] {count} unique sentences in {now:.1f}s "
                    f"({count / max(now, 1e-9):.2f} sent/s, stage {stage})",
                    flush=True,
                )
                while next_progress <= now:
                    next_progress += float(progress_every)
            if target_seconds <= 0 or now >= target_seconds:
                break
        _sync_device(model)
        elapsed = max(time.perf_counter() - t0, 1e-9)

    result = dict(
        sentences=count,
        unique_sentences=count,
        repeated=0,
        seconds=elapsed if count else 0.0,
        sentences_per_second=(count / elapsed) if count else 0.0,
        duration_target_seconds=target_seconds,
        warmup=warmup_done,
        warmup_seconds=warmup_seconds,
        min_age=min_age,
        min_stage=start_stage,
        max_stage=max_stage,
        first_stage=first_stage,
        last_stage=last_stage,
        stages_visited=sorted(stages_visited),
        skipped_too_long=skipped_too_long,
        exhausted=exhausted,
        device=device,
        peak_rss_bytes=_rss_bytes(),
    )
    if device.startswith('mps') and torch.backends.mps.is_available():
        result['mps_alloc_bytes'] = int(torch.mps.current_allocated_memory())
    return result


def measure_speed(model, sentences=None, *, warmup=1):
    """Measure non-mutating sentence throughput via ``model.understand`` under ``preserved(model)``."""
    sentences = tuple(SPEED_PROBE_SENTENCES if sentences is None else sentences)
    warmup_count = max(0, int(warmup))
    device = str(_model_device(model))
    if not sentences:
        return dict(sentences=0, seconds=0.0, sentences_per_second=0.0, warmup=warmup_count, device=device)

    def _step_sentence(text):
        model.understand(model.inputSpace.prepInput([text]))
        model.End()
        model.flush_word_buffers()
        model.dispatch_soft_reset()
        model.post_tick_compact()

    with preserved(model):
        for index in range(warmup_count):
            _step_sentence(sentences[index % len(sentences)])
        _sync_device(model)
        t0 = time.perf_counter()
        for text in sentences:
            _step_sentence(text)
        _sync_device(model)
        elapsed = max(time.perf_counter() - t0, 1e-9)
    return dict(
        sentences=len(sentences),
        seconds=elapsed,
        sentences_per_second=len(sentences) / elapsed,
        warmup=warmup_count,
        device=device,
    )


class _State:
    """An in-process evaluation transaction, including non-checkpoint scratch.

    Checkpoint loading cannot restore live graph identities or an open MTM
    frame. Retain the original objects and containers and restore their data
    instead. Only objects reachable from the model are visited; modules,
    functions and classes are not traversed into process globals.
    """
    def __init__(self, model):
        import random
        import types
        import weakref
        from collections import deque
        from Layers import _RadixNode
        import numpy as np
        self.random = random.getstate(), np.random.get_state(), torch.random.get_rng_state()
        self.cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None
        from Models import _mps_rng_state_or_none
        self.mps = _mps_rng_state_or_none()
        from MemoryActivity import snapshot
        self.activity = snapshot()
        self.saved, seen = [], set()

        def visit(value):
            if id(value) in seen:
                return
            seen.add(id(value))
            if torch.is_tensor(value):
                if value._base is not None:
                    visit(value._base)
                self.saved.append(('tensor', value, value.detach().clone()))
            elif isinstance(value, _RadixNode):
                # Radix nodes are slotted. Restoring just the trie's count
                # leaves the previous presentation's terminals in its tree.
                self.saved.append(('radix_node', value, (value.prefix, value.percept_id, value.children)))
                visit(value.children)
            elif isinstance(value, np.ndarray):
                self.saved.append(('array', value, value.copy()))
            elif isinstance(value, torch.Generator):
                self.saved.append(('generator', value, value.get_state()))
            elif isinstance(value, weakref.ReferenceType):
                visit(value())
            elif isinstance(value, dict):
                self.saved.append(('dict', value, dict(value)))
                for item in tuple(value.values()):
                    visit(item)
            elif isinstance(value, (list, deque, set)):
                self.saved.append(('sequence', value, tuple(value)))
                for item in value:
                    visit(item)
            elif isinstance(value, (tuple, frozenset, types.MappingProxyType)):
                for item in value.values() if isinstance(value, types.MappingProxyType) else value:
                    visit(item)
            elif (hasattr(value, '__dict__') and not isinstance(value,
                    (type, types.ModuleType, types.FunctionType, types.MethodType))):
                # Library modules are owned through their Module dictionaries;
                # Child optimizers own the moments that move when STM/MTM
                # reallocates a parameter during a probe.
                module = type(value).__module__
                if isinstance(value, (torch.nn.Module, torch.optim.Optimizer)) or module.split('.')[0] in (
                        'types', 'collections') or (Path(__file__).parent / (module.split('.')[-1]+'.py')).is_file():
                    self.saved.append(('object', value, dict(vars(value))))
                    for item in tuple(vars(value).values()):
                        visit(item)
        visit(model)

    @torch.no_grad()
    def restore(self):
        import random
        import numpy as np
        # A probe touches a small fraction of the snapshot. Comparing each
        # unchanged MPS tensor with torch.equal would wait for the driver
        # thousands of times. Read one equality vector, then recheck changes
        # in restoration order (a base copy can also restore its views).
        checks = [(id(t), (t == v).all()) for kind, t, v in self.saved
                  if kind == 'tensor' and t.device.type == 'mps' and t.device == v.device
                  and t.shape == v.shape and t.layout == v.layout == torch.strided
                  and t.dtype == v.dtype and not t.is_complex()]
        unchanged = set()
        if checks:
            keys, flags = zip(*checks)
            unchanged = {k for k, same in zip(keys, torch.stack(flags).tolist()) if same}
        for kind, target, value in self.saved:
            if kind == 'tensor':
                if id(target) in unchanged:
                    continue
                same = target.shape == value.shape and target.layout == value.layout
                if same and target.layout == torch.strided:
                    same = torch.equal(target, value)
                elif same and target.layout == torch.sparse_coo:
                    a, b = target.coalesce(), value.coalesce()
                    same = torch.equal(a.indices(), b.indices()) and torch.equal(a.values(), b.values())
                else:
                    same = False
                if not same:
                    if target.shape == value.shape and target.layout == value.layout:
                        target.copy_(value)
                    else:
                        target.data = value.clone()
            elif kind == 'radix_node':
                target.prefix, target.percept_id, target.children = value
            elif kind == 'array':
                target[...] = value
            elif kind == 'generator':
                target.set_state(value)
            elif kind == 'object':
                vars(target).clear()
                vars(target).update(value)
            elif kind == 'dict':
                from ReferenceLedger import _LedgerTable
                if isinstance(target, _LedgerTable):
                    target.restore_payload(value)
                else:
                    target.clear()
                    target.update(value)
            elif kind == 'sequence':
                target.clear()
                (target.update if isinstance(target, set) else target.extend)(value)
        random.setstate(self.random[0])
        np.random.set_state(self.random[1])
        torch.random.set_rng_state(self.random[2])
        if self.cuda is not None:
            torch.cuda.set_rng_state_all(self.cuda)
        if self.mps is not None:
            torch.mps.set_rng_state(self.mps)
        from MemoryActivity import restore
        restore(self.activity)


@contextmanager
def preserved(model, state=None):
    """Ordinary reads, with all their model-owned effects rolled back."""
    if state is None:
        state = _State(model)
    try:
        model.eval()
        with torch.no_grad():
            yield
    finally:
        state.restore()
        # The probe's objects, displaced by the restore, are held in cycles
        # the collector reaches by object count, not by bytes: free them
        # (and the snapshot) before another probe takes its own.
        import gc
        del state
        gc.collect()


def reading_forest(language, program, positions):
    """Read actual journal structure, preserving source places and bind choices.

    A sentence read after others may fold roots they left in the tree: an
    operand this sentence did not read is shown as ``['context']``."""
    if program is None:
        return []
    stack = []

    def held(count):
        while len(stack) < count:
            stack.insert(0, ['context'])

    for action, (kind, local, word) in enumerate(recorded_steps(program)):
        if kind < 0:
            break
        if kind == 0:
            stack.append(int(positions[word]))
        elif kind == 3:
            held(2)
            stack[-2:] = reversed(stack[-2:])
        elif kind in (1, 2):
            rules = language._compose_binary_rules if kind == 1 else language._compose_unary_rules
            rule = rules[local]
            name = getattr(rule, 'surface_name', None) or rule.method_name
            if kind == 1 and rule.method_name == 'bind':
                opened = program.operation_refs is not None and int(program.operation_refs[action, 1]) == 0
                held(1)
                stack[-1] = ['bind.open' if opened else 'bind', stack[-1]]
            elif kind == 1:
                held(2)
                right, left = stack.pop(), stack.pop()
                stack.append([name, left, right])
            else:
                held(1 + max(0, word))
                position = len(stack)-1-max(0, word)
                stack[position] = [name, stack[position]]
        else:
            raise ValueError('unknown native reading action')
    return stack


def named_tree(tree, words, forms=None):
    """Compact successive unary uses without losing their count or opening."""
    if isinstance(tree, int):
        label = next((word['form'] for word in words if word['position'] == tree), None)
        if label is None and forms is not None and 0 <= tree < len(forms):
            label = forms[tree]
        if label is None:
            raise StopIteration(tree)
        return dict(position=tree, word=label)
    name, *children = tree
    count = 1
    while len(children) == 1 and isinstance(children[0], list) and children[0][0] == name:
        count += 1
        children = children[0][1:]
    return dict(operator=name, count=count, open=name == 'bind.open',
                children=[named_tree(child, words, forms=forms) for child in children])


def tree_text(tree):
    if 'position' in tree:
        return tree['word']
    name = tree['operator'] + (f" x{tree['count']}" if tree['count'] > 1 else '')
    return name+'('+', '.join(map(tree_text, tree['children']))+')'


@contextmanager
def _native_word_fields(model):
    """Attribute the field attention actually reads, without reading it again.

    These are the native input lanes at each word's extent, before any walk
    reduction. Retain all positive maximum contributors, including ties;
    the complete per-concept pairs distinguish shared from separate sources.
    """
    import ModelAttention
    observations = []
    original = ModelAttention.native_word_poles

    def observed(current, spans, forms, known):
        if current is not model:
            return original(current, spans, forms, known)
        owner = model._concept_owner()
        read = owner.cs_read_bank
        had_override = 'cs_read_bank' in vars(owner)
        override = vars(owner).get('cs_read_bank')
        captured = []

        def field_read(*args, **kwargs):
            field = read(*args, **kwargs)
            captured.append((field.detach().cpu().clone(),
                owner._cs_field_concept_ids[:field.shape[0]].detach().cpu().clone()))
            return field

        owner.cs_read_bank = field_read
        try:
            poles = original(current, spans, forms, known)
        finally:
            if had_override:
                owner.cs_read_bank = override
            else:
                del owner.cs_read_bank
        # Attention hands over the read words' concept IDs; a text caller, forms.
        forms = forms.tolist() if torch.is_tensor(forms) else forms
        readings = [[None for _ in row] for row in forms]
        if captured:
            field, ids = captured[-1]
            for batch, row in enumerate(forms):
                native = ids if ids.ndim == 1 else ids[:, batch]
                for position, form in enumerate(row[:field.shape[2]]):
                    if not bool(known[batch, position]):
                        continue
                    word = form if isinstance(form, int) else owner.interpret.word_for_form(form)
                    concepts = []
                    for concept in (() if word is None else
                                    dict.fromkeys((word, *owner.definitions.objects(word)))):
                        selected = native == concept
                        pair = (field[selected, batch, position].amax(0) if bool(selected.any())
                                else field.new_zeros(2))
                        concepts.append(dict(concept=concept, row=owner._concept_row_of(concept),
                            role='word' if concept == word else 'object', evidence=pair.tolist()))
                    lanes = {}
                    for lane, name in enumerate(('for', 'against')):
                        value = float(poles[batch, position, lane])
                        lanes[name] = dict(value=value, sources=[
                            {key: entry[key] for key in ('concept', 'row', 'role')}
                            for entry in concepts if value > 0 and entry['evidence'][lane] == value])
                    readings[batch][position] = dict(span=spans[batch, position].tolist(),
                        concepts=concepts, lanes=lanes)
        observations.append(readings)
        return poles

    ModelAttention.native_word_poles = observed
    try:
        yield observations
    finally:
        ModelAttention.native_word_poles = original


@contextmanager
def _attention_trace(model):
    """Observe each look's request and what it returned, without choosing
    or replaying an act."""
    from SentenceAttends import Attends
    walks = []
    run = Attends.run

    def observed_run(path, *args, **kwargs):
        if path.model is not model:
            return run(path, *args, **kwargs)
        state = path.walk
        item = dict(requests=[], limit=state.limit.tolist(), spans=state.spans.tolist())
        result = run(path, *args, **kwargs)
        # Both supplied and free requests are in the kept walk. A module
        # hook misses supplied requests and can count speculative calls.
        item['requests'] = [(d['request'][..., 0] > 0).nonzero().tolist()
                            for d in path.decisions if 'request' in d]
        item.update(actions=result.actions.tolist(), accepted=result.accepted.tolist(),
                    descended=result.descended.tolist(), looks=result.looks.tolist(), turns=[
                        dict(extent=field['extent'].tolist(), active=field['active'].tolist(),
                             surprise=None if field['surprise'] is None else field['surprise'].tolist(),
                             word=decision['index'].tolist(), pushed=decision['word'].tolist())
                        for field,decision in zip(path.fields[1:],path.decisions)])
        walks.append(item)
        return result

    Attends.run = observed_run
    try:
        yield walks
    finally:
        Attends.run = run


def _references(meaning):
    if meaning is None:
        return None
    from ThoughtReferences import open_slots
    return dict(references=list(meaning.role_refs), open_references=list(open_slots(meaning)),
                children=[_references(child) for child in meaning.constituents])


def read_sentence(model, text, *, scalar=None, context=(), answer=False, trace=False):
    """Read one sentence, optionally in temporary discourse, and restore it all.

    The caller supplies text (and a felt value), never a slot, meaning, tree
    or answer reference. Expected probe trees are compared only after this
    function has returned.
    """
    from contextlib import nullcontext
    from util import parse
    with preserved(model):
        context_meanings, context_subjects = [], []
        for prior in context:
            earlier = model.understand(model.inputSpace.prepInput([prior]))
            context_meanings.extend(_references(field.meaning) for field in earlier.sentence_states if field is not None)
            # The proposed context frame puts its name at source place zero.
            # Read that name's actual denotation, not the shared verb's ref.
            form = next((form.strip() for form, _ in parse(prior, lex='words') if form.strip()), None)
            interpret = model._concept_owner().interpret
            word = None if form is None else interpret.word_for_form(form)
            context_subjects.extend(('sym', obj) for obj in (() if word is None else interpret.denotations(word)))
            model.End()
        owner = model._concept_owner()
        # The same native lexical splitter supplies the pre-read lookup.
        before = {form.strip(): owner.interpret.word_for_form(form.strip())
                  for form, _ in parse(text, lex='words') if form.strip()}
        records = []
        original = model._sentence_observation
        def observed(*args, **kwargs):
            result = original(*args, **kwargs)
            if kwargs.get('admit'):
                record = model._trial_understanding(*args[:3])
                records[:] = [(reading_forest(model.attention.control, program,
                    model._sentence_leaf_positions(record, row).tolist()),
                    _references(result['meanings'][row]))
                    for row, program in enumerate(result['entries'])]
            return result
        model._sentence_observation = observed
        with (_native_word_fields(model) as native_fields,
              _attention_trace(model) if trace else nullcontext([]) as walks):
            source = text if scalar is None else dict(text=text, scalar=scalar)
            understood = model.understand(model.inputSpace.prepInput([source]))
            forms = getattr(model, '_attention_forms', None)
            native = model.perceptualSpace._forward_input or {}
            if (forms is not None and 'pool_word_texts' in native
                    and torch.is_tensor(native.get('sentence_bytes'))):
                # The pool labels only established names. Spell every
                # observed unit from the sentence bytes for this report.
                raw = bytes(native['sentence_bytes'][0].tolist())
                forms = [raw[lo:hi].decode('latin1') for lo, hi in native['unit_spans'][0].tolist()]
            elif forms is not None:
                forms = forms[0][0]
            else:
                texts = native.get('word_texts')
                if texts is None and torch.is_tensor(native.get('sentence_bytes')):
                    from WordSurfaces import unit_texts
                    texts = unit_texts(native['sentence_bytes'], native['unit_spans'])[0]
                forms = (texts or [[]])[0]
            reading = getattr(model, '_attention_words', None)
            words = []
            for position, raw in enumerate(forms):
                form = raw.strip()
                if not form:
                    continue
                word = owner.interpret.word_for_form(form)
                objects = () if word is None else owner.interpret.denotations(word)
                speech = model.attention.control.parts_of_speech
                fits = () if word is None else speech.similarities(word).detach().tolist()
                arguments = sorted(zip(speech.arguments, fits), key=lambda item: (-item[1], item[0]))
                attention = (None if reading is None else 'interpreted' if bool(reading.accepted[0, position])
                             else 'entered' if bool(reading.descended[0, position]) else 'left')
                words.append(dict(position=position, form=form, known=before.get(form) is not None,
                    word=word, word_row=None if word is None else owner._concept_row_of(word),
                    objects=list(objects),
                    attention=attention,
                    nearest_arguments=[dict(argument=name, fit=float(fit)) for name, fit in arguments[:3]],
                    native_field=native_fields[-1][0][position] if native_fields else None))
            forest, meaning = records[0] if records else ([], None)
            def leaves(node):
                return [node] if isinstance(node, int) else [i for child in node[1:] for i in leaves(child)]
            present = [i for tree in forest for i in leaves(tree)]
            trees = [named_tree(tree, words, forms=forms) for tree in forest]
            result = dict(text=text, words=words, forest=forest, trees=trees,
                missing=[word['position'] for word in words if word['position'] not in present],
                meaning=meaning, context_meanings=context_meanings, context_subjects=context_subjects,
                answer=None, evidence_kind=None)
            if reading is not None:
                taken = [a for a in reading.actions[0].tolist() if a >= 0 and bool(reading.accepted[0, a])]
                result['order'] = list(dict.fromkeys(taken))
                selected = [walk for walk in walks if walk['actions'] == reading.actions.tolist()]
                result['attention'] = dict(accepted=reading.accepted[0].tolist(),
                    descended=reading.descended[0].tolist(), actions=reading.actions[0].tolist(),
                    looks=int(reading.looks[0]),
                    trace=selected[-1] if selected else None)
            if answer:
                from What import What
                from ThoughtReferences import bindings
                derived = model.resolveAnswer(understood, What.inference(0, prompt=text))
                emitted = model.reverseOutput(understood, derived)
                result['answer'] = emitted.texts[0]
                result['answer_references'] = [_references(m) for m in derived.answer_meanings[0]]
                result['evidence_kind'] = [bindings(m).get('_evidence_kind') for m in derived.answer_meanings[0]]
            return result


def format_record(record):
    words = '  '.join(word['form']+'['+', '.join((
        'known' if word['known'] else 'unknown', word['attention'] or 'no walk'))+']' for word in record['words'])
    missing = ', '.join(word['form'] for word in record['words'] if word['position'] in record['missing']) or 'none'
    sources = []
    for word in record['words']:
        arguments = word.get('nearest_arguments', ())
        if arguments:
            sources.append('  arguments '+word['form']+': '+', '.join(
                item['argument']+' '+format(item['fit'], '.6g') for item in arguments))
        field = word.get('native_field')
        if (word['attention'] != 'left' or field is None
                or not all(lane['value'] > 0 for lane in field['lanes'].values())):
            continue
        lanes = [name+' '+str(lane['value'])+' from '+', '.join(
            source['role']+' '+str(source['concept'])+' (row '+str(source['row'])+')'
            for source in lane['sources']) for name, lane in field['lanes'].items()]
        sources.append('  native  '+word['form']+' at '+str(field['span'])+': '+'; '.join(lanes))
    return '\n'.join((json.dumps(record['text'], ensure_ascii=False), '  words   '+words,
        '  tree    '+(' ; '.join(map(tree_text, record['trees'])) or '(empty)'),
        '  missing '+missing, *sources, *(() if record['answer'] is None else
             ('  answer  '+record['answer']+' '+str(record['evidence_kind']),))))



def present_context(model, texts):
    """Read a document prefix through sentence boundaries, keeping discourse open."""
    _present_steps(model, ([text] for text in texts))


def present_contexts(model, cases):
    """Present each prefix in its own lane, keeping its discourse open."""
    _present_steps(model, zip(*(case.context for case in cases), strict=True))


def _present_steps(model, steps):
    with torch.no_grad():
        for texts in steps:
            model.understand(model.inputSpace.prepInput(list(texts)))
            model.End()
            model.flush_word_buffers()
            model.dispatch_soft_reset()
            model.post_tick_compact()
            if hasattr(model, '_flush_partspace_promotions'):
                model._flush_partspace_promotions()


def _answer(model, case, index, answers, inputs, state, *, timing=None, previous_input=False):
    """Present a supervised pair. The target belongs to Data.what alone."""
    return _answers(model, [case], index, answers, inputs, state, timing=timing,
                    previous_input=previous_input)[0]


def _answers(model, cases, index, answers, inputs, state, *, timing, previous_input):
    from What import What
    from AgeChart import sensory_question
    cases = tuple(sensory_question(case) for case in cases)
    with preserved(model, state):
        data = model.inputSpace.data
        _sync_device(model)
        t0 = time.perf_counter()
        present_contexts(model, cases)
        size = len(cases)
        if previous_input:
            if any(len(c.context) != 1 or c.context[0] != c.answer for c in cases):
                raise ValueError('delayed recall requires one preceding answer presentation')
            data.has_supervised_outputs = False
            data.train_input = [t for c in cases for t in (*c.context, c.text)]
            data.source_addresses = {'train': [dict(document=i // 2, sentence=i % 2)
                                               for i in range(2 * size)]}
            data.text_answers = None
            questions = tuple(What.past(2*i + 1, prompt=c.prompt) for i, c in enumerate(cases))
        else:
            data.has_supervised_outputs = True
            data.train_input = list(inputs)
            for offset, case in enumerate(cases, index):
                data.train_input[offset] = case.text
            data.text_answers = {'train': answers}
            questions = tuple(What.supervised(i, split='train', prompt=c.prompt)
                              for i, c in enumerate(cases, index))
        source = model.inputSpace.prepInput([case.text for case in cases])
        batch, _ = model.runBatch(train=False, optimizer=None, batchSize=size, split='train',
            questions=questions, batch_override=(source, torch.empty(size, 0, device=source.device)))
        _sync_device(model)
        if timing is not None:
            timing.append(time.perf_counter() - t0)
        returned = None if batch is None else batch.outputPred
        if returned is None:
            return [None] * size
        if size == 1:
            return [_decode_answer(returned)]
        if returned.shape[0] != size:
            raise ValueError("expected one answer per lesson lane")
        return [_decode_answer(row) for row in returned]


def _decode_answer(returned):
    if returned.is_floating_point():
        if returned.numel() == 1:
            return float(returned.item())
        return [float(v) for v in returned.detach().reshape(-1).tolist()]
    return bytes(returned.detach().reshape(-1).tolist()).rstrip(b'\0').decode('latin1')


def _xor_result(model, pairs=None):
    """Use the standing gate's four inputs and its MSE bar on these weights."""
    from AgeChart import xor_mse_bar
    with preserved(model):
        pairs = torch.tensor(pairs if pairs else [(0, 0), (0, 1), (1, 0), (1, 1)], dtype=torch.float32)
        text_model = model.inputSpace.model_type == 'embedding'
        # The chart assesses this student's ordinary modalities. Never borrow
        # the separate numeric XOR model's weights or answers.
        inputs = ([f'{int(a)} xor {int(b)}' for a, b in pairs.tolist()]
                  if text_model else list(pairs))
        source = model.inputSpace.prepInput(inputs)
        target = model.outputSpace.prepOutput([torch.tensor([v]) for v in (pairs[:, 0] != pairs[:, 1]).float().tolist()])
        batch, _ = model.runBatch(train=False, optimizer=None, batchSize=4, split='train',
                                  batch_override=(source, target))
        if batch is None or batch.outputPred is None:
            return dict(status='failed', returned=None)
        if text_model:
            from Output import intensity
            construction = getattr(model, '_last_answer_construction', None)
            actual = None if construction is None else intensity(model, construction)
            if actual is None:
                return dict(status='failed', returned=None, reason='no scalar answer')
            actual = actual.detach()
        else:
            actual = batch.outputPred.detach()
        if actual.numel() != 4:
            return dict(status='failed', returned=actual.tolist())
        mse = float((actual.reshape(4) - target.reshape(4).to(actual)).square().mean())
        return dict(status='passed' if mse < xor_mse_bar() else 'failed', returned=actual.tolist(), mse=mse)


def _text_row(model, cases, *, previous_input=False):
    from Spaces import SentenceTooLong
    records = []
    inputs = [case.text for case in cases]
    answers = [case.answer for case in cases]
    # Restore the same snapshot between groups. A Teacher can opt into
    # independent lanes for text rows. Ordinary assessment remains serial.
    state = _State(model) if cases else None
    timing = []
    from AgeChart import lesson_groups
    for start, group in lesson_groups(cases, getattr(model, '_lesson_batch_size', 1)):
        results = None
        if len(group) > 1:
            try:
                results = _answers(model, group, start, answers, inputs, state,
                                   timing=timing, previous_input=previous_input)
            except SentenceTooLong:
                # Attribute unavailability only to the offending presentation.
                pass
        for index, case in enumerate(group, start):
            place = getattr(case.answer, 'place', 0)
            expected = '\0' * place + case.answer if place else case.answer
            record = dict(input=case.text, prompt=case.prompt, context=case.context, expected=expected)
            try:
                record['returned'] = (results[index - start] if results is not None else
                                      _answer(model, case, index, answers, inputs, state,
                                              timing=timing, previous_input=previous_input))
            except SentenceTooLong as error:
                record['unavailable'] = str(error)
            records.append(record)
    unavailable = sum('unavailable' in case for case in records)
    passed = sum(case.get('returned') == case['expected'] for case in records)
    if passed + unavailable < len(records):
        status = 'failed'
    else:
        status = 'unavailable' if unavailable else 'passed'
    ran = len(records) - unavailable
    seconds = float(sum(timing))
    sentences_per_second = (ran / seconds) if (ran > 0 and seconds > 0.0) else 0.0
    return dict(
        status=status,
        passed=passed,
        total=len(records),
        unavailable=unavailable,
        seconds=seconds,
        sentences_per_second=sentences_per_second,
        cases=records,
    )


def units_across_modality(model):
    """The units across modality the model has learned, counted by order
    (``{order: count}``): the concepts that join concepts of two modalities,
    as a name joins its word and its object (``FamiliarTier.units``)."""
    from collections import Counter
    from FamiliarTier import units
    return dict(sorted(Counter(order for _, order, _ in units(model._concept_owner())).items()))


# A look supplies a live symbol and implicitly stages it into STM.
# Only a voluntary act speaks it.
ECHO_OPERATORS = ('look', 'done', 'act')


def begin_echo_lesson(model, *, include_act=True):
    """Open the motor echo grammar. Isolated nonmotor probes may opt out."""
    language = model.attention.control
    targets = ECHO_OPERATORS if include_act else ECHO_OPERATORS[:-1]
    # A restored rule may be enabled while its compose-tree slot is closed.
    raised = tuple(name for name in targets if not bool(language.runs(name))
                   or (name in getattr(language, 'TREE_OPERATORS', ())
                       and not bool(language.tree_runs()[language.TREE_OPERATORS.index(name)])))
    for name in raised:
        language.make_available(name)
    return raised


#: Boundary separating non-recursive animal cognition (< 1.50) from symbolic,
#: multi-time, and cross-order human cognition (>= 1.50).
ANIMAL_COGNITION_AGE = 1.50


def operator_ages():
    """Load the per-operator floating-point introduction schedule."""
    import json
    from AgeChart import DATA
    return tuple(json.loads((DATA / 'lessons/operator-ages.json').read_text()))


def operator_order():
    """The fine-grained order in which operators are introduced, ``(age, name)``.

    Defined in ``data/lessons/operator-ages.json`` with one distinct
    floating-point age per operator, split into non-recursive animal
    cognition (``< 1.50``) and symbolic / multi-time / recursive human
    cognition (``>= 1.50``). ``look`` runs from the start and
    :func:`begin_echo_lesson` raises ``enqueue``, ``done`` and ``act``;
    ``project``, explicit graph readouts, and fragments have no chart age.
    """
    return tuple((float(row['age']), row['operator']) for row in operator_ages())


def _missing_operators(language, years):
    """Operators scheduled at or below ``years`` that remain closed."""
    missing = []
    tree_ops = getattr(language, 'TREE_OPERATORS', ())
    tree_flags = language.tree_runs() if tree_ops else None
    for op_age, name in operator_order():
        if op_age > years or name not in language.rule_names:
            continue
        closed = not bool(language.runs(name)) or (
            name in tree_ops and not bool(tree_flags[tree_ops.index(name)]))
        if closed:
            missing.append(name)
    return tuple(missing)


def open_assessed_operators(language, earned):
    """Open every declared operator whose introduction age is at or below ``earned``."""
    raised = []
    for age, name in operator_order():
        if age <= earned:
            if name not in language.rule_names:
                continue
            closed = not bool(language.runs(name)) or (
                name in language.TREE_OPERATORS
                and not bool(language.tree_runs()[language.TREE_OPERATORS.index(name)]))
            if closed:
                language.make_available(name)
                raised.append(name)
    return tuple(raised)


def _attained_age(rows):
    """Award complete, consecutive age groups in the measured chart."""
    if not rows:
        return 0.
    measured = {row['age'] for row in rows}
    first_unmet = min((row['age'] for row in rows if row['status'] != 'passed'), default=float('inf'))
    return max((years for years in measured if years < first_unmet), default=0.)


# The chart presents its own batch sizes on a model whose training bricks
# may already have a fixed compiled width.
@torch.compiler.set_stance('force_eager')
def assess_age(model, *, all_rows=True, through_age=None, synthetic_seed=None, sustained_speed=False,
               sustained_duration=SUSTAINED_SPEED_SECONDS, corpus_manifest=None):
    """Assess this instance without training. Only this function awards an age.

    The full report measures higher abilities even after a lower row fails.
    With all_rows=False, stop after the first disqualifying age group. The
    age awarded is identical for the same observations of that prefix.
    A gate can cap presentation at a complete age group with through_age.
    """
    from itertools import groupby
    from AgeChart import chart, synthetic_chart
    text_model = model.inputSpace.model_type == 'embedding'
    xor_model = (not text_model and tuple(model.inputSpace.inputShape) == (2, 1)
                 and tuple(model.outputSpace.outputShape) == (1, 1))
    rows = []
    presentations = chart() if synthetic_seed is None else synthetic_chart(synthetic_seed)
    for years, group in groupby(presentations, key=lambda row: row[0]):
        if through_age is not None and years > through_age:
            break
        first = len(rows)
        control = getattr(getattr(model, 'attention', None), 'control', None)
        missing = _missing_operators(control, years) if (text_model and control is not None) else ()
        for _, name, cases in group:
            if name == 'exclusive or':
                result = (_xor_result(model, cases) if xor_model or text_model else
                          dict(status='unavailable', reason='requires the two-input XOR presentation'))
            elif cases and text_model:
                result = (_text_row(model, cases, previous_input=True) if name == 'cognize'
                          else _text_row(model, cases))
            else:
                result = dict(status='unavailable', reason='requires ' + ('text input' if cases else 'the two-input XOR presentation'))
            if text_model:
                result['missing_operators'] = missing
                if missing:
                    result['status'] = 'failed'
            rows.append(dict(age=years, measure=name, **result))
        if not all_rows and any(row['status'] != 'passed' for row in rows[first:]):
            break
    earned = _attained_age(rows)
    with torch.no_grad():
        model.age.fill_(earned)
    # AgeChart gates lesson curricula/prompts rather than hard-masking the
    # chooser menu rows (Decision #6), so one chooser trains across stages.
    unlocked = tuple(name for age_req, name in operator_order() if age_req <= earned) if text_model else ()
    total_sentences = sum(row['total'] - row['unavailable'] for row in rows if 'seconds' in row)
    total_seconds = float(sum(row['seconds'] for row in rows if 'seconds' in row))
    speed = (
        dict(
            sentences=total_sentences,
            seconds=total_seconds,
            sentences_per_second=total_sentences / total_seconds,
        )
        if total_sentences > 0 and total_seconds > 0.0
        else None
    )
    report = dict(age=earned, rows=rows, operators_raised=(), unlocked_operators=unlocked, speed=speed)
    if sustained_speed and text_model:
        report['sustained_speed'] = measure_sustained_speed(
            model,
            duration_seconds=sustained_duration,
            min_age=earned,
            manifest_path=corpus_manifest,
        )
    return report


def qualification(age, years):
    """Check an assessed age on the same numeric scale as its stored tensor."""
    import math
    if not math.isfinite(years) or years < 0:
        raise ValueError('required age must be finite and nonnegative')
    if age is None:
        raise ValueError('checkpoint has no assessed age')
    if not torch.is_tensor(age) or age.ndim != 0 or not age.is_floating_point():
        raise ValueError('assessed age must be a floating-point scalar')
    if not math.isfinite(float(age)) or float(age) < 0:
        raise ValueError('assessed age must be finite and nonnegative')
    status = 'not qualified at that age' if bool(age < years) else 'qualified'
    return dict(status=status, required=years, age=float(age))


#: The age from which reading several words in order is asked of a model
#: (doc/plans/2026-12-20-attention-on-cognitive-state.md): a younger one is
#: "not qualified at that age" for a check of serial reading.
SERIAL_READING_AGE = 5.0


def serial_reading(age):
    """Whether a model of the assessed ``age`` is asked to read several
    words in order (:func:`qualification` at :data:`SERIAL_READING_AGE`)."""
    return qualification(age, SERIAL_READING_AGE)


def checkpoint_qualification(path, task):
    """Check an authenticated native checkpoint against a named row of the age chart."""
    from AgeChart import chart
    ages = {name: age for age, name, _ in chart()}
    if task not in ages:
        raise ValueError(f'unknown age-chart task {task!r}')
    saved = torch.load(path, map_location='cpu', weights_only=False, mmap=True)
    return qualification(saved['state_dict'].get('age'), ages[task])


def at_age(model, years, measure):
    result = qualification(model.age, years)
    if result['status'] == 'qualified':
        result['result'] = measure()
    return result


def main(argv=None):
    import argparse
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description='Run non-mutating speed and age assessment.')
    parser.add_argument('--model', type=Path, default=root / 'data/BasicModel.xml')
    parser.add_argument('--checkpoint', type=Path, default=None)
    parser.add_argument('--warmup', type=int, default=1)
    parser.add_argument('--sentences', type=int, default=None)
    parser.add_argument('--speed-only', action='store_true', default=False,
                        help='Run speed probe only, skipping age-chart assessment.')
    parser.add_argument('--sigma-pi-cost-critic', action='store_true',
                        help='Use the local per-operator Attention cost critic')
    parser.add_argument('--no-backprop', action='store_true', default=True, help='Assess the local-learning configuration.')
    parser.add_argument('--wff', action='store_true',
                        help='Assess held-out reading and WFF formation separately from speech and age.')
    parser.add_argument('--wff-text', action='append',
                        help='Explicit diagnostic input for --wff. Repeat for multiple examples.')
    parser.add_argument('--age', action='store_true', help='Also run full age-chart assessment.')
    parser.add_argument('--synthetic-seed', type=int, help='Generate and assess every age-chart row with this seed.')
    parser.add_argument('--math', action='store_true', help='Assess arithmetic, hypothesis questions and number modalities.')
    parser.add_argument('--examples', type=int, default=4, help='Maximum math cases per grade.')
    parser.add_argument('--abilities', action='store_true',
                        help='Score bare echo, both directions of grounding and spoken instructions independently.')
    parser.add_argument('--teacher-exam', action='store_true',
                        help='Give the held-out generated math course exam without training.')
    parser.add_argument('--list-stages', action='store_true',
                        help='Print the developmental, visual PoC, and SSAT/SAT/GRE stage catalog as JSON and exit.')
    parser.add_argument('--stages', action='store_true',
                        help='Assess Piaget, visual PoC (MNIST/digits/letters/blocksworld), and SSAT/SAT/GRE stages.')
    parser.add_argument('--band', nargs='+',
                        choices=('all', 'piaget', 'visual', 'self', 'ethics', 'kindness', 'exams',
                                 'piaget_sensorimotor', 'piaget_preoperational', 'piaget_concrete',
                                 'perception_and_world', 'self_and_ethics', 'ssat', 'sat', 'gre'),
                        help='Filter --stages by developmental, visual, self/ethics, or exam band (implies --stages).')
    parser.add_argument('--stage', nargs='+',
                        help='Filter --stages by specific stage name(s) (implies --stages).')
    parser.add_argument('--modality', choices=('both', 'text', 'multimodal'), default='both',
                        help='Filter --stages examples by modality (default: both).')
    parser.add_argument('--split', choices=('train', 'validation', 'test'), default='test',
                        help='Dataset split for --stages and --mnist (default: test).')
    parser.add_argument('--mnist', action='store_true',
                        help='Assess local MNIST digits from data/MNIST/raw (scene or numeric mode).')
    parser.add_argument('--mirror', action='store_true',
                        help='Run the multi-round interactive mirror self-recognition test.')
    parser.add_argument('--sustained-speed', action='store_true',
                        help='Run the 10-minute age-appropriate non-repeating curriculum speed test.')
    parser.add_argument('--duration', type=float, default=SUSTAINED_SPEED_SECONDS,
                        help='Duration in seconds for --sustained-speed (default: 600).')
    parser.add_argument('--corpus-manifest', type=Path, default=None,
                        help='Override curriculum manifest.json for --sustained-speed.')
    parser.add_argument('--min-age', type=float, default=None,
                        help='Starting developmental age in years for --sustained-speed.')
    parser.add_argument('--progress-every', type=float, default=60.0,
                        help='Progress interval in seconds during --sustained-speed (0 disables).')
    parser.add_argument('--generate-corpus', type=Path, help='Generate or verify a cached XML school corpus and exit.')
    parser.add_argument('--count', type=int, default=32)
    parser.add_argument('--batch-size', type=int, default=48)
    args = parser.parse_args(argv)
    if args.generate_corpus is not None:
        paths = generate_corpus(args.generate_corpus, stages=args.stage, count=args.count, batch_size=args.batch_size)
        print(json.dumps({name: {key: str(path) for key, path in pair.items()} for name, pair in paths.items()}))
        return 0
    if args.wff_text and not args.wff:
        parser.error('--wff-text requires --wff')
    if args.wff and args.speed_only:
        parser.error('--wff conflicts with --speed-only')
    if args.examples < 1:
        parser.error('--examples must be positive')
    if args.duration <= 0:
        parser.error('--duration must be positive')
    if args.list_stages:
        from AssessmentStages import stage_catalog
        print(json.dumps(stage_catalog(), indent=2))
        return
    if args.stage:
        from AssessmentStages import SPEC_BY_NAME
        unknown = [name for name in args.stage if name not in SPEC_BY_NAME]
        if unknown:
            parser.error(f"unknown stage(s): {', '.join(unknown)}")
    if args.speed_only and (args.abilities or args.math or args.teacher_exam or args.synthetic_seed is not None
                            or args.stages or args.band or args.stage or args.mnist or args.mirror):
        parser.error('--speed-only conflicts with synthetic, math, stage, mnist, or mirror assessment')
    if args.sigma_pi_cost_critic or args.wff:
        from tempfile import TemporaryDirectory
        from xml.etree import ElementTree as ET
        from LocalLearning import enable_local_learning
        with TemporaryDirectory() as directory, torch.no_grad():
            recipe = ET.parse(args.model)
            arch = recipe.find('architecture')
            if args.sigma_pi_cost_critic:
                enable_local_learning(arch, critic=args.sigma_pi_cost_critic)
            if args.wff:
                node = arch.find('parallelWff')
                if node is None:
                    node = ET.SubElement(arch, 'parallelWff')
                node.text = 'true'
            path = Path(directory) / args.model.name
            recipe.write(path)
            return _assess(args, str(path), root)
    return _assess(args, str(args.model.resolve()), root)


@torch.no_grad()
def _assess(args, cfg_path, root):
    import util
    from Models import BaseModel
    from data import Data
    util.init_config(path=cfg_path, defaults_path=str((root / 'data/model.xml').resolve()))
    model, _ = BaseModel.from_config(cfg_path, data=Data())
    try:
        if args.checkpoint is not None and not model.load_weights(str(args.checkpoint), require_match=True):
            raise ValueError(f'could not load assessment checkpoint {args.checkpoint}')
        if args.wff:
            texts = args.wff_text or wff_validation()
            scores = assess_ordered_wff(model, texts, min(len(texts), model._concept_owner().nStreams))
            print(json.dumps(dict(wff=scores, stored_age=float(model.age.detach().cpu().item()),
                                  corpus='explicit' if args.wff_text else 'two-forms-in-order')))
            if not (args.age or args.synthetic_seed is not None or args.abilities or
                    args.teacher_exam or args.math or args.sustained_speed or
                    args.stages or args.band or args.stage or args.mnist or args.mirror):
                return
        probes = SPEED_PROBE_SENTENCES if args.sentences is None else [
            SPEED_PROBE_SENTENCES[i % len(SPEED_PROBE_SENTENCES)] for i in range(max(0, int(args.sentences)))
        ]
        if model.inputSpace.model_type == 'embedding' and not (args.sustained_speed and args.sentences == 0):
            speed = measure_speed(model, sentences=probes, warmup=args.warmup)
            print('speed:', format_speed(speed))
        if args.synthetic_seed is not None:
            with preserved(model):
                report = assess_age(model, synthetic_seed=args.synthetic_seed)
            print(json.dumps(report))
        if args.abilities:
            from AssessmentMath import early_abilities
            print(json.dumps(early_abilities(model, args.synthetic_seed or 0, args.examples)))
        if args.teacher_exam:
            from SyntheticMath import STAGES, examples
            exam = {stage: assess_math_examples(model, examples(
                stage, 'test', args.synthetic_seed or 0, args.examples, model.inputSpace.scene_shape))
                for stage in STAGES}
            exam['single-word echo'] = assess_word_echo(model)
            print(json.dumps(exam))
        if args.math:
            from AssessmentMath import assess_math
            print(json.dumps(assess_math(model, args.synthetic_seed or 0, args.examples)))
        if args.stages or args.band or args.stage:
            print(json.dumps(assess_stages(
                model,
                bands=args.band,
                stages=args.stage,
                split=args.split,
                seed=args.synthetic_seed or 0,
                count=args.examples,
                modality=args.modality,
            )))
        if args.mnist:
            print(json.dumps(assess_mnist(
                model,
                split=args.split,
                seed=args.synthetic_seed or 0,
                count=args.examples,
            )))
        if args.mirror:
            print(json.dumps(assess_mirror_interaction(
                model,
                rounds=max(2, args.examples),
                seed=args.synthetic_seed or 0,
            )))
        report = None
        if args.age and args.synthetic_seed is None and not args.speed_only:
            report = assess_age(model, all_rows=False)
            print('age:', report['age'], 'chart_speed:', format_speed(report.get('speed')))
        if args.sustained_speed:
            if model.inputSpace.model_type != 'embedding':
                raise ValueError('--sustained-speed requires an embedding text model')
            min_age = args.min_age if args.min_age is not None else (
                report['age'] if report is not None else float(model.age.detach().cpu().item()))
            sustained = measure_sustained_speed(
                model,
                duration_seconds=args.duration,
                warmup=args.warmup,
                manifest_path=args.corpus_manifest,
                min_age=min_age,
                progress_every=args.progress_every,
            )
            print('sustained_speed:', format_speed(sustained))
            print('sustained_speed_json:', json.dumps(sustained))
    finally:
        model.End()



@torch.no_grad()
def conditioning_battery(*, tasks=None, modalities=None):
    """The animal's battery: each conditioning protocol, as (protocol,
    modality), in the order it is taught. Intensity alone unless words are
    asked for as well (``modalities``).

    Orienting, the CS-CR paradigms, reinforcement of a response under each
    schedule and its extinction, then finding a way through a room. This
    is at once what an animal mind is trained on (``Teacher.condition``)
    and what it is measured by; no age is earned by it.
    """
    from AnimusConditioning import plan
    return plan(tasks, modalities)


def assess_conditioning(model, *, tasks=('habituation', 'acquisition', 'extinction', 'discrimination'),
                        modalities=('intensity', 'text'), rounds=6, gamma=.7):
    """The protocols a child's study shares with an animal's, on any student
    that learns locally and has a motor path: looking less at what is
    repeated (habituation), a word or an intensity paired with a feeling
    (acquisition), its extinction, and telling two apart.

    The student is trained by it, as by any lesson, and keeps what it
    learned. It does not enter the age chart.
    """
    from AnimusConditioning import Animal, present
    animal = Animal(None, gamma, model=model, explore=False)
    return [present(animal, task, modality, rounds, 2, 2, 0)
            for task, modality in conditioning_battery(tasks=tasks, modalities=modalities)]


def assess_parthood(critic):
    """Freeze the chooser on the other branch. Include both structural controls."""
    from ParthoodLesson import ACTIONS, audit, branch, episode
    if critic.names[:-1] != ACTIONS:
        raise ValueError('wrong parthood action menu')
    lesson = branch(True, critic.cost_pi.device)
    _, _, result = episode(lambda x: critic(x)[:, :-1], lesson)
    common = lesson.visualize(lesson.visualize(lesson.field)).sum(1)
    return dict(chooser=result, controls=audit(lesson.domain, common, lesson.included))


@torch.no_grad()
def audit_parthood_visualization(owner, rows, percept_rows, included):
    """Audit an actual published inventory against separately authored answers."""
    from CodeMereology import CodeDomain
    from ParthoodLesson import audit
    from Salience import descend_orders, visualize
    domain = CodeDomain.snapshot(owner, rows, percept_rows=percept_rows)
    activity = domain.native.new_zeros(owner.nVectors, len(rows), 1, 2)
    lane = torch.arange(len(rows), device=activity.device)
    activity[rows, lane, 0, 0] = 1
    down = descend_orders(owner, activity, charted=True)
    shown = visualize(owner, down, percept_rows)[:, :, 0, 0].T
    return audit(domain, shown, included.to(activity.device))


def assess_word_echo(model):
    """Measure the established age-one row without awarding age or opening operators."""
    from AgeChart import chart
    name, cases = next((name, cases) for age, name, cases in chart() if name == 'test_echo_a_word_with_its_own_look')
    return dict(measure=name, **_text_row(model, cases))


def assess_math_examples(model, cases):
    """Score word, tally or felt answers after an independent, target-free read."""
    from Output import intensity
    from What import What
    from Spaces import SentenceTooLong
    state = _State(model)
    records = []
    from itertools import groupby
    # Ask every question about one clause group of the same understanding.
    # Independent probes restore the post-reading state before the next question.
    def stimulus(case):
        if case.task in ('observation', 'clause subject', 'clause object', 'agreement'):
            return case.text, case.context
        return object()

    for _, group in groupby(cases, key=stimulus):
        group = list(group)
        first = group[0]
        with preserved(model, state):
            try:
                model.dispatch_per_row_reset([True])
                present_context(model, first.context)
                reading = model.understand(model.inputSpace.prepInput([first.text]))
            except SentenceTooLong as error:
                for case in group:
                    records.append(dict(task=case.task, input=case.text, context=case.context,
                                        prompt=case.prompt, expected=case.answer, correct=False,
                                        unavailable=str(error)))
                continue
            snapshot = _State(model) if len(group) > 1 else None
            for case in group:
                record = dict(task=case.task, input=case.text, context=case.context, prompt=case.prompt,
                              expected=case.answer, correct=False)
                try:
                    question = What.inference(0, prompt=case.prompt)
                    answer = model.reverseOutput(reading, model.resolveAnswer(reading, question))
                    if isinstance(case.answer, float):
                        field = intensity(model, answer)
                        value = float(field.item()) if field is not None and field.numel() == 1 else None
                        record.update(returned=value, correct=value is not None and abs(value-case.answer) <= .5/255.)
                    else:
                        value = answer.texts[0] if answer.texts else None
                        record.update(returned=value, correct=value == case.answer)
                except SentenceTooLong as error:
                    record['unavailable'] = str(error)
                finally:
                    if snapshot is not None:
                        snapshot.restore()
                records.append(record)
    return records


def reading_window(reports):
    """Rate over acknowledged words, excluding held-out work and rolled-back tails."""
    words = sum(row['words'] for row in reports)
    seconds = sum(row['seconds'] for row in reports)
    cpu = sum(row['process_cpu_s'] for row in reports)
    # Packed lanes start together and never re-open after stopping.
    # Separate the all-stopped tail from waits for other lanes to drain.
    active = sum(sum(row['lane_rounds']) for row in reports)
    tail = sum((row['scheduled'] - max(row['lane_rounds'])) * len(row['lane_rounds'])
               for row in reports)
    scheduled = sum(row['scheduled'] * len(row['lane_rounds']) for row in reports)
    # Attempts are syntax-qualified closes. Untrained utterances may
    # never reach one, so an empty denominator is not an engine failure.
    published = sum(row['wff_published'] for row in reports)
    completed = sum(row['completed'] for row in reports)
    attempted = (sum(row['wff_attempts'] for row in reports)
                 if all('wff_attempts' in row for row in reports) else None)
    return dict(bricks=len(reports), words=words, seconds=seconds,
                words_s=words / seconds if seconds else None,
                process_cpu_s=cpu, seconds_per_pump=seconds / sum(
                    row['scheduled'] for row in reports) if scheduled else None,
                active_lane_rounds=active, scheduled_lane_rounds=scheduled,
                all_stopped_lane_rounds=tail, waiting_lane_rounds=scheduled-active-tail,
                words_per_active_pump=words / active if active else None,
                idle_fraction=1 - active / scheduled if scheduled else None,
                attempted=attempted, published=published, completed=completed,
                publication_per_attempt=published/attempted if attempted else None,
                publication_per_sentence=published/completed if completed else None)


def ordered_regions(tree, row):
    """Read leaves in operand order, including both sides of every binary."""
    from Memory import ParseFrontier as C
    if int(tree[C.DEPTH][row]) != 1:
        return []
    children = tree[C.CHILDREN][row].tolist()
    regions = tree[C.REGION][row].tolist()
    work, seen, result = [int(tree[C.ROOTS][row, 0])], set(), []
    while work:
        node = work.pop()
        if node < 0 or node >= len(children) or node in seen:
            return []
        seen.add(node)
        left, right = children[node]
        if left == right == -1:
            result.append(tuple(regions[node]))
        else:
            if right >= 0:
                work.append(right)
            work.append(left)
    return result


def reading_regions(text, regions):
    """Distinguish a word-sized leaf from an ordered sequence of smaller concepts."""
    raw = text.encode()
    spans = [m.span() for m in re.finditer(rb'\S+', raw)]
    expected = [p for lo, hi in spans for p in range(lo, hi)]
    valid = all(0 <= lo < hi <= len(raw) for lo, hi in regions)
    observed = [p for lo, hi in regions for p in range(lo, hi)
                if not raw[p:p+1].isspace()] if valid else []
    return dict(ordered=bool(expected) and regions == spans,
                ordered_content=bool(expected) and observed == expected)


def wff_validation():
    """Only the assessor selects the validation subset. No command or answer is supplied."""
    path = Path(__file__).resolve().parents[1]/'data/math/reading-subgoals.jsonl'
    return tuple(row['text'] for row in map(json.loads, path.read_text().splitlines())
                 if row['stage'] == 'two-forms-in-order' and row['split'] == 'validation')


def assess_ordered_wff(model, texts, size):
    """Fixed two-form validation. Check reading and ordered composition independently."""
    from TeachingMaterials import presentation, batches
    from eval_nanochat_grammar import frozen_online_learning
    from unittest.mock import patch
    results = {}
    snapshot = _State(model)
    for mode in ('sampled', 'evaluation'):
        records = []
        for group in batches(texts, size):
            with preserved(model, snapshot), frozen_online_learning(model):
                model.train(mode == 'sampled')
                model.dispatch_per_row_reset([True] * size)
                captured, segmentation = [], []
                with patch.object(model, '_assess_wff_tree', captured.append, create=True):
                    correct = presentation(model, group, size, segmentation=segmentation)
                if len(captured) != 1:
                    raise RuntimeError(f'expected one WFF evaluation, saw {len(captured)}')
                state, = captured
                tree = tuple(x[:, 0] for x in state.pinned)
                for row, text in enumerate(group):
                    attempted = bool(state.statistics[row, 0])
                    published = bool(state.statistics[row, 1])
                    actual = ordered_regions(tree, row) if published else []
                    records.append(dict(text=text, segmented=segmentation[row], read=correct[row], attempted=attempted, published=published,
                                        regions=actual, **reading_regions(text, actual)))
        results[mode] = dict(total=len(records), records=records,
                             **{key: sum(r[key] for r in records) for key in ('segmented','read','attempted','published','ordered','ordered_content')})
    return results


def assess_stage(model, stage, **kwargs):
    """Run one stage from ``AssessmentStages`` without mutating ``model``."""
    from AssessmentStages import assess_stage as _assess_stage
    return _assess_stage(model, stage, **kwargs)


def assess_stages(model, **kwargs):
    """Run selected developmental, visual, and exam stages without mutating ``model``."""
    from AssessmentStages import assess_stages as _assess_stages
    return _assess_stages(model, **kwargs)


def assess_mnist(model, **kwargs):
    """Run local MNIST digit assessment without mutating ``model``."""
    from AssessmentStages import assess_mnist as _assess_mnist
    return _assess_mnist(model, **kwargs)


def assess_mirror_interaction(model, **kwargs):
    """Run the multi-round interactive mirror self-recognition test without mutating ``model``."""
    from AssessmentStages import assess_mirror_interaction as _assess_mirror_interaction
    return _assess_mirror_interaction(model, **kwargs)



# The school runs these as part of the graph cycle. Keep their historical
# ages and the behavioral exams, but never offer them as grammar actions.
GRAPH_EXECUTIONS = frozenset(('conceptualize', 'visualize', 'imagine', 'cognize'))


def stage_operators(stage, storage='assisted'):
    """The declarative cumulative execution menu for an authored age stage."""
    from AgeChart import chart
    if stage == "previous_sentence":
        return stage_operators("cognize", storage)
    age = next((age for age, name, _ in chart() if name == stage), None)
    if age is None:
        return ()
    return tuple(dict.fromkeys(('look', 'done', 'act',
        *(name for level, name in operator_order() if level <= age and name not in GRAPH_EXECUTIONS
          and (storage != 'automatic' or name != 'store')))))


def rehearse_xml(current, earlier, destination, *, batch_size=None):
    """Combine training conversations only, keeping each episode intact."""
    from copy import deepcopy
    from xml.etree import ElementTree as ET
    root = ET.Element('WikiOracle', stage=ET.parse(current).getroot().get('stage', ''), split='train')
    seen = set()
    from itertools import zip_longest
    groups = [ET.parse(path).getroot().findall('conversation') for path in (*earlier, current)]
    # XML streams partition contiguous conversations among lanes. With one
    # game per position every lane would finish on the newest game. Rotate
    # after three pairs so each sign and its foil move together.
    for index, spiral in enumerate(zip_longest(*groups)):
        start = (index // 6) % len(spiral)
        for episode in spiral[start:] + spiral[:start]:
            if episode is None:
                continue
            key = ET.tostring(episode, encoding='unicode').split('>', 1)[1]
            if key in seen:
                continue
            seen.add(key)
            item = deepcopy(episode)
            item.set('id', str(len(root)))
            root.append(item)
    if batch_size is not None and len(root):
        originals = list(root)
        total = ((len(root) + batch_size - 1) // batch_size) * batch_size
        for i in range(len(root), total):
            item = deepcopy(originals[i % len(originals)])
            item.set('id', str(i))
            root.append(item)
    ET.indent(root)
    ET.ElementTree(root).write(destination, encoding='utf-8', xml_declaration=True)
    return Path(destination)


def emit_stage_xml(stage, out_dir, *, seed=None, count=16):
    """Emit two disjoint, reproducible lesson sets with public sensory turns.

    The seed varies presentations, never the partition or qualification bar.
    Targets are serialized separately from the model-visible conversation.
    """
    import secrets
    from itertools import islice
    from xml.etree import ElementTree as ET
    from SyntheticMath import STAGES, school_examples
    from AgeChart import early_lessons, chart, measured_rows
    game_cue = next((row.get('game_cue') for row in measured_rows() if row['measure'] == stage), None)
    seed = secrets.randbits(64) if seed is None else seed
    if count < 1:
        raise ValueError('count must be positive')
    directory = Path(out_dir)
    directory.mkdir(parents=True, exist_ok=True)
    early = early_lessons('train')
    if stage == 'previous_sentence':
        from AgeChart import previous_sentences
        game_cue = 'One back'
        splits = {split: previous_sentences(split, count) for split in ('train', 'test')}
    elif stage.startswith('s1_') or stage == 'and and or':
        from SyntheticMath import system1_examples
        splits = {split: system1_examples(stage, split, seed, count) for split in ('train', 'test')}
    elif stage == 'not':
        from SyntheticMath import grounded_not_examples
        splits = {split: grounded_not_examples(split, seed, count) for split in ('train', 'test')}
    elif stage == 'test_echo_a_word_with_its_own_look':
        from AgeChart import echo_lesson
        # Train isolated looks among words; certify the chart's actual
        # one-word echo presentations, not an unannounced harder exam.
        measured = next(cases for _, name, cases in chart() if name == stage)
        splits = dict(train=echo_lesson()[:count], test=measured[:count])
    elif stage in early:
        splits = {'train': early[stage][:count], 'test': early_lessons('heldout')[stage][:count]}
    elif stage in STAGES:
        splits = {split: school_examples(stage, split, seed, count, (32, 32, 1))
                  for split in ('train', 'test')}
    elif str(stage).startswith('stem-'):
        from STEMCurriculum import stream
        band = int(str(stage).removeprefix('stem-'))
        splits = {split: [e.case for e in islice(stream(band, split, seed), count)]
                  for split in ('train', 'test')}
    else:
        rows = {name: cases for _, name, cases in chart()}
        if stage not in rows:
            raise ValueError(f'unknown school stage {stage!r}')
        # Rank distinct authored stimuli before partitioning, so a two-case
        # stage always has a held-out item. Labels never select the split.
        import hashlib
        from AgeChart import Question, synthetic_chart
        cases = list(rows[stage])
        if stage == 'exclusive or':
            cases = [Question(dict(text='exclusive or', scene=[
                        [0, 0, 0, a * 255], [1, 0, 0, b * 255]]), str(a ^ b))
                     for a in (0, 1) for b in (0, 1)]
        if len(cases) == 1:
            # Use the established developmental renderer's fresh cast for
            # training and reserve the authored stimulus for assessment.
            variants = dict((name, items) for _, name, items in synthetic_chart(seed))
            cases.extend(variants[stage])
        unique = {json.dumps([c.context, c.text, c.prompt], sort_keys=True): c for c in cases}
        ordered = sorted(unique, key=lambda key: hashlib.sha256(key.encode()).digest())
        cut = max(1, len(ordered) // 3)
        splits = dict(test=[unique[key] for key in ordered[:cut]][:count],
                      train=[unique[key] for key in ordered[cut:]][:count])

    def stimulus(value):
        if isinstance(value, str):
            return dict(text=value)
        item = dict(value)
        if 'scalar' in item:
            item['scene'] = [[0, 0, 0, round(float(item.pop('scalar')) * 255)]]
        return item

    def turns(case):
        # An ordinary, unscored opening turn preserves the sign, scene,
        # output positions and delay of the original trial.
        items = [stimulus(x) for x in (*case.context, case.text)]
        if game_cue:
            opening = dict(text=game_cue)
            # Keep visual lessons in the image scan from the first turn.
            # The same fixation point precedes every scene, including foils.
            if any('scene' in item for item in items):
                opening['scene'] = [[0, 0, 0, 32]]
            items.insert(0, opening)
        if case.prompt is not None:
            asked = dict(items[-1], text=case.prompt)
            items.append(asked)
        return items

    def fingerprint(case):
        stripped = [{k: v for k, v in item.items() if k != 'target'}
                    for item in turns(case)]
        return json.dumps(stripped, sort_keys=True, separators=(',', ':'))

    # Deduplicate on input alone. Filter collisions from the held-out set,
    # never reclassify a training input as a test example.
    training = {fingerprint(c): c for c in splits['train']}
    testing = {fingerprint(c): c for c in splits['test'] if fingerprint(c) not in training}
    if not training or not testing:
        raise ValueError(f'{stage!r} cannot supply nonempty disjoint train and test stimuli')
    paths = {}
    for split, cases in (('train', training.values()), ('test', testing.values())):
        root = ET.Element('WikiOracle', stage=str(stage), split=split, seed=str(seed))
        for index, case in enumerate(cases):
            episode = ET.SubElement(root, 'conversation', id=str(index))
            items = turns(case)
            for at, item in enumerate(items):
                turn = ET.SubElement(episode, 'turn', trust='1.0')
                if item.get('valence') is not None:
                    turn.set('valence', str(float(item['valence'])))
                ET.SubElement(turn, 'text').text = item['text']
                if item.get('scene') is not None:
                    ET.SubElement(turn, 'scene', shape='32 32 1').text = json.dumps(item['scene'])
                turn_target = item.get('target')
                if turn_target is None and at == len(items) - 1:
                    turn_target = case.answer
                if turn_target is not None:
                    answer = ET.SubElement(turn, 'target')
                    if hasattr(turn_target, 'place'):
                        answer.set('place', str(turn_target.place))
                    if isinstance(turn_target, (int, float)):
                        answer.set('type', 'number')
                    answer.text = str(turn_target)
        ET.indent(root)
        paths[split] = directory / (split + '.xml')
        ET.ElementTree(root).write(paths[split], encoding='utf-8', xml_declaration=True)
    return paths


def generate_corpus(directory, *, stages=None, count=32, batch_size=48, seed=None):
    """Create immutable stage corpora once; validate bytes on every reuse.

    A generation fingerprint covers the lesson sources and requested sizes.
    Repetition fills a machine batch for finite authored lessons without
    moving a held-out presentation into training.
    """
    import hashlib
    from copy import deepcopy
    from xml.etree import ElementTree as ET
    from AgeChart import chart, DATA
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    if count < 1 or batch_size < 1:
        raise ValueError('count and batch_size must be positive')
    size = max(count, batch_size)
    size = ((size + batch_size - 1) // batch_size) * batch_size
    sources = [Path(__file__), Path(__file__).with_name('SyntheticMath.py'),
               Path(__file__).with_name('AgeChart.py'), *sorted((DATA/'lessons').glob('*.json')),
               DATA/'corpus-lessons.json']
    digest = hashlib.sha256(b''.join(path.read_bytes() for path in sources)).hexdigest()
    result = {}
    for stage in stages or [name for _, name, _ in chart()]:
        name = stage.replace(' ', '-')
        if Path(name).name != name:
            raise ValueError('stage must be a directory name')
        folder = directory/name
        manifest = folder/'manifest.json'
        key = dict(version=1, stage=stage, count=count, batch_size=batch_size,
                   train_count=size, seed=seed, generator_sha256=digest)
        paths = {split: folder/(split+'.xml') for split in ('train', 'test')}
        if manifest.exists():
            saved = json.loads(manifest.read_text())
            if saved['generation'] != key:
                raise ValueError(f'corpus generation differs: {manifest}; choose a new corpus directory')
            for split, path in paths.items():
                if hashlib.sha256(path.read_bytes()).hexdigest() != saved['sha256'][split]:
                    raise ValueError(f'corpus hash mismatch: {path}')
        else:
            paths = emit_stage_xml(stage, folder, seed=seed, count=size)
            tree = ET.parse(paths['train'])
            root = tree.getroot()
            episodes = list(root)
            width = ((max(size, len(episodes)) + batch_size - 1) // batch_size) * batch_size
            for i in range(len(episodes), width):
                episode = deepcopy(episodes[i % len(episodes)])
                episode.set('id', str(i))
                root.append(episode)
            tree.write(paths['train'], encoding='utf-8', xml_declaration=True)
            hashes = {split: hashlib.sha256(path.read_bytes()).hexdigest() for split, path in paths.items()}
            temporary = manifest.with_suffix('.tmp')
            temporary.write_text(json.dumps(dict(generation=key, sha256=hashes), indent=2))
            temporary.replace(manifest)
        result[stage] = paths
    return result


def qualify_checkpoint(config_xml, checkpoint, test_xml):
    """Compatibility wrapper around a single-load, batched suite exam."""
    return qualify_suites(config_xml, checkpoint, {'exam': test_xml})['exam']


def qualify_suites(config_xml, checkpoint, suite_xmls, *, batch_size=None):
    """Load once; score independent suites using only public outputs and CSV."""
    from tempfile import TemporaryDirectory
    from xml.etree import ElementTree as ET
    from Models import BaseModel
    from data import Data, read_conversations
    import DebugTrace
    suites = dict(suite_xmls)
    if not suites:
        raise ValueError('qualification requires at least one suite')
    recipe = ET.parse(config_xml)
    batch_size = int(batch_size or recipe.findtext('architecture/training/batchSize', '48'))
    if batch_size < 1:
        raise ValueError('batch_size must be positive')
    arch = recipe.find('architecture')
    node = arch.find('debugRoundCsv')
    if node is None:
        node = ET.SubElement(arch, 'debugRoundCsv')
    node.text = str(Path(next(iter(suites.values()))).resolve().with_name('rounds.csv'))
    reports = {}
    with TemporaryDirectory() as tmp:
        path = Path(tmp)/'qualification.xml'
        recipe.write(path)
        data = Data()
        data.loadXML(next(iter(suites.values())), targets=False)
        student, _ = BaseModel.from_config(str(path), data=data)
        try:
            if not student.load_weights(str(checkpoint), require_match=True, resume_training=False):
                raise ValueError(f'could not load checkpoint {checkpoint}')
            student.eval()
            params = getattr(student, 'parameters', None)
            eval_batch = (min(batch_size, 16)
                          if callable(params) and any(p.device.type == 'mps' for p in params())
                          else batch_size)
            for name, test_xml in suites.items():
                episodes = read_conversations(test_xml, validity=True)
                log = Path(test_xml).resolve().with_name('rounds.csv')
                DebugTrace.close_round_csv()
                DebugTrace.configure_round_csv(str(log))
                inputs = [[{k: v for k, v in turn.items() if k != 'target'}
                           for turn in episode] for episode in episodes]
                outputs = student.conversations(inputs, batch_size=eval_batch)
                records = []
                for episode, returned in zip(episodes, outputs, strict=True):
                    for turn, text in zip(episode, returned, strict=True):
                        if 'target' in turn:
                            expected = '\0' * getattr(turn['target'], 'place', 0) + str(turn['target'])
                            records.append(dict(expected=expected, returned=text, correct=text == expected))
                DebugTrace.close_round_csv()
                reports[name] = _qualify_records(recipe, checkpoint, test_xml, log, records)
                if torch.backends.mps.is_available():
                    torch.mps.empty_cache()
        finally:
            student.End()
            DebugTrace.close_round_csv()
            # Model components own cycles. Release the one exam model before
            # the living student starts its next stage, including on failure.
            student = None
            import gc
            gc.collect()
            if torch.backends.mps.is_available():
                torch.mps.empty_cache()
    return reports


def _qualify_records(recipe, checkpoint, test_xml, log, records):
    from xml.etree import ElementTree as ET
    import DebugTrace
    counts = dict(DebugTrace.operators_used(log))
    # Availability is a declaration; only CSV execution is evidence that
    # an operator actually ran. Do not infer unexercised flags from silence.
    stage = ET.parse(test_xml).getroot().get('stage')
    storage = recipe.findtext('architecture/storagePolicy', 'assisted')
    required = set(stage_operators(stage, storage))
    configured = set(recipe.findtext('SymbolSpace/language/rulesAvailable', '').split())
    # Retention evaluates earlier test sets with the current stage's menu.
    # Read that stage from the public training XML, never from model state.
    configured_stage = stage
    training_path = recipe.findtext('architecture/data/path')
    if training_path and Path(training_path).is_file():
        configured_stage = ET.parse(training_path).getroot().get('stage') or stage
    expected_menu = set(stage_operators(configured_stage, storage))
    rows = DebugTrace.read_round_csv(log)
    exercised = set(counts) - {'idle'}
    if any(int(row['push']) for row in rows):
        exercised.add('look')
    if any(int(row['motor']) for row in rows):
        exercised.add('act')
    # Intake is automatic in the four-cortex pump, and budget closure
    # need not choose done. Recall may use the learned percept delay.
    # Require sensory execution, not one prescribed solution path.
    # On retention suites (configured_stage != stage), accept any valid
    # menu operator that solves the earlier game rather than forcing the
    # superseded operator name.
    needed = {'look'} if required else set()
    if configured_stage == stage:
        if stage == 'not':
            needed.add('not')
        elif stage == 's1_store_recall':
            needed.add('recall')
            # Surprise can initiate a write without a grammar selection.
            # Preserve explicit store evidence for recipes without this policy.
            if float(recipe.findtext('architecture/surpriseRememberThreshold', '1')) != 0.:
                needed.add('store')
        elif stage and stage.startswith('s1_') and stage != 's1_act':
            operation = stage.removeprefix('s1_')
            if operation not in GRAPH_EXECUTIONS:
                needed.add(operation)
    operator_check = dict(configured_stage=configured_stage, configured=sorted(configured), exercised=sorted(exercised),
        missing_configured=sorted((required | expected_menu) - configured),
        unexpected_configured=sorted(configured - expected_menu) if expected_menu else [],
        graph_executions=sorted(exercised & GRAPH_EXECUTIONS),
        missing_exercised=sorted(needed - exercised),
        unexercised_configured=sorted(configured - exercised))
    operator_ok = not any(operator_check[key] for key in
                          ('missing_configured', 'unexpected_configured', 'missing_exercised', 'graph_executions'))
    passed = sum(row['correct'] for row in records)
    class_totals = {}
    class_hits = {}
    predicted_counts = {}
    for row in records:
        exp = row['expected']
        ret = row['returned']
        class_totals[exp] = class_totals.get(exp, 0) + 1
        if row['correct']:
            class_hits[exp] = class_hits.get(exp, 0) + 1
        predicted_counts[ret] = predicted_counts.get(ret, 0) + 1
    per_class = {k: class_hits.get(k, 0) / v for k, v in sorted(class_totals.items())}
    min_class_score = min(per_class.values()) if per_class else 0.
    max_predicted_share = (max(predicted_counts.values()) / len(records)) if records else 0.
    collapsed = bool(len(per_class) > 1 and max_predicted_share > 2.0 / len(per_class) and passed < len(records))
    return dict(passed=passed, total=len(records),
                score=passed / len(records) if records else 0.,
                qualified=bool(records) and bool(counts) and passed == len(records) and operator_ok,
                per_class=per_class,
                min_class_score=min_class_score,
                max_predicted_share=max_predicted_share,
                collapsed=collapsed,
                operator_check=operator_check,
                records=records, operators=counts, rounds_csv=str(log),
                checkpoint=str(Path(checkpoint).resolve()))

if __name__ == '__main__':
    main()
