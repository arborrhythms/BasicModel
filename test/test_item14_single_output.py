"""Item 1.4: the single output, and the echo lesson (plan §9.12, §9.15).

Where no generate rule and no thought operator runs
(``LanguageSpace.answers_once``), a sentence's answer is one output: the
conceptual field as it stands at ``done`` reversed once through the percept
pyramid (``Output.single_output``), with no generate walk and no ``output``
thought. Where a generate rule runs, the answer is made by the walk. The
answer's cost reaches the request of ``attend`` by gradient through the
field the look returned. The echo lesson (``AgeChart.echo_lesson``) is run
for a short while on a model whose running operators are ``attend`` and
``done`` (``Assessment.begin_echo_lesson``), and its numbers are printed: a
measurement, not a gate."""
import os
import time

import pytest
import torch


def running(tmp_path, monkeypatch, rules, *, words=8, width=32, architecture=None):
    """The small model of the looks' tests with only the operators
    ``rules`` running (the key ``rulesAvailable``), reading up to ``words``
    words in ``width`` bytes; ``architecture``, keys of ``architecture``
    set for it."""
    from test_compiled_word_chunk import _tiny_canonical_model
    import util
    monkeypatch.setattr(util, 'TheCompileBackend', 'none')
    model = _tiny_canonical_model(tmp_path, monkeypatch, word_buckets=str(words), input_width=width,
        concept_rows=64, training_overrides={'reconstructionPlacement': 'eager'},
        language_overrides={'rulesAvailable': rules}, architecture_overrides=architecture)
    model._tensor_peer_while_eager = True
    model.inputSpace.data.has_supervised_outputs = False
    return model


def supervise(model, monkeypatch, answers):
    data = model.inputSpace.data
    monkeypatch.setattr(data, 'has_supervised_outputs', True)
    monkeypatch.setattr(data, 'text_answers', {'train': list(answers), 'validation': []})


def observe(model, monkeypatch):
    """Counts, read only: each single output's text, each generate walk,
    each answer cost, and each path's rounds and looks."""
    import Output
    import WholePaths
    from SentenceLooks import Looks
    seen = dict(single=[], generate=0, walks=0, costs=[], paths=[], constructions=[])
    single, cost, run = Output.single_output, WholePaths.answer_cost, Looks.run
    generate, walk = model.generate, model._output_generate_walk

    def counted_single(*args, **kwargs):
        result = single(*args, **kwargs)
        seen['single'].append(result.texts)
        return result

    def counted_generate(*args, **kwargs):
        seen['generate'] += 1
        return generate(*args, **kwargs)

    def counted_walk(*args, **kwargs):
        seen['walks'] += 1
        return walk(*args, **kwargs)

    def scored(model_, construction, *args, **kwargs):
        value = cost(model_, construction, *args, **kwargs)
        seen['costs'].append(value)
        seen['constructions'].append(construction)
        return value

    def looked(self, *args, **kwargs):
        result = run(self, *args, **kwargs)
        seen['paths'].append(dict(rounds=[int(choice['action'][0]) for choice in self.rounds],
                                  looks=[int(decision['index'][0]) for decision in self.decisions],
                                  explored=self.prior is not None))
        return result
    finish = WholePaths.finish

    def finished(*args, **kwargs):
        # Each complete path: its answer cost (A) and the words its looks took.
        path = finish(*args, **kwargs)
        reading = path.attention_words
        seen.setdefault('finished', []).append(dict(
            A=float(path.parts[0, 2]), explored=path.draw is not None,
            looks=[] if reading is None else [a for a in reading.actions[0].tolist() if a >= 0]))
        return path
    monkeypatch.setattr(WholePaths, 'finish', finished)
    monkeypatch.setattr(Output, 'single_output', counted_single)
    monkeypatch.setattr(model, 'generate', counted_generate)
    monkeypatch.setattr(model, '_output_generate_walk', counted_walk)
    monkeypatch.setattr(WholePaths, 'answer_cost', scored)
    monkeypatch.setattr(Looks, 'run', looked)
    return seen


def test_a_with_only_attend_running_the_answer_is_one_output(tmp_path, monkeypatch, eager_reading):
    from test_item17_echo import echo, answer_text
    from test_item17_places import nominate
    model = running(tmp_path, monkeypatch, 'attend')
    try:
        language = model.languageSpace
        assert bool(language.runs('attend')) and not bool(language.runs('interpret'))
        assert language.answers_once()
        nominate(model, ('This', 'is', 'Felix', 'This is Felix'))
        supervise(model, monkeypatch, ['Felix'])
        seen = observe(model, monkeypatch)
        with torch.no_grad():
            batch = echo(model, 0, 'This is Felix', train=False, optimizer=None)
        returned = answer_text(batch.outputPred)
        print('paths', seen['paths'], '| single', seen['single'], '| returned', repr(returned))
        assert len(seen['paths']) == 1 and seen['paths'][0]['looks'], 'the one path looks'
        assert len(seen['single']) == 1, 'one output for the one path'
        assert seen['generate'] == 0 and seen['walks'] == 0, 'no generate walk'
        (construction,) = seen['constructions']
        assert construction.trace[-1]['operation'] == 'output:single'
        derivation = construction.derivation
        assert not derivation.selected_thoughts, 'no thought, so no output thought'
        assert all(not items for items in derivation.answer_meanings), 'no meaning for each word read'
        assert returned == seen['single'][0][0]
    finally:
        model.End()


def test_b_with_a_generate_rule_running_the_answer_is_made_by_the_walk(tmp_path, monkeypatch, eager_reading):
    from test_item17_echo import echo, echo_model, answer_text
    from test_item17_places import nominate
    model = echo_model(tmp_path, monkeypatch)
    try:
        language = model.languageSpace
        assert bool(language.available_rules('generate_unary').any() | language.available_rules('generate_binary').any())
        assert not language.answers_once()
        nominate(model, ('Felix',))
        supervise(model, monkeypatch, ['Felix'])
        seen = observe(model, monkeypatch)
        with torch.no_grad():
            batch = echo(model, 0, 'Felix', train=False, optimizer=None)
        print('generate', seen['generate'], '| walks', seen['walks'], '| returned', repr(answer_text(batch.outputPred)))
        assert not seen['single']
        assert seen['generate'] >= 1
        (construction,) = seen['constructions']
        assert construction.trace[-1]['operation'] == 'reverse:order_zero'
    finally:
        model.End()


def test_c_the_answer_cost_gives_the_request_a_gradient(tmp_path, monkeypatch, eager_reading):
    """On a training step of a sentence whose bank holds more occurrences
    than a look returns (``attendedPercepts`` 8) and where looks are taken,
    the answer's cost has a gradient on the weights of ``RequestRead`` that
    is not zero: each look's slot of STM holds the activity it read, the
    request carried down, and the single output reverses every slot STM
    holds (``Looks.field_at_done``). Printed beside it: the gradient on
    each weight, and on the two parts of the request itself (the concepts
    asked, and the place asked)."""
    import SentenceLooks
    import WholePaths
    from test_item17_echo import echo
    from test_item17_places import nominate
    model = running(tmp_path, monkeypatch, 'attend', architecture={'attendedPercepts': 8})
    try:
        nominate(model, ('This', 'is', 'Felix', 'Felix This is'))
        supervise(model, monkeypatch, ['Felix'])
        seen = observe(model, monkeypatch)
        requests, attend = [], SentenceLooks.attend

        def kept_request(model_, units):
            request = attend(model_, units)
            requests.append(request)
            return request
        monkeypatch.setattr(SentenceLooks, 'attend', kept_request)
        cost = WholePaths.answer_cost
        named = dict(model.request_read.named_parameters())
        gradients = []

        def differentiated(model_, construction, *args, **kwargs):
            value = cost(model_, construction, *args, **kwargs)
            live = [request for request in requests if request.requires_grad]
            grads = torch.autograd.grad(value.sum(), (*named.values(), *live),
                                        retain_graph=True, allow_unused=True)
            rows = model_.request_read.rows
            on_request = [(0. if g is None else float(g[:rows].norm()), 0. if g is None else float(g[rows:].norm()))
                          for g in grads[len(named):]]
            gradients.append(({name: 0. if g is None else float(g.norm())
                               for name, g in zip(named, grads[:len(named)])}, on_request))
            requests.clear()
            return value
        monkeypatch.setattr(WholePaths, 'answer_cost', differentiated)
        echo(model, 0, 'Felix This is', train=True, optimizer=model.getOptimizer())
        for path, (weights, on_request) in zip(seen['paths'], gradients):
            print('looks', len(path['looks']), '| on the weights', weights,
                  '| on the request (concepts, place), last look', on_request[-1:])
        assert seen['single'] and gradients
        assert all(path['looks'] for path in seen['paths'])
        assert any(value > 0 for weights, _ in gradients for value in weights.values())
    finally:
        model.End()


def test_c_the_one_output_reverses_every_slot_held(tmp_path, monkeypatch, eager_reading):
    """With ``attend`` and ``done`` running, the answer of a path with no
    look and of one with one look (``forced_looks``, in the test only) is
    one output (``Output.single_output``) and no walk. The field it
    reverses (``Looks.field_at_done``) is every slot STM holds side by
    side, each ``attendedPercepts`` readings wide: the opening's, which
    holds every occurrence of a bank that fits, and the look's."""
    import Output
    from SentenceLooks import Looks
    from Understanding import HeldField
    from BasicPercepts import attended_capacity
    from Assessment import begin_echo_lesson
    from test_item17_echo import echo
    from test_item17_places import nominate
    model = running(tmp_path, monkeypatch, 'attend')
    try:
        begin_echo_lesson(model)
        nominate(model, ('This', 'is', 'Felix', 'Felix This is'))
        supervise(model, monkeypatch, ['Felix This is'])
        made, paths, single, run = [], [], Output.single_output, Looks.run
        generate = model._output_generate_walk

        def measured(model_, derivation, field):
            made.append(field)
            return single(model_, derivation, field)

        def kept(self, *args, **kwargs):
            result = run(self, *args, **kwargs)
            paths.append(self)
            return result

        def walked(*args, **kwargs):
            raise AssertionError('no generate walk')
        monkeypatch.setattr(Output, 'single_output', measured)
        monkeypatch.setattr(Looks, 'run', kept)
        monkeypatch.setattr(model, '_output_generate_walk', walked)
        forcing = forced_looks(monkeypatch)
        A = attended_capacity()
        for looks in (0, 1):
            forcing.clear(); forcing['looks'] = looks; paths.clear(); made.clear()
            with torch.no_grad():
                echo(model, 0, 'Felix This is', train=False, optimizer=None)
            model.End()
            path = paths[-1]
            assert len(path.decisions) == looks and len(made) == 1, 'one output for the one path'
            field = made[0]
            percepts, _ = path._held
            held = (percepts[0] >= 0).any(-1)
            bank = path._walk_state.bank
            print('looks', looks, '| slots held', int(held.sum()), '| readings', field.evidence.shape[2],
                  '| occurrences in the bank', bank.token.shape[1])
            assert isinstance(field, HeldField) and field.evidence.shape[2] == percepts.shape[1] * A
            assert int(held.sum()) == 1 + looks
            from Memory import STMChunks
            marks = path._stack()[STMChunks.REFS][0, :, 0, 1]
            opening = min((c for c in range(percepts.shape[1]) if bool(held[c])), key=lambda c: int(marks[c]))
            assert bank.token.shape[1] <= A and int((percepts[0, opening] >= 0).sum()) == int(
                (bank.span[0, :, 1] > bank.span[0, :, 0]).sum()), 'the opening holds every occurrence'
    finally:
        model.End()


def test_d_the_assessment_raises_done_for_the_echo_lesson(tmp_path, monkeypatch):
    from Assessment import begin_echo_lesson
    model = running(tmp_path, monkeypatch, 'attend')
    try:
        language = model.languageSpace
        assert not bool(language.runs('done'))
        assert begin_echo_lesson(model) == ('done',)
        assert bool(language.runs('done')) and bool(language.runs('attend'))
        assert language.answers_once(), 'attend and done alone: still one output'
        assert begin_echo_lesson(model) == ()
    finally:
        model.End()


@pytest.mark.slow
def test_e_a_short_run_of_the_echo_lesson(tmp_path, monkeypatch, eager_reading):
    """A measurement, not a gate: on a model whose running operators are
    ``attend`` and ``done``, the echo lesson's cases (``ECHO_WORDS`` words,
    each at its three places) are read before and after ``ROUNDS`` rounds
    of the model's own training step. Printed: the answer's cost (A) on
    each case, how often a look lands on the word to be said, how often
    ``done`` is taken at the first round, and the 1.00 row read on the same
    model (``Assessment._text_row``)."""
    from AgeChart import chart, echo_lesson
    from Assessment import begin_echo_lesson, _text_row
    from test_item17_echo import echo, answer_text
    from test_item17_places import nominate
    start = int.from_bytes(os.urandom(6), 'little')
    torch.manual_seed(start)
    began = time.time()
    count = int(os.environ.get('ECHO_WORDS', '3'))
    rounds = int(os.environ.get('ROUNDS', '3'))
    lesson = echo_lesson()[:3 * count]
    row = next(cases for age, _, cases in chart() if age == 1.0)
    model = running(tmp_path, monkeypatch, 'attend')
    try:
        assert begin_echo_lesson(model) == ('done',)
        nominate(model, tuple(case.text for case in row) + tuple(case.text for case in lesson))
        answers = [case.answer for case in lesson]
        supervise(model, monkeypatch, answers)
        seen = observe(model, monkeypatch)
        optimizer = model.getOptimizer()

        def measure(label):
            costs, on_word, looks, done_first, returned = [], 0, 0, 0, []
            for index, case in enumerate(lesson):
                seen['costs'].clear(); seen['paths'].clear()
                with torch.no_grad():
                    batch = echo(model, index, case.text, train=False, optimizer=None)
                model.End()
                place = case.text.split().index(case.answer)
                (path,) = seen['paths']
                costs.append(float(seen['costs'][-1].reshape(-1)[0]))
                looks += len(path['looks'])
                on_word += sum(look == place for look in path['looks'])
                done_first += path['rounds'][:1] == [1]
                returned.append(answer_text(batch.outputPred))
            said = sum(text == case.answer for text, case in zip(returned, lesson))
            print(f'{label}: mean A {sum(costs) / len(costs):.4f} | looks {looks}, on the word {on_word} '
                  f'| done at the first round {done_first} of {len(lesson)} | said {said} of {len(lesson)}')
            print('   A by case', [round(c, 4) for c in costs])
            print('   returned', list(zip((case.text for case in lesson), returned)))
            return sum(costs) / len(costs)

        print('start', start, '| cases', len(lesson), '| rounds', rounds)
        before = measure('before')
        for r in range(rounds):
            seen['paths'].clear()
            on_word, first, explored = 0, [], []
            for index, case in enumerate(lesson):
                seen['finished'] = []
                echo(model, index, case.text, train=True, optimizer=optimizer)
                model.End()
                place = case.text.split().index(case.answer)
                for path in seen['finished']:
                    (explored if path['explored'] else first).append(path)
                    on_word += sum(look == place for look in path['looks'])
            def summary(paths):
                looked = [path for path in paths if path['looks']]
                mean = lambda values: round(sum(values) / len(values), 4) if values else None
                return (f'{len(paths)} paths, {len(looked)} with a look, mean A {mean([p["A"] for p in paths])}, '
                        f'with a look {mean([p["A"] for p in looked])}, '
                        f'with none {mean([p["A"] for p in paths if not p["looks"]])}')
            print(f' round {r + 1}: first paths: {summary(first)} | explored: {summary(explored)} '
                  f'| looks on the word {on_word}')
        after = measure('after')
        report = _text_row(model, row)
        print(f'1.00 row on this model: {report["status"]}, {report["passed"]} of {report["total"]}')
        print('   returned', [(case['input'], case.get('returned')) for case in report['cases']])
        print(f'mean A before {before:.4f}, after {after:.4f} | seconds {time.time() - began:.0f}')
        assert torch.isfinite(torch.tensor((before, after))).all()
    finally:
        model.End()


@pytest.mark.slow
def test_f_the_wide_look_and_one_look_as_the_input_grows(tmp_path, monkeypatch, eager_reading):
    """A measurement, not a gate (plan §9.17.2, the note): on a model whose
    running operators are ``attend`` and ``done``, with no training, inputs
    of 1 to 16 of the 1.00 row's words, each read twice: once as the model
    reads (its first look is ``attend``'s, untaught), once with a reading
    supplied whose first look is on one chosen word
    (``AttentionLesson.supplied_reading``). From each reading the single
    output (``Output.single_output``) is made from the opening's wide look
    and from the first look's field. Printed: for the wide look, the share
    of the input's word bytes put back right and the charge of the whole
    input (``SentenceField.answer_charge``, the reconstruction's own
    charge); for each, at the chosen word's bytes, the mean amount of the
    right byte, the share decoded right and the charge of the word at its
    place and at place zero; and each field's greatest reading on the word
    and, in the mean, on each other word, with the request's ask."""
    import Output
    from SentenceLooks import Looks
    from AgeChart import chart
    from AttentionLesson import supplied_reading
    from Assessment import begin_echo_lesson
    from SentenceField import answer_charge
    from test_item17_echo import echo
    from test_item17_places import nominate
    began = time.time()
    words = [case.text for case in next(cases for age, _, cases in chart() if age == 1.0)]
    lengths = (1, 2, 3, 4, 6, 8, 12, 16)
    inputs = [[words[(n + k) % len(words)] for k in range(n)] for n in lengths]
    chosen = [n // 2 for n in lengths]
    model = running(tmp_path, monkeypatch, 'attend', words=16, width=128)
    try:
        assert begin_echo_lesson(model) == ('done',)
        nominate(model, tuple(words) + tuple(' '.join(row) for row in inputs))
        supervise(model, monkeypatch, [row[at] for row, at in zip(inputs, chosen)])
        looks, single, run = [], Output.single_output, Looks.run
        made = {}

        def kept(self, *args, **kwargs):
            looks.append(self)
            return run(self, *args, **kwargs)

        def measured(model_, derivation, field):
            result = single(model_, derivation, field)
            path = looks[-1]
            fields = [entry['field'] for entry in path.fields[:2]]
            made.update(fields=fields, wide=single(model_, derivation, fields[0]),
                        look=single(model_, derivation, fields[1]) if len(fields) > 1 else None,
                        index=int(path.decisions[0]['index'][0]) if path.decisions else None,
                        request=(path.decisions[0]['request'][:model_.request_read.rows, 0, 0].clone()
                                 if path.decisions else None))
            return result
        monkeypatch.setattr(Looks, 'run', kept)
        monkeypatch.setattr(Output, 'single_output', measured)

        def read(index, row, supplied):
            made.clear(); looks.clear()
            text = ' '.join(row)
            with torch.no_grad():
                if supplied is None:
                    echo(model, index, text, train=False, optimizer=None)
                else:
                    with supplied_reading(model, [supplied]):
                        echo(model, index, text, train=False, optimizer=None)
            model.End()
            return dict(made)

        def at_word(construction, raw, lo, hi, word):
            amounts = construction.byte_amounts[0:1].detach().float()
            span = torch.arange(lo, hi)
            right = amounts[0, span, raw[lo:hi]].mean()
            decoded = (construction.surface[0, 0, lo:hi].long() == raw[lo:hi]).float().mean()
            return (float(right), float(decoded), float(answer_charge(model, amounts, word, lo)[0]),
                    float(answer_charge(model, amounts, word)[0]))

        def by_word(field, spans, at):
            evidence = field.evidence[:, 0, :, 0].float().amax(0)                  # [readings]
            where = field.where[0, :evidence.shape[0]].long()
            def greatest(lo, hi):
                inside = (where[:, 0] >= lo) & (where[:, 1] <= hi) & (where[:, 1] > where[:, 0])
                return float(evidence[inside].max()) if bool(inside.any()) else 0.
            values = [greatest(lo, hi) for lo, hi in spans]
            others = [v for k, v in enumerate(values) if k != at]
            return values[at], (sum(others) / len(others) if others else None)

        print()
        print('n  | wide: bytes right, charge of input | word at its place (right-byte amount, decoded right, '
              'charge at place, charge at 0): wide / untaught look / supplied look | field on the word, '
              'mean on the others: wide / untaught look / supplied look | untaught look took, ask mean')
        rows = []
        for index, (n, row, at) in enumerate(zip(lengths, inputs, chosen)):
            text = ' '.join(row)
            raw = torch.tensor(list(text.encode('utf8')))
            spans, place = [], 0
            for word in row:
                spans.append((place, place + len(word.encode('utf8'))))
                place = spans[-1][1] + 1
            lo, hi = spans[at]
            untaught = read(index, row, None)
            forced = read(index, row, [row[at]] + [w for k, w in enumerate(row) if k != at])
            wide = untaught['wide']
            inside = torch.zeros(len(raw), dtype=torch.bool)
            for a, b in spans:
                inside[a:b] = True
            right = float((wide.surface[0, 0, :len(raw)].long() == raw)[inside].float().mean())
            whole = float(answer_charge(model, wide.byte_amounts[0:1].detach().float(), text)[0])
            cells = [at_word(wide, raw, lo, hi, row[at])]
            fields = [by_word(untaught['fields'][0], spans, at)]
            for made_ in (untaught, forced):
                cells.append(None if made_['look'] is None else at_word(made_['look'], raw, lo, hi, row[at]))
                fields.append(None if made_['look'] is None else by_word(made_['fields'][1], spans, at))
            ask = untaught['request']
            fmt = lambda c: 'none' if c is None else '(' + ', '.join(f'{v:.3f}' for v in c) + ')'
            fmtf = lambda f: 'none' if f is None else f'{f[0]:.3f}, ' + ('-' if f[1] is None else f'{f[1]:.3f}')
            print(f'{n:<2} | {right:.3f}, {whole:.3f} | ' + ' / '.join(fmt(c) for c in cells) + ' | '
                  + ' / '.join(fmtf(f) for f in fields)
                  + f' | word {untaught["index"]} (chosen {at}), ask '
                  + ('none' if ask is None else f'{float(ask.mean()):.4f} (max {float(ask.max()):.4f})')
                  + f' | supplied look took word {forced["index"]}')
            rows.append((right, whole))
        print(f'seconds {time.time() - began:.0f}')
        assert torch.isfinite(torch.tensor(rows)).all()
    finally:
        model.End()


def forced_looks(monkeypatch):
    """Looks forced from outside, for a measurement only: while the dict
    returned holds ``looks``, ``attend`` is taken at that many first rounds
    and ``done`` after; while it holds ``order``, the n-th look is on word
    ``order[n]``. Empty, the model chooses."""
    from SentenceLooks import Looks
    forcing = {}
    options, step = Looks._round_options, Looks.step

    def forced_options(self, turn):
        if 'looks' not in forcing:
            return options(self, turn)
        look = len(self.rounds) < forcing['looks']
        return dict(replay_action=torch.full_like(self.present, 0 if look else 1, dtype=torch.long))

    def forced_word(self, state):
        order, at = forcing['order'], len(self.decisions)
        return state.spans.new_full((len(self.present),), order[at] if at < len(order) else -1)

    def forced_step(self, arrive, stack=None):
        if 'order' in forcing and self.supplied is None:
            self.supplied = True
        return step(self, arrive, stack)
    monkeypatch.setattr(Looks, '_round_options', forced_options)
    monkeypatch.setattr(Looks, '_supplied', forced_word)
    monkeypatch.setattr(Looks, 'step', forced_step)
    return forcing


def test_h_the_opening_returns_the_largest_first_and_a_look_its_own(tmp_path, monkeypatch, eager_reading):
    """With ``attendedPercepts`` 16, fewer than the bank of an eight-word
    sentence holds, the opening (no map, its window the whole input)
    returns half the count, the parts, the largest first, the bracket of
    the whole input before all; the wholes' half is empty. A look forced on
    a word (``forced_looks``) returns the occurrences the salience map
    passes, within that word, the largest first, in a slot of STM of its
    own beside the opening's (``Looks.field_at_done``)."""
    from SentenceLooks import Looks
    from AgeChart import chart
    from Assessment import begin_echo_lesson
    from test_item17_echo import echo
    from test_item17_places import nominate
    words = [case.text for case in next(cases for age, _, cases in chart() if age == 1.0)]
    text = ' '.join(words[:8])
    model = running(tmp_path, monkeypatch, 'attend', words=16, width=128, architecture={'attendedPercepts': 16})
    try:
        begin_echo_lesson(model)
        nominate(model, tuple(words[:8]))
        supervise(model, monkeypatch, [text])
        paths, run = [], Looks.run

        def kept(self, *args, **kwargs):
            result = run(self, *args, **kwargs)
            paths.append(self)
            return result
        monkeypatch.setattr(Looks, 'run', kept)
        forcing = forced_looks(monkeypatch)
        forcing.update(looks=1, order=[2])
        with torch.no_grad():
            echo(model, 0, text, train=False, optimizer=None)
        model.End()
        path = paths[-1]
        bank = path._walk_state.bank
        assert bank.token.shape[1] > 16
        percepts, activity = path._held
        held = [c for c in range(percepts.shape[1]) if bool((percepts[0, c] >= 0).any())]
        assert len(held) == 2, 'the opening and the look, each its own slot'
        sizes = lambda c: [int(bank.span[0, o, 1] - bank.span[0, o, 0]) for o in percepts[0, c].tolist() if o >= 0]
        from Memory import STMChunks
        # The opening's slot was made first, the look's after (the count a
        # look alone's chunk is marked with).
        opening, look = sorted(held, key=lambda c: int(path._stack()[STMChunks.REFS][0, c, 0, 1]))
        print('opening', sizes(opening), '| look', sizes(look), '| bank', bank.token.shape[1])
        assert percepts[0, opening, 8:].eq(-1).all(), 'the wholes half is empty'
        assert sizes(opening)[0] == len(text) and sizes(opening) == sorted(sizes(opening), reverse=True)
        lo, hi = (int(v) for v in bank.where[0, 2])
        inside = [lo <= int(bank.span[0, o, 0]) and int(bank.span[0, o, 1]) <= hi
                  for o in percepts[0, look].tolist() if o >= 0]
        assert inside and all(inside) and sizes(look) == sorted(sizes(look), reverse=True)
        assert int(path.decisions[0]['index'][0]) == 2
    finally:
        model.End()


def test_i_the_occurrences_of_a_look_by_size_about_its_window():
    """Of the occurrences that pass (``BasicPercepts.about_the_window``),
    half the count are parts, the largest first, those of equal size by
    their weight and then in order; everything that passes lies within the
    extent of what passes, so the wholes' half is empty; an occurrence
    that does not pass is not returned."""
    from BasicPercepts import about_the_window
    span = torch.tensor([[[0, 1], [0, 8], [2, 4], [1, 2], [4, 6], [0, 30], [9, 10], [3, 4]]])
    passes = torch.tensor([[True, True, True, True, True, False, True, True]])
    index, filled = about_the_window(span, passes, 8)
    assert index[0, :4].tolist() == [1, 2, 4, 0] and filled[0, :4].all()
    assert not filled[0, 4:].any()
    weight = torch.tensor([[0., 0., 0., 0., 0., 0., 2., 1.]])
    index, filled = about_the_window(span, passes, 8, weight)
    assert index[0, :4][filled[0, :4]].tolist() == [1, 2, 4, 6]


def test_i_every_look_is_a_slot_of_stm():
    """A look's percepts are kept in a chunk of their own, or in the chunk
    given (its word's), and the eight held are the newest looks'. A chunk a
    look alone holds is a free chunk to the grammar (no read marked, nothing
    but its percepts), so an arrival takes it as it would take it empty; at
    a sentence's opening the chunks a look alone held leave and the others'
    percepts go (``Memory.STMChunks.hold``)."""
    from Memory import STMChunks
    state = STMChunks.empty(1, 8, 4, percepts=4)
    gate = torch.tensor([True])
    for n in range(10):
        state, slot = STMChunks.hold(state, torch.tensor([[n, -1, -1, -1]]), torch.ones(1, 4, 2),
                                     gate, opening=n == 0)
    percepts, activity = STMChunks.held_percepts(state)
    assert sorted(int(p) for p in percepts[0, :, 0]) == list(range(2, 10)), 'the newest eight'
    assert (state[STMChunks.REFS][0, :, 0, 0] == STMChunks.LOOK).all()
    assert not state[STMChunks.READ].any() and not state[STMChunks.BUFFER].any()
    empty = STMChunks.empty(1, 8, 4, percepts=4)
    taken, index = STMChunks.allocate_chunk(state, gate)
    assert int(index) == int(STMChunks.allocate_chunk(empty, gate)[1]), 'taken as a free chunk'
    assert int((STMChunks.held_percepts(taken)[0][0, :, 0] >= 0).sum()) == 7
    word = 3
    state, slot = STMChunks.hold(state, torch.tensor([[42, -1, -1, -1]]), torch.ones(1, 4, 2),
                                 gate, torch.tensor([word]))
    assert int(slot) == word and int(state[STMChunks.PERCEPTS][0, word, 0]) == 42
    state, _ = STMChunks.hold(state, torch.tensor([[7, -1, -1, -1]]), torch.ones(1, 4, 2), gate, opening=True)
    percepts, _ = STMChunks.held_percepts(state)
    assert sorted(int(p) for p in percepts[0, :, 0] if p >= 0) == [7], 'the last sentence\'s looks leave'


@pytest.mark.slow
def test_g_the_percepts_of_a_look_measured(tmp_path, monkeypatch, eager_reading):
    """A measurement, not a gate (plan §9.17.5.5, 8). On a scene of 8 by 8
    by 8 (the scene model's box, every place lit): the occurrences of its
    bank and what the opening returns of them, how many and of what sizes.
    On text of ``WORDS`` (64) of the 1.00 row's words, the same input in
    and out, on a model whose running operators are ``attend`` and
    ``done``: the occurrences of the bank and what the opening returns;
    with no training, the answer's charge (``SentenceField.answer_charge``
    of the whole input at its place) and the share of its word bytes put
    back right by the single output with 0, 1, 2, 4 and 7 looks, each look
    forced (in the test only, ``forced_looks``) onto a word some
    occurrence of which no slot before returned; how many of a look's
    ``attendedPercepts`` are filled when it is on one word; then
    ``ROUNDS`` rounds of the model's own training step with nothing
    forced, and the same read before and after."""
    import ImagePercepts
    import Output
    from collections import Counter
    from SentenceLooks import Looks
    from AgeChart import chart
    from Assessment import begin_echo_lesson
    from BasicPercepts import attended_capacity, chosen
    from SentenceField import answer_charge
    from test_item17_echo import echo
    from test_item17_places import nominate
    from test_item16_scene_field import scene_model, present
    start = int.from_bytes(os.urandom(6), 'little')
    torch.manual_seed(start)
    began = time.time()
    rounds = int(os.environ.get('ROUNDS', '3'))
    count = int(os.environ.get('WORDS', '64'))

    def sizes(spans):
        return sorted(Counter(int(hi - lo) for lo, hi in spans.tolist() if hi > lo).items(), reverse=True)
    print()
    print(f'start {start} | attendedPercepts {attended_capacity()}')
    # The scene: every place of the 8 by 8 by 8 box lit, at values drawn.
    seen, joined = {}, ImagePercepts.joined

    def opened(model_, bank, sentence, image, values):
        index, filled = chosen(image)
        seen.update(occurrences=int((image.span[0, :, 1] > image.span[0, :, 0]).sum()),
                    returned=int(filled[0].sum()), sizes=sizes(image.span[0, index[0][filled[0]]]))
        return joined(model_, bank, sentence, image, values)
    monkeypatch.setattr(ImagePercepts, 'joined', opened)
    (tmp_path / 'scene').mkdir()
    scene = scene_model(tmp_path / 'scene', monkeypatch)
    try:
        pixels = [[x, y, z, int(torch.randint(1, 256, ()))] for x in range(8) for y in range(8) for z in range(8)]
        present(scene, [dict(text='a', scene=pixels)], train=False)
        print(f'scene 8x8x8: occurrences {seen.get("occurrences")} | the opening returns {seen.get("returned")}, '
              f'sizes (size in addresses, how many) {seen.get("sizes")}')
        print("   a look reads the sentence's bank, not the image's: no look on the scene is measured")
    finally:
        scene.End()
    monkeypatch.setattr(ImagePercepts, 'joined', joined)
    words = [case.text for case in next(cases for age, _, cases in chart() if age == 1.0)]
    text = ' '.join(words[j % len(words)] for j in range(count))
    model = running(tmp_path, monkeypatch, 'attend', words=count, width=1 << (len(text) - 1).bit_length())
    try:
        assert begin_echo_lesson(model) == ('done',)
        nominate(model, tuple(words))
        supervise(model, monkeypatch, [text])
        made, paths = {}, []
        single, run = Output.single_output, Looks.run

        def measured(model_, derivation, field):
            made['answer'] = single(model_, derivation, field)
            return made['answer']

        def kept(self, *args, **kwargs):
            result = run(self, *args, **kwargs)
            paths.append(self)
            return result
        monkeypatch.setattr(Output, 'single_output', measured)
        monkeypatch.setattr(Looks, 'run', kept)
        forcing = forced_looks(monkeypatch)
        raw = torch.tensor(list(text.encode('utf8')))
        spans, place = [], 0
        for word in text.split():
            spans.append((place, place + len(word.encode('utf8'))))
            place = spans[-1][1] + 1
        inside = torch.zeros(len(raw), dtype=torch.bool)
        for lo, hi in spans:
            inside[lo:hi] = True

        def read(*, train=False, optimizer=None):
            made.clear(); paths.clear()
            with torch.set_grad_enabled(train):
                echo(model, 0, text, train=train, optimizer=optimizer)
            model.End()
            path = paths[-1]
            answer = made['answer']
            amounts = answer.byte_amounts[0:1].detach().float()
            right = float((answer.surface[0, 0, :len(raw)].long() == raw)[inside].float().mean())
            percepts = path._held[0][0]
            return dict(path=path, charge=float(answer_charge(model, amounts, text)[0]), right=right,
                        looks=len(path.decisions), slots=int((percepts >= 0).any(-1).sum()),
                        done_first=[int(r['action'][0]) for r in path.rounds[:1]] == [1])

        forcing.clear(); forcing['looks'] = 0
        with torch.no_grad():
            wide = read()
        path = wide['path']
        bank = path._walk_state.bank
        from Memory import STMChunks
        slots = path._held[0][0]
        held = slots[min((c for c in range(slots.shape[0]) if bool((slots[c] >= 0).any())),
                         key=lambda c: int(path._stack()[STMChunks.REFS][0, c, 0, 1]))]
        returned = held[held >= 0]
        print(f'text of {count} words, {len(raw)} bytes: occurrences {bank.token.shape[1]} | the opening returns '
              f'{len(returned)}, sizes (size, how many) {sizes(bank.span[0, returned])}')
        print(f"   the bank's sizes (size, how many) {sizes(bank.span[0])}")

        def uncovered(slots):
            """The words some occurrence of which no slot returned."""
            taken = set(int(o) for o in slots.flatten().tolist() if o >= 0)
            out = []
            for w, (lo, hi) in enumerate(spans):
                within = ((bank.span[0, :, 0] >= lo) & (bank.span[0, :, 1] <= hi)
                          & (bank.span[0, :, 1] > bank.span[0, :, 0])).nonzero().flatten().tolist()
                if any(o not in taken for o in within):
                    out.append(w)
            return out
        order = uncovered(path._held[0][0])
        print(f'   words some occurrence of which the opening did not return: {len(order)} of {count}')
        print('looks forced | looks taken, slots held, charge, bytes right')
        cells = []
        for looks in (0, 1, 2, 4, 7):
            if looks > len(order):
                print(f'{looks:<12} | -')
                continue
            forcing.clear(); forcing.update(looks=looks, order=order[:looks])
            with torch.no_grad():
                row = read()
            cells.append(row)
            print(f'{looks:<12} | {row["looks"]}, {row["slots"]}, {row["charge"]:.4f}, {row["right"]:.3f}')
            if looks == 1:
                slots = row['path']._held[0][0]
                filled = [int((slots[c] >= 0).sum()) for c in range(slots.shape[0])]
                from Memory import STMChunks
                stamp = row['path']._stack()[STMChunks.REFS][0, :, 0, 1]
                newest = int(stamp.argmax())
                lo, hi = spans[order[0]]
                print(f'   the look on word {order[0]} ({text[lo:hi]!r}): filled {filled[newest]} of '
                      f'{attended_capacity()}, sizes {sizes(bank.span[0, slots[newest][slots[newest] >= 0]])}')
        forcing.clear()

        def measure(label):
            with torch.no_grad():
                row = read()
            print(f'{label}: charge {row["charge"]:.4f}, bytes right {row["right"]:.3f}, looks {row["looks"]}, '
                  f'slots {row["slots"]}, done first {row["done_first"]}')
            return row
        before = measure('before training')
        optimizer = model.getOptimizer()
        for r in range(rounds):
            row = read(train=True, optimizer=optimizer)
            print(f' round {r + 1}: looks {row["looks"]}, charge {row["charge"]:.4f}, bytes right {row["right"]:.3f}')
        after = measure('after training')
        print(f'seconds {time.time() - began:.0f}')
        assert torch.isfinite(torch.tensor([before['charge'], after['charge']] + [c['charge'] for c in cells])).all()
    finally:
        model.End()
