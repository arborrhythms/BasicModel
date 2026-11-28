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
    """On a training step of a sentence whose opening is cut
    (``openReadings`` 2 of its three words) and where looks are taken, the
    answer's cost has a gradient on the weights of ``RequestRead`` that is
    not zero: the look returns the reading the wide look left out, and the
    field at done (``Looks.field_at_done``) holds it from the look. Printed
    beside it: the gradient on each weight, and on the two parts of the
    request itself (the concepts asked, and the place asked)."""
    import SentenceLooks
    import WholePaths
    from test_item17_echo import echo
    from test_item17_places import nominate
    model = running(tmp_path, monkeypatch, 'attend', architecture={'openReadings': 2})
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


def test_c_with_nothing_cut_a_look_neither_helps_nor_harms(tmp_path, monkeypatch, eager_reading):
    """With the default ``openReadings`` nothing of the opening is cut, and
    an untaught look returns every reading no stronger than the opening:
    the answer (``Output.single_output``) is the same with one look
    (``forced_looks``, in the test only) as with none."""
    import Output
    from SentenceLooks import Looks
    from Assessment import begin_echo_lesson
    from test_item17_echo import echo
    from test_item17_places import nominate
    model = running(tmp_path, monkeypatch, 'attend')
    try:
        begin_echo_lesson(model)
        nominate(model, ('This', 'is', 'Felix', 'Felix This is'))
        supervise(model, monkeypatch, ['Felix This is'])
        made, paths, single, run = {}, [], Output.single_output, Looks.run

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
        answers = []
        for looks in (0, 1):
            forcing.clear(); forcing['looks'] = looks; paths.clear()
            with torch.no_grad():
                echo(model, 0, 'Felix This is', train=False, optimizer=None)
            model.End()
            assert len(paths[-1].decisions) == looks
            answers.append(made['answer'].byte_amounts.float())
        print('greatest difference of the answers', float((answers[0] - answers[1]).abs().max()))
        torch.testing.assert_close(answers[0], answers[1])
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


def test_h_the_wide_look_returns_k_readings_and_a_look_adds_its_own(tmp_path, monkeypatch, eager_reading):
    """With ``openReadings`` 4, the opening of an eight-word sentence holds
    four readings and nothing at the others; a look forced on a word it
    left out (``forced_looks``) puts that word's reading into the field at
    ``done`` (``Looks.field_at_done``), beside the opening's four."""
    from SentenceLooks import Looks
    from AgeChart import chart
    from Assessment import begin_echo_lesson
    from test_item17_echo import echo
    from test_item17_places import nominate
    words = [case.text for case in next(cases for age, _, cases in chart() if age == 1.0)]
    text = ' '.join(words[:8])
    model = running(tmp_path, monkeypatch, 'attend', words=16, width=128, architecture={'openReadings': 4})
    try:
        begin_echo_lesson(model)
        nominate(model, tuple(words[:8]) + (text,))
        supervise(model, monkeypatch, [text])
        paths, run = [], Looks.run

        def kept(self, *args, **kwargs):
            result = run(self, *args, **kwargs)
            paths.append(self)
            return result
        monkeypatch.setattr(Looks, 'run', kept)
        forcing = forced_looks(monkeypatch)

        def read(**forced):
            paths.clear(); forcing.clear(); forcing.update(forced)
            with torch.no_grad():
                echo(model, 0, text, train=False, optimizer=None)
            model.End()
            path = paths[-1]
            reading = lambda field: field.evidence[:, 0, :8, 0].amax(0) > 0
            return path, reading(path.fields[0]['field']), reading(path.field_at_done())
        path, opened, done = read(looks=0)
        assert int(opened.sum()) == 4 and torch.equal(opened, done) and not path.decisions
        left = int((~opened).nonzero()[0, 0])
        path, opened_again, done = read(looks=1, order=[left])
        assert len(path.decisions) == 1 and int(path.decisions[0]['index'][0]) == left
        assert torch.equal(opened_again, opened)
        assert bool(done[left]) and bool(done[opened].all())
    finally:
        model.End()


@pytest.mark.slow
def test_g_what_a_look_gathers_pays_in_the_answer(tmp_path, monkeypatch, eager_reading):
    """A measurement, not a gate (plan §9.17.5, item 4): on a model whose
    running operators are ``attend`` and ``done`` and whose opening returns
    ``OPEN_READINGS`` readings (``architecture.openReadings``), the same
    input in and out, inputs of 8 and 16 of the 1.00 row's words. First,
    with no training, each input is read with 0, 1, 2, 4 and 8 looks forced
    (``attend`` taken at the first rounds, then ``done``; in the test only)
    on words the wide look left out, in order; printed: the looks taken,
    the answer's charge (``SentenceField.answer_charge`` of the whole input
    at its own place) and the share of the input's word bytes put back
    right by the single output (``Output.single_output``). Then a short
    run of the model's own training step with nothing forced; printed
    before and after: the charge, the looks the path takes and whether
    ``done`` is taken at the first round, and for each round of training
    the looks of the kept paths and of the explored ones."""
    import Output
    import WholePaths
    from SentenceLooks import Looks
    from AgeChart import chart
    from Assessment import begin_echo_lesson
    from SentenceField import answer_charge
    from test_item17_echo import echo
    from test_item17_places import nominate
    start = int.from_bytes(os.urandom(6), 'little')
    torch.manual_seed(start)
    began = time.time()
    k = int(os.environ.get('OPEN_READINGS', '4'))
    rounds = int(os.environ.get('ROUNDS', '3'))
    words = [case.text for case in next(cases for age, _, cases in chart() if age == 1.0)]
    lengths = (8, 16)
    inputs = [' '.join(words[(n + j) % len(words)] for j in range(n)) for n in lengths]
    model = running(tmp_path, monkeypatch, 'attend', words=16, width=128,
                    architecture={'openReadings': k})
    try:
        assert begin_echo_lesson(model) == ('done',)
        assert model._concept_owner().open_readings == k
        nominate(model, tuple(words) + tuple(inputs))
        supervise(model, monkeypatch, inputs)
        made, paths = {}, []
        single, run = Output.single_output, Looks.run

        def measured(model_, derivation, field):
            result = single(model_, derivation, field)
            made['answer'] = result
            return result

        def kept(self, *args, **kwargs):
            result = run(self, *args, **kwargs)
            paths.append(self)
            return result
        monkeypatch.setattr(Output, 'single_output', measured)
        monkeypatch.setattr(Looks, 'run', kept)
        forcing = forced_looks(monkeypatch)

        def spans_of(text):
            spans, place = [], 0
            for word in text.split():
                spans.append((place, place + len(word.encode('utf8'))))
                place = spans[-1][1] + 1
            return spans

        def read(index, text, *, train=False, optimizer=None):
            made.clear(); paths.clear()
            with torch.set_grad_enabled(train):
                echo(model, index, text, train=train, optimizer=optimizer)
            model.End()
            answer = made['answer']
            raw = torch.tensor(list(text.encode('utf8')))
            inside = torch.zeros(len(raw), dtype=torch.bool)
            for lo, hi in spans_of(text):
                inside[lo:hi] = True
            amounts = answer.byte_amounts[0:1].detach().float()
            right = float((answer.surface[0, 0, :len(raw)].long() == raw)[inside].float().mean())
            path = paths[-1]
            return dict(charge=float(answer_charge(model, amounts, text)[0]), right=right,
                        looks=len(path.decisions), done_first=[int(r['action'][0]) for r in path.rounds[:1]] == [1],
                        opened=path.fields[0]['field'])

        print()
        print(f'start {start} | openReadings {k}')
        print('n  | left out by the wide look | looks forced: (looks taken, charge, bytes right) for 0 / 1 / 2 / 4 / 8')
        for index, text in enumerate(inputs):
            n = len(text.split())
            forcing.clear(); forcing['looks'] = 0
            with torch.no_grad():
                wide = read(index, text)
            evidence = wide['opened'].evidence[:, 0, :n, 0].float().amax(0)
            left = [w for w in range(n) if float(evidence[w]) <= 0]
            cells = []
            for looks in (0, 1, 2, 4, 8):
                if looks > len(left):
                    cells.append('-')
                    continue
                forcing.clear(); forcing.update(looks=looks, order=left[:looks])
                with torch.no_grad():
                    seen = read(index, text)
                cells.append(f'({seen["looks"]}, {seen["charge"]:.4f}, {seen["right"]:.3f})')
            print(f'{n:<2} | {len(left)} of {n} | ' + ' / '.join(cells))
            # One untaught look (attend's own request, the round forced).
            forcing.clear(); forcing['looks'] = 1
            with torch.no_grad():
                untaught = read(index, text)
            path = paths[-1]
            look = path.fields[1]['field'].evidence[:, 0, :n, 0].float().amax(0)
            took = int(path.decisions[0]['index'][0])
            kept_words = [w for w in range(n) if w not in left]
            relation = ('lower' if untaught['charge'] < wide['charge'] else
                        'equal' if untaught['charge'] == wide['charge'] else 'higher')
            print(f'   one untaught look: took word {took} ({"left out" if took in left else "kept"}), '
                  f'its field on that word {float(look[took]):.4f}, greatest on a left-out word '
                  f'{max(float(look[w]) for w in left):.4f}, mean on the left-out '
                  f'{sum(float(look[w]) for w in left) / len(left):.4f} | the opening on a kept word: mean '
                  f'{sum(float(evidence[w]) for w in kept_words) / len(kept_words):.4f}, least '
                  f'{min(float(evidence[w]) for w in kept_words):.4f} | charge {untaught["charge"]:.4f} '
                  f'against {wide["charge"]:.4f} with none ({relation}), bytes right {untaught["right"]:.3f}')
        forcing.clear()

        def measure(label):
            rows = []
            for index, text in enumerate(inputs):
                with torch.no_grad():
                    rows.append(read(index, text))
            print(f'{label}: ' + ' | '.join(
                f'{len(text.split())} words: charge {row["charge"]:.4f}, bytes right {row["right"]:.3f}, '
                f'looks {row["looks"]}, done first {row["done_first"]}' for text, row in zip(inputs, rows)))
            return rows

        before = measure('before training')
        finish = WholePaths.finish
        finished = []

        def counted(*args, **kwargs):
            path = finish(*args, **kwargs)
            reading = path.attention_words
            finished.append(dict(A=float(path.parts[0, 2]), explored=path.draw is not None,
                looks=0 if reading is None else sum(1 for a in reading.actions[0].tolist() if a >= 0)))
            return path
        monkeypatch.setattr(WholePaths, 'finish', counted)
        optimizer = model.getOptimizer()
        for r in range(rounds):
            finished.clear()
            for index, text in enumerate(inputs):
                made.clear(); paths.clear()
                echo(model, index, text, train=True, optimizer=optimizer)
                model.End()
            first = [p for p in finished if not p['explored']]
            explored = [p for p in finished if p['explored']]
            mean = lambda values: round(sum(values) / len(values), 4) if values else None
            print(f' round {r + 1}: first paths {len(first)}, looks {[p["looks"] for p in first]}, '
                  f'mean A {mean([p["A"] for p in first])} | explored {len(explored)}, '
                  f'with a look {sum(1 for p in explored if p["looks"])}, '
                  f'mean A with a look {mean([p["A"] for p in explored if p["looks"]])}, '
                  f'with none {mean([p["A"] for p in explored if not p["looks"]])}')
        after = measure('after training')
        print(f'seconds {time.time() - began:.0f}')
        assert torch.isfinite(torch.tensor([[row['charge'] for row in rows] for rows in (before, after)])).all()
    finally:
        model.End()
