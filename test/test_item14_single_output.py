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


def running(tmp_path, monkeypatch, rules, *, words=8, width=32):
    """The small model of the looks' tests with only the operators
    ``rules`` running (the key ``rulesAvailable``), reading up to ``words``
    words in ``width`` bytes."""
    from test_compiled_word_chunk import _tiny_canonical_model
    import util
    monkeypatch.setattr(util, 'TheCompileBackend', 'none')
    model = _tiny_canonical_model(tmp_path, monkeypatch, word_buckets=str(words), input_width=width,
        concept_rows=64, training_overrides={'reconstructionPlacement': 'eager'},
        language_overrides={'rulesAvailable': rules})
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
    """On a training step of a sentence where a look is taken, the answer's
    cost has a gradient on the weights of ``RequestRead`` that is not zero.
    Printed beside it: the gradient on each weight, and on the two parts of
    the request itself (the concepts asked, and the place asked)."""
    import SentenceLooks
    import WholePaths
    from test_item17_echo import echo
    from test_item17_places import nominate
    model = running(tmp_path, monkeypatch, 'attend')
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
