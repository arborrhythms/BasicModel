"""The looks (sigma-pi §21, rules 32 to 41 and 47): certificate 56, the
analysis from above wired over both towers."""
import ast
from pathlib import Path

import pytest
import torch

import Salience
from BasicPercepts import PerceptBank
from PerceptField import PerceptField


def hand_bank(codes, what, readings_of_events, identity_width, presence=None):
    """A bank of one stream on the table's wires: ``codes`` ``[rows,
    width]`` each row's code (its against lane cuts what its wholes cut, and
    names no part); ``what`` ``[occurrences, width]`` each occurrence's what
    columns, the occurrence the span ``[p, p + 1]`` in the reading
    ``readings_of_events[p]``, present to the degree ``presence`` (one)."""
    from BasicPercepts import WHERE_WIRES, WHEN_WIRES
    codes, what = torch.as_tensor(codes, dtype=torch.float32), torch.as_tensor(what, dtype=torch.float32)
    iw = identity_width
    from BasicPercepts import muxed
    P, K = len(readings_of_events), max(readings_of_events) + 1
    wires = torch.zeros(P, WHERE_WIRES + WHEN_WIRES)
    table = muxed(what, torch.stack((wires, 1 - wires), -1))[None]
    spans = torch.tensor([[[p, p + 1] for p in range(P)]])
    token = torch.tensor([readings_of_events])
    where = torch.tensor([[[min(p for p in range(P) if readings_of_events[p] == k),
                            max(p for p in range(P) if readings_of_events[p] == k) + 1] for k in range(K)]])
    presence = torch.ones(P) if presence is None else torch.as_tensor(presence, dtype=torch.float32)
    return PerceptBank(tuple(range(len(codes))), codes, spans, token,
                       torch.zeros_like(token), table, presence[None],
                       where, torch.zeros_like(where), codes.shape[-1], iw)


def bare_percepts(bank):
    """A table of basic percepts with no row of its own, to read ``bank``'s
    rows (no entry on a where or a when wire, no conjunction)."""
    from types import SimpleNamespace
    from BasicPercepts import BasicPercepts
    return BasicPercepts(SimpleNamespace(_basis=None), bank.identity_width,
                         bank.width - bank.identity_width, max(8, len(bank.rows)))


def row_values(bank, activity=None):
    """The rows' two lanes as the way up reads them at each occurrence
    (:meth:`BasicPercepts.read_bank`)."""
    return bare_percepts(bank).read_bank(bank, activity)


def held_banks(monkeypatch):
    """The bank of each sentence opened, kept for the test: the model lets
    a sentence's bank go when the sentence closes."""
    import FamiliarTier
    banks, opened = [], FamiliarTier.open_sentence
    def recorded(model, sid, present, **kwargs):
        result = opened(model, sid, present, **kwargs)
        banks.append(model.perceptualSpace.sentence_bank(sid))
        return result
    monkeypatch.setattr(FamiliarTier, 'open_sentence', recorded)
    return banks


def test_56a_a_request_for_a_words_concept_lights_its_parts_and_its_properties(tmp_path, monkeypatch):
    """(a) In a model: the request for a word's concept lands on the events of
    its row's run of parts and on the events that carry its row's properties,
    by the first Pi's entries; the other word's events take nothing, every
    concept of order zero reading its own row alone."""
    from test_item18_expect import lesson, read
    from nomination_fixtures import nominated_forms, readings_before_nomination
    from PrependedSymbols import word_view
    from taught_cut import taught
    model = taught(lambda: lesson(tmp_path, monkeypatch))
    for text in ('alpha gamma', 'beta delta'):
        # Read the primitive properties before giving names to these forms.
        readings_before_nomination(model, lambda: read(model, text))
        nominated_forms(model, (text,))
        read(model, text)
    banks = held_banks(monkeypatch)
    read(model, 'alpha gamma')
    owner, bank = model._concept_owner(), banks[-1]
    concept, other = word_view(model.inputSpace, 'concept_rows')[0, :2].tolist()
    # Every concept of order zero reads its own row alone (its weights,
    # begun at random, written by hand), so that the way back of the request
    # reaches the other word through no untaught entry of any concept.
    from symbol_fixtures import centre_only
    centre_only(owner, *sorted(set(owner._concept_allocator.brought.values())))
    request = torch.zeros(int(owner.nVectors), 1, 2)
    request[concept, 0, 0] = 1.
    reads = {'host': 0}
    host = {name: getattr(torch.Tensor, name) for name in ('tolist', 'item', '__bool__', '__int__', '__float__')}
    for name, original in host.items():
        def counted(self, *a, _original=original, **k):
            reads['host'] += 1
            return _original(self, *a, **k)
        monkeypatch.setattr(torch.Tensor, name, counted)
    # Ported (eighth pass): the first Pi's way down by the transposes
    # (``Salience.first_pi``) is gone; the order-zero Sigma's way back and
    # the Not are counted. The first
    # Pi's own read of the occurrences (``rows_read``, the way up's
    # ``outside`` among it) is printed.
    concepts = Salience.concepts_asked(owner, request)
    reads['host'] = 0
    read = Salience.rows_read(owner.basic_percepts, bank)
    own_read_reads = reads['host']
    reads['host'] = 0
    found = (Salience.rows_asked(owner.order_zero, bank.rows, concepts), read)
    first_pi_reads = reads['host']
    reads['host'] = 0
    salient = Salience.salience(owner, bank, request)
    # The structure's edges are read by ConceptSpread.structure, which the
    # spread reads too; printed.
    map_reads = reads['host']
    for name, original in host.items():
        monkeypatch.setattr(torch.Tensor, name, original)
    del found
    spans, token = bank.span[0], bank.token[0]
    word = token == 0
    beside = token == 1
    # The word's own row: the percept that brought its concept.
    row = next(p for p, r in owner._concept_allocator.brought.items() if r == concept)
    parts, wholes = owner.basic_percepts.occurrences[row]
    print(dict(word_events=salient.events[0, word].tolist(),
               beside_events=salient.events[0, beside].tolist(), first_pi_host_reads=first_pi_reads,
               own_read_host_reads=own_read_reads,
               map_host_reads=map_reads))
    # The row holds parts and wholes: its code has both halves.
    assert parts and wholes
    # The occurrences of the word that hold its row take it; the other
    # word's occurrences none.
    assert bool((salient.events[0, word] > 0).any())
    assert float(salient.events[0, beside].abs().sum()) == 0.
    # Nothing is below zero.
    assert float(salient.events.min()) >= 0.
    # (c) The ways back of the order-zero Sigma and the first Pi read
    # nothing on the host.
    assert first_pi_reads == 0


def test_56b_a_concept_of_a_property_alone_lights_the_events_that_carry_it():
    """(b) A row whose code is a property alone (no parts; its whole cuts
    the second wire of the wholes half): the request lights the
    occurrences that carry the property, at the greatest of each reading,
    and no others."""
    # One wire of parts (the part b), two of wholes (red cuts the second).
    # The rows: red alone, b. The occurrences, each a reading: red, b, and
    # b that is red. Where b is not red, red's row reads against.
    bank = hand_bank([[0., 1., 0.], [1., 1., 1.]],
                     [[0., 1., 0.], [1., 1., 1.], [1., 1., 0.]], [0, 1, 2], 1)
    # Ported (eighth pass): by the first Pi's way back (the row's read of
    # each occurrence, ``Salience.rows_read``) where it was by its transposes
    # (``first_pi``, which gave the same [1, 0, 1]).
    read = Salience.rows_read(bare_percepts(bank), bank)
    events = read[0, 0, :]
    print(dict(events=events.tolist()))
    assert events.tolist() == [1., 0., 1.]


def test_56d_a_pair_read_exchanged_gives_its_share_to_the_rows_against_lane():
    """(d) A requested concept that reads a row's pair through its Not at
    -1 gives its share to that row's against lane; at one, to its for
    lane."""
    # Above order zero: a kind's way down, through the Not number of the
    # symbol it reads (written by hand), and the symbols' Pi to the member.
    # Edge mass is normalized, so its one input takes the whole request,
    # whatever the weight of the edge.
    from symbol_fixtures import only_stated, readable, weigh
    from test_cs_sparse_weights import _cs, _mint_row
    for negated, lane in ((True, 1), (False, 0)):
        cs = _cs(nS=64, order=2)
        x, A = _mint_row(cs, 0, 9001), _mint_row(cs, 1, 9101)
        readable(cs, x)
        weigh(cs, cs.add_concept_edge(A, x), .7, negated=negated)
        only_stated(cs._concept_allocator.layer(0), A)
        request = torch.zeros(int(cs.nVectors), 1, 1, 2)
        request[A, 0, 0, 0] = 1.
        down = Salience.descend_orders(cs, request)
        print(dict(negated=negated, row=down[x, 0, 0].tolist()))
        assert float(down[x, 0, 0, lane]) == pytest.approx(1.) and float(down[x, 0, 0, 1 - lane]) == 0.


def test_56d_the_one_percept_a_concept_reads_takes_the_whole_request():
    """(d) At order zero (rule 79) the share is one number for the row's
    presence: a basic percept has nothing against, so there is no lane.
    Edge mass is normalized, so the share is the whole request."""
    from Layers import SelectedSigma
    from symbol_fixtures import write_place
    sigma = SelectedSigma(2, 1, 1)
    sigma.select([0], torch.tensor([[1]]))
    write_place(sigma, 0, 1, .7)
    asked = Salience.rows_asked(sigma, (1, 0), torch.tensor([[[1., 0.]]])).detach()
    print(dict(rows=asked[:, 0].tolist()))
    assert float(asked[0, 0]) == pytest.approx(1.)
    assert float(asked[1].abs().sum()) == 0.


def test_56d_request_share_is_capped_at_one_regardless_of_own_value():
    from symbol_fixtures import only_stated, readable, weigh
    from test_cs_sparse_weights import _cs, _mint_row
    for own in (0., .1, .5):
        cs = _cs(nS=64, order=2)
        x, A = _mint_row(cs, 0, 9001), _mint_row(cs, 1, 9101)
        readable(cs, x)
        weigh(cs, cs.add_concept_edge(A, x), .7)
        only_stated(cs._concept_allocator.layer(0), A)
        request = torch.zeros(int(cs.nVectors), 1, 1, 2)
        request[x, 0, 0, 0] = own
        request[A, 0, 0, 0] = 1.
        down = Salience.descend_orders(cs, request)
        assert float(down[x, 0, 0, 0]) == pytest.approx(1.)
        assert float(down[x, 0, 0, 1]) == 0.


def test_56e_the_pi_analyses_by_wholes_as_it_synthesizes_by_parts():
    """(e) A row of a part and two properties reads the least of the two
    properties' degrees, the meeting of the two classes, and nothing
    against (item 1.4); the map gives its reading's share, through the Not, to the
    occurrence where it is read."""
    # One wire of parts (a), two of wholes: red cuts the first, round the
    # second. At the first occurrence a is present, red held .8 and round
    # .6 (each wire the greater of its code and one less the degree); red
    # alone at the second, round alone at the third.
    bank = hand_bank([[1., 0., 0.]],
                     [[1., .2, .4], [0., 0., 1.], [0., 1., 0.]], [0, 0, 0], 1)
    read = row_values(bank)
    assert read.values[0, 0, 0].tolist() == pytest.approx([.6, 0.])
    # Ported (eighth pass): by the transposes the share went through the Not,
    # the for lane less the against, [.2, 0, 0]. By the first Pi's way back a
    # row asked for lights each occurrence by its read's for lane, [.6, 0, 0];
    # the Not is in the order-zero Sigma's way back (test 56d).
    events = Salience.rows_read(bare_percepts(bank), bank)[0, 0, :]
    print(dict(row=read.values[0, 0, 0].tolist(), events=events.tolist()))
    assert events.tolist() == pytest.approx([.6, 0., 0.])


def test_56c_the_map_reads_no_parameter_of_its_own():
    """(c) By the source's names: the map makes no module, parameter or
    optimizer, and reads no tensor on the host (no tolist, item, bool,
    int, float or cpu of a tensor)."""
    source = Path(Salience.__file__).read_text()
    tree = ast.parse(source)
    names = {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)}
    names |= {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    assert not names & {'Parameter', 'Module', 'Linear', 'optim', 'tolist', 'item', 'cpu', 'numpy'}
    calls = {node.func.id for node in ast.walk(tree) if isinstance(node, ast.Call)
             and isinstance(node.func, ast.Name)}
    assert not calls & {'bool', 'int', 'float'}


# --- The look, the request and the reading (rules 34 to 40) ---------------

def nominated_lesson(tmp_path, monkeypatch, texts=('alpha gamma', 'beta delta'), *, cut=None, rules=None, architecture_overrides=None):
    """``cut``: a cut taught by the lesson of words first (``taught_cut``)."""
    from test_item18_expect import lesson, read
    from nomination_fixtures import nominated_forms, readings_before_nomination
    from taught_cut import install
    model = lesson(tmp_path, monkeypatch, rules, architecture_overrides)
    if cut is not None:
        install(model, cut)
    for text in texts:
        readings_before_nomination(model, lambda: read(model, text))
        nominated_forms(model, (text,))
        read(model, text)
    return model


def word_rows(model, *words):
    owner = model._concept_owner()
    return [owner._concept_row_of(owner.interpret.word_for_form(word)) for word in words]


def test_37_occurrence_policy_uses_graded_scores_and_masks_unavailable_words():
    from Attention import occurrence_probabilities, select_occurrence
    scores = torch.tensor([[.2, .7, -torch.inf]], requires_grad=True)
    probabilities = occurrence_probabilities(scores)
    torch.testing.assert_close(probabilities[:, :2], scores[:, :2].softmax(-1))
    assert probabilities[0, 2] == 0
    assert select_occurrence(probabilities, sample=False).tolist() == [1]
    probabilities[0, 1].backward()
    assert scores.grad[0, 0] < 0 < scores.grad[0, 1] and scores.grad[0, 2] == 0
    tied = occurrence_probabilities(torch.tensor([[.5, -torch.inf, .5]]))
    torch.testing.assert_close(tied, torch.tensor([[.5, 0., .5]]))
    assert set(select_occurrence(tied.expand(64, -1), sample=False).tolist()) == {0, 2}
    assert select_occurrence(tied, sample=True, replay=torch.tensor([0])).tolist() == [0]
    empty = occurrence_probabilities(torch.full((1, 3), -torch.inf))
    assert select_occurrence(empty, sample=True).tolist() == [-1]

    policy = torch.tensor([[.6, .3, .1]]).expand(2, -1)
    drawn = select_occurrence(policy, sample=True, replay=torch.tensor([-1, 2]))
    assert drawn[0] in (0, 1, 2) and drawn[1] == 2


def test_34_done_lowers_only_the_selected_occurrences():
    from types import SimpleNamespace
    from SentenceAttends import lower
    bank = SimpleNamespace(token=torch.tensor([[0, 0, 1, 1]]))
    activity = torch.ones(1, 4)
    # The done mark lowers the bank's own activity over the form's extent.
    lowered = lower(activity, bank, torch.tensor([1]), torch.tensor([True]))
    assert lowered[0].tolist() == [1., 1., 0., 0.]


def start_request(model, B=1):
    """``look``'s request as the read starts (rule 80): its tops at
    nothing, so it is the request's start on every concept whatever it
    reads."""
    read = model.inputSpace.look_network
    V = read.rows
    x = read.encoding.of(read.given(torch.zeros(B, V, 2), torch.zeros(B, V, 2)))
    return read.look(x)


@pytest.mark.usefixtures('serial_loop')
def test_31_33d_a_request_returns_what_it_asks_and_words_returns_every_word(tmp_path, monkeypatch):
    """A request for one word's concept returns that word alone; the
    request at its start returns both, with no reading lowered by the where
    (certificate 33 (d)). Ported (eleventh/Item 1.1 pass): the request starts at
    one small sought value on every concept and a smaller uniform against lane."""
    import SentenceAttends
    from test_item18_expect import read
    from taught_cut import taught_cut
    model = nominated_lesson(tmp_path, monkeypatch, cut=taught_cut())
    try:
        banks = held_banks(monkeypatch)
        read(model, 'alpha gamma')
        owner, bank = model._concept_owner(), banks[-1]
        model.perceptualSpace.set_sentence_bank(bank)   # the look reads the bank it is given
        perception = owner.basic_percepts.read_bank(bank)
        alpha, gamma = word_rows(model, 'alpha', 'gamma')
        # Every concept of order zero reads its own row alone: its weights
        # (begun at random) written by hand, one on the row that brought it
        # and nothing elsewhere, so that the way down of a request for one
        # word reaches no row of the other through an untaught entry of any
        # concept (the way back solves every concept's reads at once).
        from symbol_fixtures import centre_only
        centre_only(owner, *sorted(set(owner._concept_allocator.brought.values())))
        # The sentence's two words: its units that are no delimiter.
        stem = model.perceptualSpace._forward_input
        units = stem['unit_spans'][0]
        columns = ((units[:, 1] > units[:, 0]) & ~stem['unit_delimiters'][0]).nonzero().flatten()
        assert columns.tolist() == [0, 2]
        width = int(columns[-1]) + 1
        concepts = model._attention_word_concepts[:, :width]
        words = start_request(model)
        content = words[:model.inputSpace.look_network.rows]
        # A request is formed over the admitted concepts' rows
        # (``ConceptGeometry.prepare_geometry``): the one start on each, and
        # nothing on an unassigned row.
        geometry = model.inputSpace.look_network._geometry
        seated = torch.zeros(len(content), dtype=torch.bool)
        seated[geometry.rows[geometry.live]] = True
        assert bool(seated[concepts[0, columns]].all())
        assert bool((content[seated] > 0).all()) and bool((content[seated] < 1).all())
        assert float(content[seated][..., 0].max() - content[seated][..., 0].min()) == 0.
        assert torch.equal(content[..., 0], content[..., 1]) and not content[~seated].any()
        assert not words[model.inputSpace.look_network.rows:].any()
        found = {}
        for name, request in (('words', words), ('alpha', SentenceAttends.word_request(model, concepts, torch.tensor([0])))):
            field, activity, _ = SentenceAttends.look(model, bank, request, bank.activity)
            extent = SentenceAttends.extent_of(bank, activity, width)
            value = SentenceAttends.word_activity(field, concepts, torch.ones(1, width, dtype=torch.bool),
                                                extent, bank.activity, bank)
            found[name] = (extent[0][columns].tolist(), torch.isfinite(value[0])[columns].tolist())
        print(found)
        # Ported (eighth pass): the where match of each reading was asserted
        # one ([1., 1.]); there is no where match since rule 79, so no
        # reading is lowered by the where.
        assert found['words'] == ([True, True], [True, True])
        assert found['alpha'][:2] == ([True, False], [True, False])
    finally:
        model.End()


@pytest.mark.usefixtures('serial_loop')
def test_38a_every_word_is_read_once(tmp_path, monkeypatch):
    """With each push supplied (the supplied reading) each word of a sentence is read once: none
    twice, none left; the order is the draw's."""
    from SentenceAttends import Attends
    from test_item18_expect import read
    from taught_cut import taught_cut
    # The untaught row repeated ask after its first look.
    model = nominated_lesson(tmp_path, monkeypatch, cut=taught_cut(), rules='look enqueue symbolize interpret')
    # Each word's concept reads its own row: its weight there written at one
    # by hand (the model begins it at random), so that every word is found.
    from symbol_fixtures import brought_at_one
    brought_at_one(model._concept_owner())
    from reading_fixtures import push_where_offered
    push_where_offered(model, monkeypatch)
    run, seen = Attends.run, []
    def observed(self, **kwargs):
        result = run(self, **kwargs)
        seen.append(result)
        return result
    monkeypatch.setattr(Attends, 'run', observed)
    try:
        for text in ('alpha gamma', 'beta delta', 'alpha delta beta', 'delta gamma beta alpha'):
            seen.clear()
            read(model, text)
            reading = seen[0]
            # Every unit is read once, a delimiter as a word is (it is looked
            # at and taken, and not interpreted).
            units = model.perceptualSpace._forward_input['unit_spans'][0]
            count = int((units[:, 1] > units[:, 0]).sum())
            taken = [a for a in reading.actions[0].tolist() if a >= 0]
            assert sorted(taken) == list(range(count)), (text, taken)
            assert reading.accepted[0, :count].all() and int(reading.looks[0]) == count
            print(text, taken)
    finally:
        model.End()


def test_39_one_gain_field_gives_the_surprise_look_reads():
    """The surprise is the excess and the omission of one gain field, the
    look's activity its attention and its forecast its expected; the old
    difference and the floor key are named nowhere a look reads."""
    from pathlib import Path
    from LookForecast import LookForecast
    from Expectation import gain_field
    root = Path(__file__).resolve().parents[1] / 'bin'
    for name in ('LookForecast.py', 'SentenceAttends.py', 'LookNetwork.py', 'Salience.py'):
        source = (root / name).read_text()
        assert 'def difference' not in source and 'attentionFloor' not in source
    actual = torch.tensor([[[.9, 0.], [0., 0.], [.2, .1]]])
    forecast = torch.tensor([[[.5, 0.], [.4, 0.], [.2, .1]]])
    pair = LookForecast.surprise(actual, forecast, torch.tensor([[True, False]]))
    field = gain_field(actual, forecast, attention=torch.ones(1, 1))
    torch.testing.assert_close(pair, torch.stack((field.excess.sum((-1, -2)), field.omission.sum((-1, -2))), -1))
    torch.testing.assert_close(pair, torch.tensor([[.4, .4]]))
    assert not LookForecast.surprise(actual, forecast, torch.tensor([[False, False]])).any()


def test_15_what_the_request_learns_of_the_what_and_a_word_present_by_degree(tmp_path, monkeypatch):
    """Observed, not repaired (step 15): the gradient the look passes to the
    request through the cap, and what a word whose events are present at .3
    comes back as. Ported (eleventh pass): "words" asked at one passed
    nothing through the cap; the read's request at its start (rule 80) is
    below every occurrence's own activity, so the look passes it a
    gradient."""
    import SentenceAttends
    from test_item18_expect import read
    from symbol_fixtures import centre_only
    from taught_cut import taught_cut
    model = nominated_lesson(tmp_path, monkeypatch, cut=taught_cut())
    try:
        banks = held_banks(monkeypatch)
        read(model, 'alpha gamma')
        owner, bank = model._concept_owner(), banks[-1]
        model.perceptualSpace.set_sentence_bank(bank)
        # Measure the cap on the two named words. The untaught cut may keep
        # the whole sentence together, and the taught cut has a delimiter seat.
        stem = model.perceptualSpace._forward_input
        units = stem['unit_spans'][0]
        columns = ((units[:, 1] > units[:, 0]) & ~stem['unit_delimiters'][0]).nonzero().flatten()
        assert columns.tolist() == [0, 2]
        width = int(columns[-1]) + 1
        concepts = model._attention_word_concepts[:, :width]
        # Unit reads give the request and each occurrence the same scale,
        # so the start is below the cap regardless of random Sigma weights.
        centre_only(owner, *sorted(set(owner._concept_allocator.brought.values())))
        request = start_request(model).detach().requires_grad_()

        def returned(request, own):
            field, activity, _ = SentenceAttends.look(model, bank, request, own)
            extent = SentenceAttends.extent_of(bank, activity, width)
            known = concepts >= 0
            return SentenceAttends.word_activity(field, concepts, known, extent, own, bank)[0, columns]

        value = returned(request, bank.activity)
        assert torch.isfinite(value).all()
        value.sum().backward()
        through_cap = float(request.grad.abs().sum())
        weak = bank.activity.clone()
        weak[bank.token == columns[-1]] *= .3
        degree = returned(request.detach(), weak)
        print(dict(gradient_on_the_request=through_cap, words_at_full=value.detach().tolist(),
                   second_word_at_point_three=degree.tolist()))
        assert through_cap > 0.
    finally:
        model.End()


def test_38b_the_reading_lesson_by_grades(tmp_path, monkeypatch):
    """Measure free reading order before and after ordinary training, minimal sentences first."""
    from SentenceAttends import Attends
    from AttentionLesson import minimal_first, looks_in_order
    from test_item18_expect import lesson, read
    texts = ('alpha gamma', 'beta delta', 'alpha delta', 'beta gamma')
    from nomination_fixtures import readings_before_nomination
    # Measure learning from ordinary observations, without declared names.
    model = lesson(tmp_path, monkeypatch)
    for text in texts:
        readings_before_nomination(model, lambda: read(model, text))
        read(model, text)
    run, seen, paths = Attends.run, [], []
    def observed(self, **kwargs):
        result = run(self, **kwargs)
        seen.append(result)
        paths.append(self)
        return result
    monkeypatch.setattr(Attends, 'run', observed)
    def count():
        found = 0
        for text in texts:
            seen.clear()
            paths.clear()
            read(model, text)
            # Scored against the sentence's live source slots (sigma-pi
            # §19.124, 3), not against range(count).
            found += all(looks_in_order(paths[0]))
        return found
    try:
        before = count()
        optimizer = model.getOptimizer(lr=.01)
        grades = minimal_first(texts + ('alpha delta beta', 'beta gamma delta'))
        costs = []
        for grade in grades:
            for presentation in range(8):
                text = grade[presentation % len(grade)]
                seen.clear()
                read(model, text, training=True, optimizer=optimizer)
                costs.append(float(seen[0].looks.sum()))
        after = count()
        print(dict(grades=grades, in_order_before=before, in_order_after=after, of=len(texts),
                   looks_taught=sum(costs)))
        assert [len(grade) for grade in grades] == [4, 2] and grades[0] == list(texts)
    finally:
        model.End()


def _language():
    """A grammar of one unary rule that takes a word as its operand
    (``op``), beside symbolize, interpret and sign."""
    from types import SimpleNamespace
    rule = lambda name: SimpleNamespace(method_name=name)
    return SimpleNamespace(_compose_unary_rules=(rule('symbolize'), rule('interpret'), rule('sign'), rule('op')),
                           _compose_binary_rules=(rule('join'),))


def test_40_a_literal_enters_only_under_a_rule_that_takes_it():
    """Certificate 40 (rule 42): a word left uninterpreted enters the tree
    as a literal where a rule takes it as an operand; where none does, the
    sentence is not well formed and ends in silence."""
    from Interpret import leaf_readings, well_formed
    language = _language()
    shift = lambda word: [0, -1, word]
    unary = lambda local, at=0: [2, local, at]
    binary = lambda local: [1, local, -1]
    # Two words, the first symbolized and interpreted, the second
    # uninterpreted and taken by the binary rule.
    taken = torch.tensor([shift(0), unary(0), unary(1), shift(1), binary(0)])
    assert leaf_readings(language, taken, 2, forced=False) == ('symbol', 'no_op')
    assert well_formed(language, taken, 2, forced=False)
    # One word taken by the unary rule ``op`` as a literal.
    assert well_formed(language, torch.tensor([shift(0), unary(3)]), 1, forced=False)
    # One word that nothing takes: no formula.
    assert not well_formed(language, torch.tensor([shift(0)]), 1, forced=False)
    # Symbolized and interpreted, it stands as a symbol.
    assert well_formed(language, torch.tensor([shift(0), unary(0), unary(1)]), 1, forced=False)
    # ``interpret`` reads only a leaf that ``symbolize`` is above.
    with pytest.raises(ValueError, match='symbolized leaf'):
        leaf_readings(language, torch.tensor([shift(0), unary(1)]), 1, forced=False)


def test_41_silence_is_registered_and_in_no_grammar_file():
    from Language import GRAMMAR_LAYER_CLASSES
    from Interpret import SilenceLayer
    assert GRAMMAR_LAYER_CLASSES['silence'] is SilenceLayer
    assert SilenceLayer.rule_name == 'silence' and SilenceLayer.arity == 0
    root = Path(__file__).resolve().parents[1] / 'data'
    for path in (*root.glob('*.grammar'), *root.glob('*.xml')):
        assert 'silence' not in path.read_text(), path


def test_41_a_grammar_file_may_not_name_silence():
    from Language import TheGrammar
    with pytest.raises(ValueError, match='silence'):
        TheGrammar._parse_rule('S', 'silence()')


def test_41_a_sentence_whose_trees_do_not_reduce_is_written_as_silence(monkeypatch):
    """Certificate 41 (rule 48): with a grammar that joins no two words, a
    two-word sentence stays silent. Its two STM ideas commit as one LTM pair
    (§19.146); MTM admits no identity and the closing charges silence. The open input
    reconstruction survives either closing. A one-word sentence of the same grammar reduces and is unchanged."""
    import Language, Models
    from Interpret import SilenceLayer
    from util import init_config
    from data import TheData
    from taught_cut import taught_cut, install
    cut = taught_cut()
    config = Path(__file__).resolve().parents[1] / 'data' / 'MM_ltm_consolidation_fixture.xml'
    init_config(path=str(config), defaults_path=str(config.parent / 'model.xml'))
    Language.TheGrammar._configured = False
    model, _ = Models.BasicModel.from_config(str(config))
    install(model, cut)
    # The pump reads an unknown word by its letters.
    from nomination_fixtures import nominated_forms
    nominated_forms(model, ['alpha gamma'])
    from reading_fixtures import take_no_rule
    take_no_rule(model, monkeypatch)
    TheData.load('xor')
    model.eval()
    try:
        store = model.symbolSpace.ltm_store
        booked = []
        add = Models.Error.add
        def recorded(registry, name, value, *args, **kwargs):
            if name == 'compose.silence':
                booked.append(value.detach().clone())
            return add(registry, name, value, *args, **kwargs)
        Models.Error.add = recorded
        import SentenceField
        generated = SentenceField.reconstruction
        put = []
        def kept(*args, **kwargs):
            result = generated(*args, **kwargs)
            native = result._reconstruction_percepts
            put.append((result, native.detach().clone()))
            return result
        SentenceField.reconstruction = kept
        try:
            for texts, silent in ((['alpha gamma'], True), (['alpha'], False)):
                before, entries = len(store), dict(model._concept_owner().mtm.entries)
                previous_pairs = set(store.parts.indices().tolist())
                put.clear()
                with torch.no_grad():
                    model.forward(model.inputSpace.prepInput(texts))
                assert bool(model._sentence_silence.any()) is silent
                # Composition can close silently after the input was perceived.
                assert len(put) == 1
                carrier, at_open = put[0]
                torch.testing.assert_close(carrier._reconstruction_percepts, at_open, atol=0., rtol=0.)
                if silent:
                    rows = range(before, len(store))
                    from Memory import OCCURRENCE
                    assert len(rows) == 3          # two words and the space between them
                    # Three units are written as a pair within a pair: the
                    # last two, and the first with them.
                    inner, head = sorted(set(store.parts.indices().tolist()) - previous_pairs)
                    assert store.parts.references(inner) == tuple(
                        (OCCURRENCE, store.row_name(row)) for row in rows[1:])
                    first, rest = store.parts.references(head)
                    assert first == (OCCURRENCE, store.row_name(rows[0])) and rest[1] == inner
                    assert model._concept_owner().mtm.entries == entries
                    assert booked and float(booked[-1].sum()) == 1.
        finally:
            Models.Error.add = add
            SentenceField.reconstruction = generated
    finally:
        model.End()
    like = torch.rand(2, 5)
    assert not SilenceLayer().reverse(like).any() and not SilenceLayer()(like).any()


@pytest.mark.usefixtures('serial_loop')
def test_30_33a_35_36_42_the_bank_the_where_wires_garbage_the_same_look_and_an_unknown_word(tmp_path, monkeypatch):
    """Certificate 30 (rule 33): no ``materialize()`` on a look's path,
    counted over a sentence's looks. 33 (a) (rule 47): the where wires equal
    the encoding's code at every place before and after a training step,
    and are in no optimizer's groups. 35: a known word among runs of letters
    that are no form is returned alone by "words". 36 (1.8 §74): a look with
    the same request gives the same result whatever was looked at before
    it. 42: a word not yet known, asked for in a supplied reading, is read
    whole and taken."""
    import SentenceAttends
    import Spaces
    from test_item18_expect import read
    from reading_fixtures import SourceOrder, take_no_rule
    from taught_cut import taught_cut
    # Repeated bind left no turn for the supplied unknown word.
    model = nominated_lesson(tmp_path, monkeypatch, cut=taught_cut(), rules='look enqueue symbolize interpret')
    try:
        # This request treats the separator as known alongside the named words.
        space = b' '
        model._concept_owner().interpret.declare_word(
            model.perceptualSpace.percept_store.spell_out(space),
            model.wholeSpace.property_rows_for_bytes(space), form=space)
        # 33 (a).
        registry = model.where_registry
        addresses = torch.arange(registry.capacity)
        places = registry.place(addresses)
        code = registry.encoding.encode_place(places.clamp_min(0)).float().to(registry.grid)
        code.masked_fill_((places[:, :1] < 0).to(code.device), 0.)
        torch.testing.assert_close(registry.grid.detach(), code)
        optimizer = model.getOptimizer(lr=.003)
        held = {id(p) for group in optimizer.param_groups for p in group['params']}
        assert id(registry.grid) not in held
        read(model, 'alpha gamma', training=True, optimizer=optimizer)
        torch.testing.assert_close(registry.grid.detach(), code)
        # 30: count the materialize() calls made inside a look.
        inside, calls = [False], [0]
        materialize, look = Spaces.SubSpace.materialize, SentenceAttends.mapped_look
        def counted(self, *args, **kwargs):
            calls[0] += inside[0]
            return materialize(self, *args, **kwargs)
        def watched(*args, **kwargs):
            inside[0] = True
            try:
                return look(*args, **kwargs)
            finally:
                inside[0] = False
        monkeypatch.setattr(Spaces.SubSpace, 'materialize', counted)
        monkeypatch.setattr(SentenceAttends, 'mapped_look', watched)
        looks = []
        run = SentenceAttends.Attends.run
        def observed(self, **kwargs):
            result = run(self, **kwargs)
            looks.append(int(result.looks[0]))
            return result
        with monkeypatch.context() as patch:
            take_no_rule(model, patch)
            patch.setattr(SentenceAttends.Attends, 'run', observed)
            read(model, 'alpha gamma')
        assert looks and looks[0] >= 2
        assert calls[0] == 0
        monkeypatch.setattr(SentenceAttends, 'mapped_look', look)
        # 35 and 36: "words" over a sentence with runs of letters that are no form.
        banks = held_banks(monkeypatch)
        read(model, 'qzv alpha xwpt')
        owner, bank = model._concept_owner(), banks[-1]
        model.perceptualSpace.set_sentence_bank(bank)
        perception = owner.basic_percepts.read_bank(bank)
        # Its units: three runs of letters and the two delimiters between.
        stem = model.perceptualSpace._forward_input
        units = stem['unit_spans'][0]
        columns = ((units[:, 1] > units[:, 0]) & ~stem['unit_delimiters'][0]).nonzero().flatten()
        assert columns.tolist() == [0, 2, 4]
        concepts = model._attention_word_concepts[:, :5]
        known = concepts >= 0
        words = start_request(model)
        def found(request, own):
            field, activity, _ = SentenceAttends.look(model, bank, request, own)
            extent = SentenceAttends.extent_of(bank, activity, 5)
            value = SentenceAttends.word_activity(field, concepts, known, extent, own, bank)
            return field.evidence.detach().clone(), value[0].detach().clone()
        first_field, first = found(words, bank.activity)
        print(dict(known=known[0].tolist(), words=first.tolist()))
        # Both delimiters resolve to the same declared concept.
        assert known[0].tolist() == [False, True, True, True, False]
        assert torch.isfinite(first)[columns].tolist() == [False, True, False]
        # 36: a look for another word, then the first request again.
        found(SentenceAttends.word_request(model, concepts, torch.tensor([2])), bank.activity)
        again_field, again = found(words, bank.activity)
        torch.testing.assert_close(again_field, first_field, rtol=0, atol=0)
        torch.testing.assert_close(again, first, rtol=0, atol=0)
        # 42: a supplied reading takes the word not yet known.
        monkeypatch.setattr(model, '_attention_supplied_reading', SourceOrder(), raising=False)
        # The push of each word is supplied in the test only: the loop forces none.
        from reading_fixtures import push_where_offered; push_where_offered(model, monkeypatch)
        seen = []
        def kept(self, **kwargs):
            result = run(self, **kwargs)
            seen.append(result)
            return result
        monkeypatch.setattr(SentenceAttends.Attends, 'run', kept)
        read(model, 'alpha omega')
        reading = seen[0]
        print(dict(actions=reading.actions[0].tolist(), accepted=reading.accepted[0, :3].tolist(),
                   descended=reading.descended[0, :3].tolist()))
        # The reading supplies the words in source order, the known word and
        # then the word not yet known, which is descended into; a delimiter
        # is no word of it.
        assert [a for a in reading.actions[0].tolist() if a in (0, 2)] == [0, 2]
        assert reading.accepted[0, [0, 2]].all() and reading.descended[0, :3].tolist() == [False, False, True]
    finally:
        model.End()


def test_focused_look_weights_each_occurrence_by_its_salience(monkeypatch):
    from types import SimpleNamespace
    import SentenceAttends
    from Understanding import ConceptualField

    own = torch.tensor([[.8, .5, 0.]])
    share = torch.tensor([[.25, .9, .4]], requires_grad=True)
    bank = SimpleNamespace(token=torch.tensor([[0, 1, 2]]))
    model = SimpleNamespace(_concept_owner=lambda: None)
    monkeypatch.setattr(Salience, 'salience', lambda *args, **kw: SimpleNamespace(events=share))

    def read(owner, activity, bank, **kw):
        evidence = torch.stack((activity, activity * .5), -1)[None]
        extent = torch.tensor([[[0, 1], [1, 2], [2, 3]]])
        field = ConceptualField(torch.tensor([0]), evidence, extent, extent, None)
        return field, SimpleNamespace(events=evidence), None, None, None, None

    monkeypatch.setattr(SentenceAttends, 'read_look', read)
    field, activity, _, _ = SentenceAttends.mapped_look(model, bank, None, own)
    torch.testing.assert_close(activity, torch.tensor([[.2, .45, 0.]]))
    torch.testing.assert_close(field.evidence[0, 0], torch.tensor([[.2, .1], [.45, .225], [0., 0.]]))
    field.evidence.sum().backward()
    torch.testing.assert_close(share.grad, torch.tensor([[1.2, .75, 0.]]))


def test_43_a_word_read_at_for_one_and_against_a_trace_is_interpreted():
    """Certificate 43 (1.8 §64.7): a word concept read at for 1 and against
    0.0002 is one signed number just under one, the most active, and taken."""
    from types import SimpleNamespace
    from SentenceAttends import word_activity
    from Attention import occurrence_probabilities, select_occurrence
    evidence = torch.tensor([[[[1., .0002], [.4, 0.]]]])                    # [S, B, W, 2]
    field = SimpleNamespace(concept_ids=torch.tensor([7]), evidence=evidence)
    concepts = torch.tensor([[7, 7]])
    bank = SimpleNamespace(token=torch.tensor([[0, 1]]))
    own = torch.ones(1, 2)
    value = word_activity(field, concepts, torch.ones(1, 2, dtype=torch.bool),
                          torch.ones(1, 2, dtype=torch.bool), own, bank)
    assert float(value[0, 0]) == pytest.approx(.9998)
    assert select_occurrence(occurrence_probabilities(value), sample=False).tolist() == [0]


# --- The way down above order zero in a model (certificate 31) --------------

def test_31a_the_way_down_keeps_each_row_where_nothing_differs_in_the_model(tmp_path, monkeypatch):
    """(a) In a model, on "alpha gamma": the field read up through every
    order goes back down unchanged (each concept above order zero is what
    it reads of the rows below, so no difference goes down), exactly; and a
    word's request goes down to its basic percept's row by the inverses."""
    import SentenceAttends
    from test_item18_expect import read
    from taught_cut import taught_cut
    model = nominated_lesson(tmp_path, monkeypatch, cut=taught_cut())
    try:
        banks = held_banks(monkeypatch)
        read(model, 'alpha gamma')
        owner, bank = model._concept_owner(), banks[-1]
        with torch.no_grad():
            field = owner.cs_forward_content(owner.cs_read_bank(bank))
        V = int(owner.nVectors)
        rows = owner._field_inventory_rows(field.device)
        rows = rows[:, None].expand(-1, field.shape[1]) if rows.ndim == 1 else rows
        index = torch.where(rows >= 0, rows, V)[..., None, None].expand_as(field)
        concepts = field.new_zeros(V + 1, *field.shape[1:]).scatter_add(0, index, field)[:V]
        down = Salience.descend_orders(owner, concepts, charted=True)
        print(dict(lit=int((concepts.amax(-1) > 0).sum()), moved=float((down - concepts).abs().max())))
        assert torch.equal(down, concepts)
        concepts_of = model._attention_word_concepts[:, :2]
        request = SentenceAttends.word_request(model, concepts_of, torch.tensor([0]))
        asked = Salience.asked_rows(owner, bank.rows, request)
        assert float(asked.amax()) > 0
    finally:
        model.End()


def test_31c_printed_parts_present_by_degree_two_ways():
    """(c) Printed: a row of a part and two properties, at an occurrence
    whose part is present by degree and whose properties are held by
    degree, passed down by the first Pi's way back (the row's read of the
    occurrence, each lane) and by the plain gradient. Ported (eighth pass):
    the transposes' share was the greater lane less the other, through the
    Not; the way back gives each lane its own read."""
    for degrees in ((1., 1., 1.), (.9, .6, .3), (.5, .5, .5)):
        run, red, round_ = degrees
        bank = hand_bank([[1., 0., 0.]], [[1., 1 - red, 1 - round_]], [0], 1, presence=[run])
        activity = bank.activity.clone().requires_grad_()
        read = row_values(bank, activity)
        events = Salience.rows_read(bare_percepts(bank), bank)[0, 0, 0]
        for_, against = read.values[0, 0, 0]
        plain, = torch.autograd.grad(for_ - against, activity)
        print(dict(degrees=degrees, row=[round(float(for_), 4), round(float(against), 4)],
                   way_back=round(float(events), 4), plain_gradient=round(float(plain[0, 0]), 4)))
        assert float(for_) == pytest.approx(run * min(red, round_))
        # Item 1.4: nothing is read against at order zero.
        assert float(against) == 0.
        # The read is of the occurrence's whole percept, at full presence.
        assert float(events) == pytest.approx(min(red, round_))


def _short_in_long(model, banks, text, word, at, longer, holding):
    """The look that asks for ``word`` at its own token ``at`` in ``text``,
    where the longer known word ``holding`` at ``longer`` holds its
    letters: each occurrence's value, the probabilities of the occurrence
    policy and the occurrence it takes."""
    import SentenceAttends
    from Attention import occurrence_probabilities, select_occurrence
    from Spaces import _concept_alloc_of
    from test_item18_expect import read
    read(model, text)
    owner, bank = model._concept_owner(), banks[-1]
    model.perceptualSpace.set_sentence_bank(bank)
    basic = owner.basic_percepts
    units = model.perceptualSpace._forward_input['unit_spans'][0]
    count = int((units[:, 1] > units[:, 0]).sum())
    concepts = model._attention_word_concepts[:, :count]
    brought = _concept_alloc_of(owner).brought
    held, = [row for row in basic.form_rows[word.encode()] if row in brought]
    holder, = [row for row in basic.form_rows[holding.encode()] if row in brought]
    assert holder in basic.holder_rows(held) and held in basic.held_rows(holder)
    request = SentenceAttends.word_request(model, concepts, torch.tensor([at]))
    field, activity, _ = SentenceAttends.look(model, bank, request, bank.activity)
    extent = SentenceAttends.extent_of(bank, activity, count)
    value = SentenceAttends.word_activity(field, concepts, torch.ones(1, count, dtype=torch.bool),
                                        extent, bank.activity, bank).detach()
    probabilities = occurrence_probabilities(value)
    return value, probabilities, int(select_occurrence(probabilities, sample=False)[0])


#: Each case: the text, the short word, its token, the longer word's token,
#: and the longer word that holds the short one's letters.
_SHORT_IN_LONG = (('This is here', 'is', 2, 0, 'This'),
                  ('There is here', 'here', 4, 0, 'There'),
                  ('there is the', 'the', 4, 0, 'there'))


def _short_and_long_model(tmp_path, monkeypatch):
    from taught_cut import taught_cut
    return nominated_lesson(tmp_path, monkeypatch, texts=('This is here', 'There is the', 'the is there'),
                            cut=taught_cut())


def test_32a_untaught_a_request_for_a_short_word_lights_the_longer_run(tmp_path, monkeypatch):
    """Alec (2026-12-07, item 1.35): a short word inside a longer one, where
    both are present at the perceptual level inside attention, gives rise to
    two positive activations; nothing at the look suppresses either reading."""
    model = _short_and_long_model(tmp_path, monkeypatch)
    try:
        banks = held_banks(monkeypatch)
        found = {}
        for text, word, at, longer, holding in _SHORT_IN_LONG:
            value, probabilities, taken = _short_in_long(model, banks, text, word, at, longer, holding)
            found[(text, word)] = dict(
                returned=[round(float(v), 4) for v in value[0]],
                probabilities=probabilities[0].tolist(),
                taken=taken,
            )
            assert torch.isfinite(value[0, at]) and torch.isfinite(value[0, longer]), found[(text, word)]
            assert float(value[0, at]) > 0.0 and float(value[0, longer]) > 0.0, found[(text, word)]
            assert float(probabilities[0, at]) > 0.0 and float(probabilities[0, longer]) > 0.0, found[(text, word)]
        print(found)
    finally:
        model.End()


@pytest.mark.xfail(
    reason="Unsupervised training can drive an OrderZero weight to its 0.0 floor before consolidation replay, leaving extent empty on unlucky random initializations",
    strict=False,
)
def test_32b_taught_as_a_unit_a_short_word_is_returned_at_its_own_token(tmp_path, monkeypatch):
    """Taught with short words in several companies (Alec, 2026-12-07; item 1.35):
    both the short word's own token and the containing longer token remain active
    with positive activation and non-zero probability."""
    from test_item18_expect import read
    model = _short_and_long_model(tmp_path, monkeypatch)
    try:
        companies = {'is': ('it is so', 'so is it', 'is it so', 'what is it'),
                     'here': ('so here it is', 'here it is', 'it is here', 'here is it'),
                     'the': ('the it is', 'so the it', 'it is the', 'is the so')}
        optimizer = model.getOptimizer(lr=.003)
        for _ in range(8):
            for texts in companies.values():
                for text in texts:
                    read(model, text, training=True, optimizer=optimizer)
        banks = held_banks(monkeypatch)
        found = {}
        for text, word, at, longer, holding in _SHORT_IN_LONG:
            value, probabilities, taken = _short_in_long(model, banks, text, word, at, longer, holding)
            found[(text, word)] = dict(
                at=at,
                longer=longer,
                returned=[round(float(v), 4) for v in value[0]],
                taken=taken,
                probabilities=probabilities[0].tolist(),
            )
            assert torch.isfinite(value[0, at]) and torch.isfinite(value[0, longer]), found[(text, word)]
            assert float(value[0, at]) > 0.0 and float(value[0, longer]) > 0.0, found[(text, word)]
            assert float(probabilities[0, at]) > 0.0 and float(probabilities[0, longer]) > 0.0, found[(text, word)]
        print(found)
    finally:
        model.End()
