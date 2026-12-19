"""Item 1.4: the unmuxed read (plan §9.17.5.10).

A row of the first Pi has one modality: a place's row reads the where and
the when alone, every other row the what alone. The map is over places: a
request over symbols goes down by their Pi on the entries it has, and
nothing is multiplied across modalities. A look returns the rows of the
first Pi it lit most; each held slot is one reading at ``done``, built from
the slots alone. The slow measurement (test 8) is
``test_item14_single_output.test_g_the_percepts_of_a_look_measured``."""
import pytest
import torch


def model_with(tmp_path, monkeypatch, texts, *, words=8, width=32, cut=None, rules='look',
               architecture=None):
    """The small model of the looks' tests with ``look`` and ``done``
    running (``rules``, the operators that run), each of ``texts`` read as
    often as nominates its forms; ``cut``, a cut taught by the lesson of
    words first (``taught_cut``); ``architecture``, keys of
    ``architecture`` set for it."""
    from test_item14_single_output import running
    from Assessment import begin_echo_lesson
    from test_item17_places import nominate
    from taught_cut import install
    model = running(tmp_path, monkeypatch, rules, words=words, width=width,
                    architecture=architecture)
    if cut is not None:
        install(model, cut)
    begin_echo_lesson(model)
    nominate(model, tuple(texts))
    return model


def opened_bank(model, monkeypatch, text):
    """The bank of ``text``'s sentence, read once with no look."""
    from test_item17_looks import held_banks
    from test_item18_expect import read
    banks = held_banks(monkeypatch)
    with torch.no_grad():
        read(model, text)
    model.End()
    bank = banks[-1]
    model.perceptualSpace.set_sentence_bank(bank)
    return bank


def kept_paths(monkeypatch):
    from SentenceAttends import Attends
    paths, run = [], Attends.run

    def kept(self, *args, **kwargs):
        result = run(self, *args, **kwargs)
        paths.append(self)
        return result
    monkeypatch.setattr(Attends, 'run', kept)
    return paths


def spans_read(model, bank):
    """Each row of ``bank`` and the spans of the occurrences it reads above
    nothing with every occurrence present."""
    perception = model._concept_owner().basic_percepts.read_bank(bank)
    events = perception.events[:, 0, :, 0]
    span = bank.span[0]
    return {row: {tuple(span[o].tolist()) for o in (events[n] > 0).nonzero().flatten().tolist()}
            for n, row in enumerate(bank.rows)}


def test_1_a_row_of_the_first_pi_has_one_modality(tmp_path, monkeypatch, eager_reading):
    """After a training step on a sentence the entries on the where and the
    when wires are at nothing on every row that is not a place's, and no
    place's row holds a what; a conjunction of a place and a what is
    refused."""
    from test_item17_echo import echo
    from test_item14_single_output import supervise
    text = 'This is Felix'
    model = model_with(tmp_path, monkeypatch, ('This', 'is', 'Felix', text))
    try:
        supervise(model, monkeypatch, [text])
        echo(model, 0, text, train=True, optimizer=model.getOptimizer())
        model.End()
        basic = model._concept_owner().basic_percepts
        places = sorted(basic.place_rows)
        others = [row for row in range(basic.capacity) if row not in basic.place_rows]
        where, when = basic.where_entries.detach(), basic.when_entries.detach()
        print(dict(rows=len(basic.index), places=len(places),
                   where_on_places=float(where[places].abs().sum()) if places else 0.,
                   elsewhere=float(where[others].abs().sum() + when[others].abs().sum())))
        assert places, 'the lesson nominates places'
        assert float(where[others].abs().sum()) == 0. and float(when[others].abs().sum()) == 0.
        assert all(len(point) == 2 for point in basic.place_rows.values())
        codes = basic.bank_codes(places)
        assert not codes[:, :basic.identity_width].any(), "a place's row reads no part"
        what = next(row for row in sorted(basic.promoted_rows) if row not in basic.place_rows
                    and row not in basic.conjunctions)
        with pytest.raises(ValueError):
            basic.reserve_conjunction([places[0], what])
    finally:
        model.End()


@pytest.mark.usefixtures('serial_loop')
def test_2_a_words_symbol_returns_its_rows_and_no_others(tmp_path, monkeypatch, eager_reading):
    """A request of one word's symbol alone, on a sentence of four known
    words: the look returns that word's row and the rows of its runs and
    bytes; no row of a form found only in another word, and no row of a
    longer form that holds the word."""
    import SentenceAttends
    words = ('This', 'is', 'Felix', 'Ciao')
    text = ' '.join(words)
    from taught_cut import taught_cut
    model = model_with(tmp_path, monkeypatch, words + (text,), cut=taught_cut())
    try:
        bank = opened_bank(model, monkeypatch, text)
        from test_item17_places import staged
        target = 'Felix'
        at = staged(model).index(target)
        concepts = model._attention_word_concepts
        # This request is for Felix alone. Its untaught Sigma also reads
        # neighboring percepts at random weights.
        from symbol_fixtures import centre_only
        owner = model._concept_owner()
        centre_only(owner, *sorted(set(owner._concept_allocator.brought.values())))
        lo, hi = (int(v) for v in bank.where[0, at])
        request = SentenceAttends.word_request(model, concepts, torch.tensor([at]))
        with torch.no_grad():
            _, _, lit = SentenceAttends.look(model, bank, request, bank.activity)
            rows, values = SentenceAttends.returned(bank, lit)
        returned = [int(r) for r in rows[0].tolist() if r >= 0]
        read = spans_read(model, bank)
        inside = {row for row, spans in read.items() if spans and all(lo <= a and b <= hi for a, b in spans)}
        within = {row for row, spans in read.items() if any(lo <= a and b <= hi for a, b in spans)}
        elsewhere = {row for row, spans in read.items() if spans and all(b <= lo or a >= hi for a, b in spans)}
        longer = {row for row, spans in read.items() if any(a <= lo and hi <= b and b - a > hi - lo for a, b in spans)}
        print(dict(word=target, span=(lo, hi), returned=returned,
                   values=[round(float(v), 4) for v in values[0][rows[0] >= 0]],
                   within=sorted(within), inside_only=sorted(inside), elsewhere=sorted(elsewhere),
                   longer=sorted(longer)))
        assert returned
        assert inside <= set(returned), "the word's row and its runs' and bytes' rows are returned"
        assert not set(returned) & elsewhere, 'no row of a form found only in another word'
        assert not set(returned) & (longer - within), 'no row of a longer form that holds the word'
    finally:
        model.End()


def test_3_a_concepts_ask_is_its_own_and_its_symbol_is_passed_only_from_above(tmp_path, monkeypatch, eager_reading):
    """The request is over concepts. A what's concept and a place's concept
    asked together pass what each passes asked alone. Its symbol's Pi
    given a second member (an entry of coverage at weight ``w``), the
    what's concept asked alone still has its own ask and the place's
    concept none: the symbol is above the concept it holds, and its Pi is
    passed only by what a kind that reads the symbol asks."""
    import Salience
    from Spaces import _concept_alloc_of
    from test_item17_places import declared_places
    words = ('This', 'is', 'Felix')
    text = ' '.join(words)
    model = model_with(tmp_path, monkeypatch, words + (text, 'Felix is This', 'is Felix This'))
    try:
        bank = opened_bank(model, monkeypatch, text)
        owner = model._concept_owner()
        basic, place_concepts = declared_places(model)
        perception = basic.read_bank(bank)
        # A place whose row reads an occurrence a word's row reads too.
        concepts = model._attention_word_concepts[0, :len(words)]
        rows = owner._concept_allocator.layer(0).concept_rows(concepts)
        found = None
        for place, place_concept in place_concepts.items():
            if place not in bank.rows:
                continue
            p = perception.events[bank.rows.index(place), 0, :, 0]
            for k, (concept, row) in enumerate(zip(concepts.tolist(), rows.tolist())):
                what = basic.words.get(int(concept))
                if what is None or what not in bank.rows or row < 0:
                    continue
                w_ = perception.events[bank.rows.index(what), 0, :, 0]
                both = (p > .5) & (w_ > 0)
                if bool(both.any()):
                    found = (place_concept, row, both)
                    break
            if found:
                break
        assert found, 'a place and a word read at one occurrence'
        place_row, what_row, both = found
        V = int(owner.nVectors)
        alone = lambda *asked: torch.zeros(V, 1, 2).index_put_(
            (torch.tensor(asked), torch.zeros(len(asked), dtype=torch.long), torch.zeros(len(asked), dtype=torch.long)),
            torch.ones(len(asked)))
        x_what, x_place, w = .6, .3, .5
        field = torch.zeros(V, 1, 1, 2)
        field[what_row, 0, 0, 0], field[place_row, 0, 0, 0] = x_what, x_place
        # Before the coverage: each symbol passes its own concept its ask.
        together = Salience.salience(owner, bank, alone(what_row, place_row), field=field).events
        # The occurrence takes the greatest read on each lane before
        # averaging the two lanes for admission.
        apart = torch.maximum(
            Salience.salience(owner, bank, alone(what_row), field=field).state,
            Salience.salience(owner, bank, alone(place_row), field=field).state).mean(-1)
        torch.testing.assert_close(together, apart)
        table = _concept_alloc_of(owner).symbol_table()
        table.admit(what_row, table.brought[place_row], w)
        try:
            asked = Salience.concepts_asked(owner, alone(what_row))
            print(dict(what=float(asked[what_row, 0, 0]), place=float(asked[place_row, 0, 0])))
            assert float(asked[what_row, 0, 0]) == 1.
            others = [r for r in range(V) if r != what_row]
            assert float(asked[others].abs().sum()) == 0.
        finally:
            with torch.no_grad():
                table.pi.set_w(table.pi.find(what_row, table.symbol_of[table.brought[place_row]]), 0.)
    finally:
        model.End()


def test_4_a_look_slot_holds_rows_of_the_first_pi_on_one_lane(tmp_path, monkeypatch, eager_reading):
    """The chunk of a unit pushed holds the rows of the first Pi its look
    returned and their values on one lane; ``hold`` and ``held_percepts``
    agree."""
    from Memory import STMChunks
    from BasicPercepts import WHERE_WIRES
    from test_item14_single_output import forced_looks, supervise
    from test_item17_echo import echo
    state = STMChunks.empty(1, 8, 4, percepts=4)
    gate = torch.tensor([True])
    rows, values = torch.tensor([[5, 2, -1, -1]]), torch.tensor([[.5, .25, 0., 0.]])
    state, slot = STMChunks.hold(state, rows, values, gate, torch.tensor([0]))
    percepts, activity, wires = STMChunks.held_percepts(state)
    assert activity.shape == percepts.shape == (1, STMChunks.nodes(8), 4)
    assert percepts[0, int(slot)].tolist() == rows[0].tolist()
    assert activity[0, int(slot)].tolist() == values[0].tolist()
    text = 'This is Felix'
    model = model_with(tmp_path, monkeypatch, ('This', 'is', 'Felix', text))
    try:
        supervise(model, monkeypatch, [text])
        paths = kept_paths(monkeypatch)
        forced_looks(monkeypatch).update(looks=1)
        with torch.no_grad():
            echo(model, 0, text, train=False, optimizer=None)
        model.End()
        path = paths[-1]
        percepts, activity, wires = path._held
        bank = path._walk_state.bank
        held = [c for c in range(percepts.shape[1]) if bool((percepts[0, c] >= 0).any())]
        print(dict(slots=held, rows=[[int(r) for r in percepts[0, c].tolist() if r >= 0] for c in held]))
        assert len(held) == 1 and activity.shape == percepts.shape
        for c in held:
            assert set(int(r) for r in percepts[0, c].tolist() if r >= 0) <= set(bank.rows)
            assert bool(wires[0, c].any())
        again = STMChunks.held_percepts(path._stack())
        for a, b in zip(again, path._held):
            torch.testing.assert_close(a, b)
    finally:
        model.End()


def test_5_the_field_at_done_reads_no_table_of_the_bank(tmp_path, monkeypatch, eager_reading):
    """``field_at_done`` on the slot of a unit pushed reads no table of the bank: no
    call of ``table_of`` and none of ``read_bank``."""
    import BasicPercepts
    from test_item14_single_output import forced_looks, supervise
    from test_item17_echo import echo
    text = 'This is Felix'
    model = model_with(tmp_path, monkeypatch, ('This', 'is', 'Felix', text))
    try:
        supervise(model, monkeypatch, [text])
        paths = kept_paths(monkeypatch)
        forced_looks(monkeypatch).update(looks=1)
        with torch.no_grad():
            echo(model, 0, text, train=False, optimizer=None)
        model.End()
        path = paths[-1]
        percepts = path._held[0]
        assert int((percepts[0] >= 0).any(-1).sum()) == 1
        calls = dict(table_of=0, read_bank=0)
        table_of, read_bank = BasicPercepts.table_of, BasicPercepts.BasicPercepts.read_bank

        def counted_table(*args, **kwargs):
            calls['table_of'] += 1
            return table_of(*args, **kwargs)

        def counted_read(*args, **kwargs):
            calls['read_bank'] += 1
            return read_bank(*args, **kwargs)
        monkeypatch.setattr(BasicPercepts, 'table_of', counted_table)
        monkeypatch.setattr(BasicPercepts.BasicPercepts, 'read_bank', counted_read)
        path.done_field = None
        with torch.no_grad():
            field = path.field_at_done()
        print(dict(calls=calls, readings=field.evidence.shape[2]))
        assert calls == dict(table_of=0, read_bank=0)
        assert field.evidence.shape[2] == percepts.shape[1]
    finally:
        model.End()


def test_6_a_concept_for_in_one_slot_and_against_in_another_shows_both(tmp_path, monkeypatch, eager_reading):
    """Two slots, a concept read for in one and against in the other (a
    Not entry on the row the other slot holds): at ``done`` its symbol's two
    lanes, the greatest on each over the slots, are both above nothing."""
    from ConceptEvidence import symbols
    from SentenceAttends import slot_readings
    from SentenceField import inventory
    words = ('This', 'is', 'Felix')
    model = model_with(tmp_path, monkeypatch, words)
    try:
        opened_bank(model, monkeypatch, ' '.join(words))
        owner = model._concept_owner()
        basic = owner.basic_percepts
        # A concept and its centre, the row that brought it (its weight
        # one); the other row is any other, read against below.
        concept, own = next((c, p) for c, p, _ in owner.order_zero_reads()
                            if p not in basic.place_rows and p in owner.concept_percepts(c))
        other = next(p for _, p, _ in owner.order_zero_reads() if p != own and p not in basic.place_rows)
        sigma = owner.install_order_zero()
        # The concept reads the other row, wired by hand where its wiring did not.
        from symbol_fixtures import wire_more, write_place
        wire_more(owner, concept, other)
        write_place(sigma, concept, other, 1., negated=True)
        A = 4
        percepts = torch.full((1, 8, A), -1)
        percepts[0, 0, 0], percepts[0, 1, 0] = own, other
        activity = torch.zeros(1, 8, A)
        activity[0, 0, 0] = activity[0, 1, 0] = 1.
        wires = torch.zeros(1, 8, model.where_registry.grid.shape[-1])
        def unexpected_write(*args):
            raise AssertionError("reading held STM slots published a new current conceptual field")
        monkeypatch.setattr(owner, '_publish_binding', unexpected_write)
        monkeypatch.setattr(owner, '_publish_levels', unexpected_write)
        with torch.no_grad():
            field = slot_readings(model, percepts, activity, wires)
        rows = inventory(owner, field)
        rows = rows if rows.ndim == 1 else rows[:, 0]
        at = (rows == concept).nonzero().flatten()
        assert len(at), "the concept has a place in the field"
        evidence = field.evidence[int(at[0]), 0, :2]
        lanes = symbols(field.evidence)[int(at[0]), 0]
        print(dict(slot_for=evidence[0].tolist(), slot_against=evidence[1].tolist(), symbol=lanes.tolist()))
        assert float(evidence[0, 0]) > 0 and float(evidence[1, 1]) > 0
        assert float(lanes[0]) > 0 and float(lanes[1]) > 0, 'both lanes, nothing netted between slots'
    finally:
        model.End()


@pytest.mark.usefixtures('serial_loop')
def test_7_the_answers_charge_reaches_the_request_of_a_look(tmp_path, monkeypatch, eager_reading):
    """On a training step whose looks, the last word first, are pushed and
    whose oldest tree entry is then acted on (spoken output
    requires an act emission, a6802ab33b; Alec, 2026-12-07: "if act() is not
    voluntary chosen, no action happens"), each look's request that word's
    symbol (taken as a leaf and made small, in the test only), the gradient
    of the answer's cost reaches a request. Under ``viterbiCredit`` the
    ascent is detached (``_pump_up``) and the look takes one-step Bellman
    credit instead, so answer loss reaches the request only with that
    credit off (as in ``test_item14_single_output``'s test c)."""
    import SentenceAttends
    import SentencePath
    from AttentionLesson import supplied_reading
    from test_item14_single_output import supervise
    from test_item17_echo import echo
    text = 'This is Felix'
    from taught_cut import taught_cut
    model = model_with(tmp_path, monkeypatch, ('This', 'is', 'Felix', text), cut=taught_cut(),
                       rules='look enqueue act done', architecture={'viterbiCredit': False})
    try:
        assert not model.attention_network.viterbi_credit
        supervise(model, monkeypatch, [text])
        # The looks, the push of each unit, act, then done, forced
        # in the test only.
        from test_item14_tree_operators import supplied
        supplied(model, monkeypatch, ['act'])
        requests = []

        def kept_request(model_, concepts, index):
            # Choose an interior perceptual request in this model's learned
            # coordinates. A fixed conceptual amplitude can invert to more
            # than the occurrence owns, or to its absent polarity.
            owner = model_._concept_owner()
            target = int(concepts[0, index[0]])
            percept = owner.basic_percepts.words[target]
            sigma = owner.order_zero
            value = sigma.value.new_tensor([[[[.25, 0.]]]])
            zero = owner._read_percept_lanes(value, [percept], range(sigma.nOutput),
                publish=False, keep=False)[:, :, 0]
            request = torch.cat((zero, zero.new_zeros(owner.nVectors - len(zero), 1, 2)))
            request = request.detach().requires_grad_()
            requests.append(request)
            return request
        monkeypatch.setattr(SentenceAttends, 'word_request', kept_request)
        cost, norms = SentencePath.answer_cost, []

        def differentiated(model_, construction, *args, **kwargs):
            value = cost(model_, construction, *args, **kwargs)
            live = [request for request in requests if request.requires_grad]
            if live:
                grads = torch.autograd.grad(value.sum(), live, retain_graph=True, allow_unused=True)
                norms.append([0. if g is None else float(g.norm()) for g in grads])
            requests.clear()
            return value
        monkeypatch.setattr(SentencePath, 'answer_cost', differentiated)
        with supplied_reading(model, [['Felix', 'This', 'is']]):
            echo(model, 0, text, train=True, optimizer=model.getOptimizer())
        model.End()
        print(dict(gradient_on_each_look_request=norms))
        assert norms and any(value > 0 for row in norms for value in row)
    finally:
        model.End()
