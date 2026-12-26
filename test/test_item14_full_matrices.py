"""Item 1.4: full matrices at the basic level (plan §9.17.5.11).

With ``architecture.basicFullMatrices`` the first Pi holds an entry on
every what column of a what's row, begun where it changes nothing and moved
by the gradient alone; MTM records a joint field candidate. The order-zero
Sigma is full: each concept's entry on the row that brought it begins at
one, every other at the random start, signed, and all are
learned. No percept is
read against. A symbol's both (the lesser of its two lanes over the field)
is a term of the request over symbols."""
import os

import torch


_PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VALUES = torch.tensor([[0., 0.], [0., 1.], [1., 0.], [1., 1.]]).unsqueeze(-1)


def xor_model(tmp_path, full, layers=None):
    """MM_xor with independent sensory rows declared and no step of learning. ``layers``, where
    given, is its ``conceptLayers``: since ee3cee7bc9 one layer constructs
    order zero alone, so a concept of order one needs two."""
    from recon_bench import _build_model
    with open(os.path.join(_PROJECT, 'data', 'MM_xor.xml'), encoding='utf-8') as handle:
        text = handle.read()
    assert '<basicFullMatrices>true</basicFullMatrices>' in text
    text = text.replace('<basicFullMatrices>true</basicFullMatrices>',
                        f'<basicFullMatrices>{str(bool(full)).lower()}</basicFullMatrices>')
    if layers is not None:
        assert '<conceptLayers>1</conceptLayers>' in text
        text = text.replace('<conceptLayers>1</conceptLayers>', f'<conceptLayers>{int(layers)}</conceptLayers>')
        # Room for each order's promoted receptive fields beside its concepts.
        assert text.count('<nVectors>8</nVectors>') == 1
        text = text.replace('<nVectors>8</nVectors>', '<nVectors>32</nVectors>')
    path = tmp_path / f'xor_{int(full)}_{layers}.xml'
    path.write_text(text)
    model, *_ = _build_model(str(path))
    owner = model._concept_owner()
    model.train()
    from sensory_fixtures import declare_numeric
    declare_numeric(model, VALUES)
    model.eval()
    return model


def test_1_an_untaught_model_answers_alike_with_the_setting_on_and_off(tmp_path):
    """The answers of the two untaught models are the same. With the setting
    on or off every entry of the order-zero Sigma begins at the random
    start, the one on the row that brought a concept too; with the starts
    written alike in both by hand (one on that row, zero elsewhere), the
    answers are the same."""
    on, off = xor_model(tmp_path, True), xor_model(tmp_path, False)
    held = []
    for model in (on, off):
        owner = model._concept_owner()
        sigma, own = owner.order_zero, set(owner._concept_allocator.brought.items())
        W = sigma.value.view(sigma.nOutput, sigma.K)
        # Untaught, nothing gives the bringing row a weight of one.
        assert own and not any(float(W[row, percept]) == 1. for percept, row in own)
        with torch.no_grad():
            keep = torch.zeros_like(W, dtype=torch.bool)
            for percept, row in own:
                keep[row, percept] = True
            W.copy_(torch.where(keep, torch.ones_like(W), torch.zeros_like(W)))
        held.append({(r, i): float(W[r, i]) for r, i in keep.nonzero().tolist()})
    with torch.no_grad():
        answers = [model.forward(VALUES)[2].reshape(-1) for model in (on, off)]
    entries = on._concept_owner().basic_percepts.entries
    assert entries.what_entries is not None
    # A row of the first Pi has one set of weights on the what columns,
    # begun at the code it was reserved with: the code the setting off reads.
    basic, plain = on._concept_owner().basic_percepts, off._concept_owner().basic_percepts
    rows = list(range(len(basic.index)))
    torch.testing.assert_close(basic.bank_codes(rows).detach(), plain.bank_codes(rows), rtol=0, atol=0)
    print(dict(on=answers[0].tolist(), off=answers[1].tolist(), own_entries=held[0]))
    brought = on._concept_owner()._concept_allocator.brought
    assert held[0] == {(concept, row): 1. for row, concept in brought.items()}
    assert all(held[1].get(pair) == weight for pair, weight in held[0].items())
    torch.testing.assert_close(answers[0], answers[1], rtol=0, atol=0)


def test_3_the_xor_lesson_is_learned_with_the_setting_on():
    """The numeric certificate under the setting: one MTM candidate over
    the two places, its error below 1e-6 (asserted there); the evaluations
    of the loss it took are printed."""
    from numeric_xor import certificate
    model, prediction, error = certificate()
    basic = model._concept_owner().basic_percepts
    print(dict(answers=prediction.tolist(), mse=error, evaluations=model.xor_evaluations))
    assert basic.full and not basic.conjunctions


def test_4_no_reading_returns_an_against_value_for_a_percept(tmp_path):
    """The rows of an image's bank, the boundaries of a collection and a
    word's percept read nothing on their second lane."""
    from dataclasses import replace
    from OrderZero import read_word
    model = xor_model(tmp_path, True)
    owner = model._concept_owner()
    basic = owner.basic_percepts
    values = VALUES[..., 0]
    places = model.where_registry.intervals('numeric', torch.arange(2).expand(4, -1))
    bank = basic.value_bank(values, places, registry=model.where_registry, when_encoding=model.when_encoding)
    rows = sorted(basic.promoted_rows)
    bank = replace(bank, rows=tuple(rows), codes=basic.bank_codes(rows))
    lanes = basic.read_values(bank)
    assert bool(lanes[..., 0].any()) and not bool(lanes[..., 1].any())
    value = [row for row in rows if basic.is_value(row)]
    point = torch.zeros(1, 1, basic.width)
    point[0, 0] = basic.code(value[0])
    bounds = basic.read_points(point, value + value)
    assert bool(bounds[..., 0].any()) and not bool(bounds[..., 1].any())
    # A word whose run is present and whose whole does not hold.
    word = read_word(torch.tensor([[[.5, -1.]]]), torch.ones(1, 1, 2, dtype=torch.bool), torch.ones(1, 1, 1))
    assert float(word) == 0


def _xor_concept(model, values):
    """State one order-one concept on the independently declared input rows."""
    from order_fixtures import force_order
    owner = model._concept_owner()
    model.forward(values)
    assert not owner.basic_percepts.conjunctions
    basic = owner.basic_percepts
    rows = [owner.concept_of_basic_percept(r) for r in sorted(basic.place_rows) + list(basic.conjunctions)]
    force_order(owner, 70001, 1)
    row = owner._csw_concept_row(1, 70001)
    for member in rows:
        owner.add_concept_edge(row, member)
    return row, rows


def test_5_for_in_one_place_and_against_in_another_is_both_only_under_the_whole_field(tmp_path):
    """On both inputs present: a concept of order one read for at one place
    and against at the other is both under the whole field, and not both
    under a map that passes one of the places. The concept of order one
    (:func:`_xor_concept`) is given by hand an entry on each
    place's concept, the second at -1, and nothing on the
    conjunction's; each place's concept reads its own row alone, also by
    hand. A concept of order zero is never both: it is one signed value."""
    from Salience import both_of
    from symbol_fixtures import centre_only, only_stated, write_entry
    model = xor_model(tmp_path, True, layers=2)
    owner = model._concept_owner()
    with torch.no_grad():
        row, members = _xor_concept(model, VALUES)
    model.eval()
    places = sorted(owner.basic_percepts.place_rows)
    concepts = [owner.concept_of_basic_percept(place) for place in places]
    # Every concept of order zero reads the row that brought it alone (each
    # begins every weight at random): the places' and the value's.
    centre_only(owner, *sorted(set(owner._concept_allocator.brought.values())))
    # The seated candidates of order zero (2f53a19268) read the field at
    # their random start and are not the concepts written here: silenced.
    # So are the seated candidates of the orders above, which a numeric
    # reading reaches too (NumericPercepts._ascend).
    store = owner._concept_allocator.layer(0)
    with torch.no_grad():
        for layer in (owner.order_zero, *store.orders):
            for name in ('candidate_weight', 'candidate_against'):
                held = getattr(layer, name, None)
                if held is not None:
                    held.zero_()
    only_stated(store, row)
    for member in members:
        write_entry(store, row, store.column_of_row(member), 1. if member in concepts else 0.,
                    negated=True if member == concepts[1] else None)
    x = torch.tensor([[1., 1.]]).unsqueeze(-1)
    with torch.no_grad():
        whole = model.numeric_percepts.read(x)
        maps = []
        for place in range(2):
            passed = torch.zeros(1, 2, 1)
            passed[0, place] = 1
            maps.append(model.numeric_percepts.read(x * passed))
    ids = whole.concept_ids.tolist()
    both = both_of(whole.evidence, len(ids))[:, 0]
    under = [dict(zip(m.concept_ids.tolist(), both_of(m.evidence, len(m.concept_ids))[:, 0].tolist())) for m in maps]
    report = {cid: dict(whole=float(both[n]), maps=[u.get(cid, 0.) for u in under])
              for n, cid in enumerate(ids) if float(both[n]) > 0}
    print(dict(both=report))
    assert report, 'a concept is both under the whole field'
    assert set(report) == {owner.concept_id_at_row(row)}
    assert all(min(entry['maps']) == 0 for entry in report.values())


def test_6_the_both_of_each_concept_before_and_after_one_look(tmp_path, monkeypatch, eager_reading):
    """Measured and reported: on a sentence of four known words, each
    concept's both at the opening, and after one look whose request is
    nothing but the both term, read from the opening's field."""
    import SentenceAttends
    from Salience import both_of
    from test_item14_unmuxed_read import model_with, opened_bank
    words = ('This', 'is', 'Felix', 'Ciao')
    text = ' '.join(words)
    model = model_with(tmp_path, monkeypatch, words + (text,))
    try:
        bank = opened_bank(model, monkeypatch, text)
        owner = model._concept_owner()
        V = int(owner.nVectors)
        with torch.no_grad():
            opening = SentenceAttends.perceive(model, bank.activity, bank)
            before = both_of(opening.evidence, V)[:, 0]
            request = before.new_zeros(V, 1, 2)
            field, activity, _ = SentenceAttends.look(model, bank, request, bank.activity, opening.evidence)
            after = both_of(field.evidence, V)[:, 0]
        lit = sorted(set(before.nonzero().flatten().tolist()) | set(after.nonzero().flatten().tolist()))
        print(dict(both={row: (round(float(before[row]), 4), round(float(after[row]), 4)) for row in lit},
                   look_activity=activity[0].tolist()))
        assert torch.isfinite(after).all()
    finally:
        model.End()
