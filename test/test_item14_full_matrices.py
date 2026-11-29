"""Item 1.4: full matrices at the basic level (plan §9.17.5.11).

With ``architecture.basicFullMatrices`` the first Pi holds an entry on
every what column of a what's row, begun where it changes nothing and moved
by the gradient alone; MTM reserves a conjunction's row and its concept's
own entry. The order-zero Sigma is sparse: its other entries are begun at
zero, by MTM's links or admitted by their error, and learned. No percept is read against. A symbol's both (the lesser of its two
lanes over the field) is a term of the request over symbols."""
import os

import torch


_PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VALUES = torch.tensor([[0., 0.], [0., 1.], [1., 0.], [1., 1.]]).unsqueeze(-1)


def xor_model(tmp_path, full):
    """MM_xor with the setting as given, its inputs presented as often as
    nominates their rows, with no step of learning."""
    from recon_bench import _build_model
    with open(os.path.join(_PROJECT, 'data', 'MM_xor.xml'), encoding='utf-8') as handle:
        text = handle.read()
    assert '<basicFullMatrices>true</basicFullMatrices>' in text
    path = tmp_path / f'xor_{int(full)}.xml'
    path.write_text(text.replace('<basicFullMatrices>true</basicFullMatrices>',
                                 f'<basicFullMatrices>{str(bool(full)).lower()}</basicFullMatrices>'))
    model, *_ = _build_model(str(path))
    owner = model._concept_owner()
    model.train()
    with torch.no_grad():
        for _ in range(owner.concept_mint_count):
            model.forward(VALUES)
    model.eval()
    return model


def test_1_an_untaught_model_answers_alike_with_the_setting_on_and_off(tmp_path):
    """The answers of the two untaught models are the same. With the setting
    on each concept's own entry is at one, as with it off, and every other
    entry of the Sigma begins at the weight nothing is known of
    (``ignorantWeight``, a size drawn between it and twice it); with those
    starts written alike (at zero) in both, the answers are the same."""
    from util import TheXMLConfig
    on, off = xor_model(tmp_path, True), xor_model(tmp_path, False)
    scale = float(TheXMLConfig.get('architecture.ignorantWeight'))
    for model in (on, off):
        owner = model._concept_owner()
        sigma, own = owner.order_zero, set(owner._concept_allocator.brought.items())
        for entry, (row, percept) in enumerate(zip(sigma.entry_row[:sigma.nnz].tolist(),
                                                   sigma.entry_input[:sigma.nnz].tolist())):
            # Untaught, W at each entry is where it began.
            begun = abs(float(sigma.w().detach()[entry]))
            assert (percept, row) not in own or begun == 1
            if begun != 1:
                assert scale <= begun <= 2 * scale
                sigma.set_w(entry, 0.)
    with torch.no_grad():
        answers = [model.forward(VALUES)[2].reshape(-1) for model in (on, off)]
    sigma, entries = on._concept_owner().order_zero, on._concept_owner().basic_percepts.entries
    sparse = off._concept_owner().order_zero
    assert entries.what_entries is not None
    # A row of the first Pi has one set of weights on the what columns,
    # begun at the code it was reserved with: the code the setting off reads.
    basic, plain = on._concept_owner().basic_percepts, off._concept_owner().basic_percepts
    rows = list(range(len(basic.index)))
    torch.testing.assert_close(basic.bank_codes(rows).detach(), plain.bank_codes(rows), rtol=0, atol=0)
    written = {(r, i): float(w) for r, i, w in zip(sparse.entry_row[:sparse.nnz].tolist(),
               sparse.entry_input[:sparse.nnz].tolist(), sparse.w(occupied_only=True).tolist()) if w}
    held = {(r, i): float(w) for r, i, w in zip(sigma.entry_row[:sigma.nnz].tolist(),
            sigma.entry_input[:sigma.nnz].tolist(), sigma.w(occupied_only=True).tolist()) if w}
    print(dict(on=answers[0].tolist(), off=answers[1].tolist(), own_entries=held))
    # With it off a place's concept is also written an entry on its what's
    # row; with it on that entry is the gradient's.
    brought = on._concept_owner()._concept_allocator.brought
    assert held and held == {(concept, row): 1. for row, concept in brought.items()}
    assert all(written.get(pair) == weight for pair, weight in held.items())
    torch.testing.assert_close(answers[0], answers[1], rtol=0, atol=0)


def test_2_a_concepts_what_and_where_each_come_to_be_admitted():
    """Taught XOR, a place's concept has come to hold an entry on the value's
    row (its what) and on the other place's row (a where), and no rule wrote
    either: each was admitted at zero by the concept's error on it, at the
    end of the Sigma's period."""
    from numeric_xor import fit
    model, _, error = fit()
    owner = model._concept_owner()
    basic, sigma = owner.basic_percepts, owner.order_zero
    places = sorted(basic.place_rows)
    values = [row for row in sorted(basic.promoted_rows) if basic.is_value(row)]
    assert len(places) == 2 and values
    learned = {}
    for place, other in (places, places[::-1]):
        concept = owner.concept_of_basic_percept(place)
        found = [sigma.find(concept, values[0]), sigma.find(concept, other)]
        assert None not in found
        assert all(int(sigma.entry_period[e]) == sigma._periods - 1 for e in found)
        learned[place] = dict(zip(('what', 'where'), sigma.entry([concept] * 2, [values[0], other]).tolist()))
    print(dict(learned=learned, mse=error, evaluations=model.xor_evaluations, admitted=sigma.last_period))


def test_3_the_xor_lesson_is_learned_with_the_setting_on():
    """The numeric certificate under the setting: one conjunction row over
    the two places, its error below 1e-6 (asserted there); the evaluations
    of the loss it took are printed."""
    from numeric_xor import certificate
    model, prediction, error = certificate()
    basic = model._concept_owner().basic_percepts
    print(dict(answers=prediction.tolist(), mse=error, evaluations=model.xor_evaluations))
    assert basic.full and len(basic.conjunctions) == 1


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


def test_5_for_in_one_place_and_against_in_another_is_both_only_under_the_whole_field():
    """Taught XOR, on both inputs present: a concept read for at one place
    and against at the other is both under the whole field, and not both
    under a map that passes one of the places. Which entries the fit uses
    is its own; here each place's concept is given an entry against the
    other place's row, as the full matrix learned it."""
    from numeric_xor import fit
    from Salience import both_of
    model, _, _ = fit()
    model.eval()
    owner = model._concept_owner()
    sigma, places = owner.order_zero, sorted(owner.basic_percepts.place_rows)
    for place, other in (places, places[::-1]):
        entry = sigma.admit(owner.concept_of_basic_percept(place), other)
        sigma.set_w(entry, -1.)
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
    assert all(min(entry['maps']) == 0 for entry in report.values())


def test_6_the_both_of_each_concept_before_and_after_one_look(tmp_path, monkeypatch, eager_reading):
    """Measured and reported: on a sentence of four known words, each
    concept's both at the opening, and after one look whose request is
    nothing but the both term, read from the opening's field."""
    import SentenceLooks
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
            opening = SentenceLooks.perceive(model, bank.activity, bank)
            before = both_of(opening.evidence, V)[:, 0]
            request = before.new_zeros(V, 1, 2)
            field, activity, _ = SentenceLooks.look(model, bank, request, bank.activity, opening.evidence)
            after = both_of(field.evidence, V)[:, 0]
        lit = sorted(set(before.nonzero().flatten().tolist()) | set(after.nonzero().flatten().tolist()))
        print(dict(both={row: (round(float(before[row]), 4), round(float(after[row]), 4)) for row in lit},
                   look_activity=activity[0].tolist()))
        assert torch.isfinite(after).all()
    finally:
        model.End()
