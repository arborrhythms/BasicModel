"""Reconstruction keep, the kept trial's reader exposure, and inherited form order."""
from types import SimpleNamespace
import torch


def test_pole_handoff_preserves_both_magnitudes_independently_of_presence():
    from ModelAttention import reference_evidence
    presence = torch.tensor([[[.3], [.6], [.8], [.4]]], requires_grad=True)
    pair = torch.tensor([[[0., 1.], [1., 0.], [.5, .5], [1., 0.]]])
    changed = torch.tensor([[True, True, True, False]])
    model = SimpleNamespace(_attention_poles=pair,
                            _attention_words=SimpleNamespace(pole_changes=changed))
    evidence = reference_evidence(model, presence, 'commit_word_reference_slab:whole_slab')
    torch.testing.assert_close(evidence, pair, rtol=0, atol=0)
    assert not evidence.requires_grad
    model._attention_poles = None
    native = torch.stack((presence.squeeze(-1).clamp(0, 1),
                         torch.zeros_like(presence.squeeze(-1))), -1)
    torch.testing.assert_close(reference_evidence(model, presence,
        'commit_word_reference_slab:per_word'), native, rtol=0, atol=0)


def test_inherited_parts_form_partial_order_and_before_after_audit():
    from test_review13_subspaces import fixture, word
    cs, cb, ps, _ = fixture()
    with torch.no_grad():
        ps.W[4] = torch.tensor([.2, .2, .7])
        ps.W[7] = torch.tensor([.8, .3, .2])
        ps.W[8] = torch.tensor([.3, .8, .2])
    a = word(cs, [(4, 1.)])
    ab = word(cs, [(4, 1.), (7, 1.)])
    ac = word(cs, [(4, 1.), (8, 1.)])
    codes = dict(zip((a, ab, ac), cb.lookup_rows(torch.tensor([a, ab, ac]))))
    assert (codes[a][:3] <= codes[ab][:3]).all()
    assert (codes[a][:3] <= codes[ac][:3]).all()
    assert not (codes[ab][:3] <= codes[ac][:3]).all()
    assert not (codes[ac][:3] <= codes[ab][:3]).all()
    audit = cb.mereology.containment_audit()
    assert audit['before'] == audit['after']
    assert audit['order0'] == dict(pairs=4, violating_pairs=0, coordinates=0,
                                   largest=0., non_strict_pairs=0, equal_set_ties=0)
    assert all(name in audit for name in ('tower0', 'tower1', 'cross', 'order0'))
    codes = {row: cs.basic_percepts.code(row).detach().clone() for row in cs.basic_percepts.index.values()}
    a = cs.basic_percepts.index[((4,), ())]
    displaced = {row: code.clone() for row, code in codes.items()}
    displaced[a][0] = 1.
    audit = cb.mereology.containment_audit(before=displaced, after=codes)
    assert audit['before']['order0']['violating_pairs'] == 2
    assert audit['before']['order0']['largest'] > .6 and audit['after']['order0']['largest'] == 0
