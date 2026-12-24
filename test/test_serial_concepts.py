"""The serial open pass reads every present bracket before composition."""
from basic_fixtures import feature as basic_feature
from types import SimpleNamespace

import torch

from FamiliarTier import open_sentence as observe
from Spaces import _concept_alloc_of
from test_attention_promotion import _fixture, _candidates


def fixture():
    cs, rows = _fixture()
    cs._serial = True
    # The store's part map names each part by its byte: x, y and c, the
    # words of the staged text.
    x, y, c = b'xyc'
    for part, (_cid, row) in zip((x, y, c), rows[:3]):
        basic_feature(cs, row, 'ps', part, size=1.0)
    # Two packed sentences, each with one alternative and the common context.
    spans = torch.tensor([[[0, 1], [2, 3], [4, 5], [6, 7]]])
    native = dict(indices=torch.tensor([[x, c, y, c]]), part_spans=spans)
    from Environment import Environment
    model = SimpleNamespace(training=True, _sentence_training=False, _concept_owner=lambda: cs, environment=Environment(),
        conceptualSpace=cs, conceptualSpaces=[cs], _sentence_open_fields={},
        symbolSpace=SimpleNamespace(ltm_store=SimpleNamespace(episodic_capacity=4, episodic_orders=len(cs._order_caps()))),
        _sentence_episodes={},
        inputSpace=SimpleNamespace(_word_active_mask=torch.tensor([[True, True, False, False]]), _scenes=None),
        perceptualSpace=SimpleNamespace(_forward_input=native, set_sentence_bank=lambda *a, **k: None),
        wholeSpace=SimpleNamespace(subspace=SimpleNamespace(what=SimpleNamespace(primitive_properties=None)),
                                   _staged_word_property_spans=torch.zeros(1, 4, 1, 2, dtype=torch.long),
                                   inputShape=(4,)),
        _attention_spans=spans, _attention_words=None,
        _staged_concepts_in=torch.tensor([[[120, 32, 99, 32, 121, 32, 99]]]))
    # As a built WholeSpace: the analysis's spans and the whole input's bracket.
    from types import MethodType
    from Spaces import PropertySpace
    model.wholeSpace.concept_evidence_layout = MethodType(PropertySpace.concept_evidence_layout, model.wholeSpace)
    return cs, rows, model


def test_open_pass_reads_once_before_composition_and_never_mints(monkeypatch):
    cs, rows, model = fixture()
    calls = []
    lookup, forward = cs.cs_lookup, cs.cs_forward_content
    monkeypatch.setattr(cs, 'cs_lookup', lambda *a, **k: (calls.append('lookup'), lookup(*a, **k))[1])
    monkeypatch.setattr(cs, 'cs_forward_content', lambda *a, **k: (calls.append('forward'), forward(*a, **k))[1])
    before = cs._concept_allocator.next_id
    first = observe(model, 0, torch.tensor([True]))
    # The sentence's one lookup, then the way up.
    assert calls == ['lookup', 'forward']
    assert set(first[0]) == {rows[0][1], rows[2][1]}
    assert len(_candidates(cs)) == 0
    assert cs._concept_allocator.next_id == before
    assert not model._last_open_attention['brackets'][0, 2:].any()


def test_open_pass_ignores_later_attention_narrowing_and_respects_inactive_streams():
    cs, rows, model = fixture()
    model._attention_words = SimpleNamespace(accepted=torch.tensor([[True, False, False, False]]))
    observe(model, 0, torch.tensor([True]))
    assert model._last_open_attention['brackets'][0, 1].tolist() == [2, 3]
    before = cs.mtm.candidate_counter
    seen = observe(model, 1, torch.tensor([False]))
    assert seen == {0: []} and cs.mtm.candidate_counter == before
    assert not model._last_open_attention['brackets'].any()


def test_update_has_no_mtm_promotion_or_close_observer():
    import ast, inspect, textwrap
    from Models import BasicModel
    text = inspect.getsource(BasicModel._commit_sentence)
    tree = ast.parse(textwrap.dedent(text))
    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)
             and ((isinstance(node.func, ast.Name) and node.func.id == 'promote_candidates')
                  or (isinstance(node.func, ast.Attribute) and node.func.attr == 'promote_candidates'))]
    assert not calls
    # 8945332045 moved idea consolidation out of the close into sleep replay.
    assert 'consolidate(' not in text
    assert 'derive_class_placements' not in text and 'condition(' not in text
    assert 'SerialConcepts' not in text


def test_prime_boundary_joins_lexical_and_open_field_rows_in_one_step(monkeypatch):
    import pytest
    import ConceptSpread
    from Models import BasicModel
    cs, rows, model = fixture()
    lexical = rows[4][1]
    model.inputSpace._ar_concept_lookup_rows = torch.tensor([[lexical]])
    model.inputSpace._ar_concept_lookup_sentence_ids = torch.tensor([[0]])
    model.inputSpace._sentence_present_mask = torch.tensor([True])
    calls = []
    predict=ConceptSpread.open_prediction
    def step(model,active,**kwargs):
        calls.append('prediction')
        return predict(model,active,**kwargs)
    monkeypatch.setattr(ConceptSpread,'open_prediction',step)
    prime = cs.prime_seen
    class ReachedReconstructionBank(Exception):
        pass
    def primed(seen, **kwargs):
        # On an accelerator the chart keeps its padding seats (-1, no row),
        # which prime_seen masks; on the host they are compacted away.
        assert {row for row in seen[0].tolist() if row >= 0} == {lexical,rows[0][1],rows[2][1]}
        assert kwargs['active_rows'].tolist() == [True]
        prime(seen,**kwargs)
        raise ReachedReconstructionBank
    monkeypatch.setattr(cs,'prime_seen',primed)
    before = cs._concept_allocator.next_id
    with pytest.raises(ReachedReconstructionBank):
        BasicModel._prime_sentence_symbols(model,0)
    assert calls == ['prediction']
    assert cs._concept_allocator.next_id == before and len(_candidates(cs)) == 0
