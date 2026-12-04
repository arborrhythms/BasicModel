"""A sentence inverse consumes only that sentence’s grammar leaves."""
import pytest
import torch


@pytest.mark.parametrize('gradient', [False, True])
@pytest.mark.parametrize('whitespace_mask', [False, True])
def test_sentence_inverse_respects_grammar_leaf_mask(monkeypatch, whitespace_mask, gradient):
    from pathlib import Path
    import Models
    import util
    from test_mm_xor import _fresh_model
    monkeypatch.setattr(util, 'TheCompileBackend', 'none')
    def eager_while(condition, body, values):
        while bool(condition(*values)):
            values = body(*values)
        return values
    monkeypatch.setattr(torch, 'while_loop', eager_while)
    model, _, _ = _fresh_model(str(Path(Models.__file__).resolve().parents[1] / 'data/XOR_grammar.xml'))
    try:
        # This fixture supplies a one-leaf derivation. The free decoder's
        # randomly initialized inverse preference is not the scope under test.
        from test_output_walk import _stop
        _stop(model)
        isp = model.inputSpace
        width = 2 if whitespace_mask else 1
        isp._word_active_mask = torch.ones(1, width, dtype=torch.bool)
        isp._ar_grammar_leaf_mask = (torch.tensor([[True, False]])
                                    if whitespace_mask else None)
        model._prepare_reconstruction_choices(1, width, torch.device('cpu'))
        dimension = int(model.conceptualSpace.stm.concept_dim)
        atoms = torch.arange(2 * dimension, dtype=torch.float32).reshape(1, 2, dimension).add(1).div(2 * dimension + 1)
        roots = atoms.new_zeros(1, 1, 3 * dimension)
        roots[:, :, :dimension] = atoms[:, :1]
        depths = torch.ones(1, 1, dtype=torch.long)
        reference = atoms.new_zeros(1, width, dimension)
        reference[:, 0] = atoms[:, 0]
        if whitespace_mask:
            reference[:, 1] = atoms[:, 1]
        with torch.set_grad_enabled(gradient):
            recovered, idea_cost, byte_cost, unavailable, costs = model._reconstruct_sentences(
                atoms[:, 0], reference, roots, depths,
                roots[:, 0].reshape(1, 3, dimension), depths[:, 0], torch.tensor(0),
                candidate_basis=(atoms, torch.ones(1, 2, dtype=torch.bool)), keep_ideas=True)
        assert not bool(unavailable.any())
        torch.testing.assert_close(recovered[:, 0], atoms[:, 0], rtol=0, atol=0)
        if whitespace_mask:
            assert not bool(recovered[:, 1:].any())
        assert not bool(idea_cost.any())
        assert not bool(byte_cost.any())
    finally:
        model.End()
        model.symbolSpace.soft_reset()
        torch._dynamo.reset()
