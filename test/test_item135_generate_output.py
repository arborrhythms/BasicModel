"""One generate output action emits one pending word."""
import torch

from test_item14_single_output import running


def test_a_walk_can_choose_output_twice_after_assessment_opens_it(tmp_path, monkeypatch):
    model = running(tmp_path, monkeypatch, 'attend done')
    try:
        language = model.languageSpace
        assert 'output' in language.generate_operators
        width = language._generate_policy_width
        event = torch.rand(1, 2, width)
        ids = torch.tensor([[1, 2]])
        def walk():
            with torch.no_grad():
                return model._output_generate_walk(event, 3, basis=event,
                    basis_valid=torch.ones(1, 2, dtype=torch.bool), initial_depth=torch.tensor([2]),
                    initial_references=ids, return_references=True, return_trace=True)
        (unused, count, pending, *_), refs = walk()
        assert count.item() == 0 and pending.item() and not refs.any()
        language.make_available('output')
        (words, count, pending, _, actions, *_), refs = walk()
        assert count.item() == 2 and not pending.item()
        assert torch.equal(refs[:, :2], ids)
        assert torch.equal(words[:, :2], event)
        output = len(language._generate_binary_ops) + len(language._generate_unary_ops)
        assert actions.tolist() == [[output, output, -1]]
    finally:
        model.End()
