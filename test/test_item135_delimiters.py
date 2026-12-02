"""Grammar roles for delimiters are learned independently of the byte cut."""
import torch

from test_item14_single_output import running


def test_sixteen_unbound_delimiters_receive_grammar_credit(tmp_path, monkeypatch):
    model = running(tmp_path, monkeypatch, 'attend done Delimiter1 Delimiter16')
    try:
        language = model.languageSpace
        assert language.delimiter_names == tuple(f'Delimiter{i}' for i in range(1, 17))
        previous = torch.rand(3, language.delimiter_effect.shape[1])
        with torch.no_grad():
            language.delimiter_effect[0].fill_(1)
            language.delimiter_effect[-1].fill_(-1)
        seen = torch.tensor([True, False, True])
        byte = torch.tensor([41, 65, 63])
        after = language.read_delimiter(previous, byte, seen)
        assert torch.equal(after[1], previous[1])
        after.sum().backward()
        for role, enabled in enumerate((True,) + (False,) * 14 + (True,)):
            assert bool(language.delimiter_effect.grad[role].abs().sum()) == enabled
        grad = language.delimiter_binding.weight.grad
        assert grad[41].abs().sum() > 0 and grad[63].abs().sum() > 0
        assert grad[65].eq(0).all()
    finally:
        model.End()
