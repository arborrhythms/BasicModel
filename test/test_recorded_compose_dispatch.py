"""A recorded compose step executes its selected operator, without rescoring."""
import pytest
import torch

from test_reverse_traversal import _traversal_model


def test_recorded_binary_executes_only_selected_operators(tmp_path, monkeypatch):
    model = _traversal_model(tmp_path)
    try:
        language = model.attention.control
        binary = language._tree_layer(2)
        names = list(binary.op_names)
        chosen = names.index("sum")
        calls = []
        for name, op in zip(names, binary.ops):
            original = op.forward_with_context

            def observe(*args, _original=original, _name=name, **kwargs):
                calls.append(_name)
                return _original(*args, **kwargs)

            monkeypatch.setattr(op, "forward_with_context", observe)
        width = int(model.conceptualSpace.stm.concept_dim)
        left, right = torch.rand(2, width), torch.rand(2, width)
        language.forward_binary_step(
            left, right, torch.full((2,), chosen), torch.tensor([True, False]))
        assert calls == ["sum"]
        calls.clear()
        language.forward_binary_step(
            left, right, torch.full((2,), chosen), torch.zeros(2, dtype=torch.bool))
        assert calls == []
    finally:
        model.End()
        model.symbolSpace.soft_reset()


@pytest.mark.parametrize("compiled", [False, True])
def test_recorded_dispatch_preserves_values_and_gradients_for_mixed_rows(tmp_path, compiled):
    model = _traversal_model(tmp_path)
    try:
        language = model.attention.control
        binary = language._tree_layer(2)
        names = list(binary.op_names)
        selected = torch.tensor([names.index("sum"), names.index("change"), 0])
        valid = torch.tensor([True, True, False])
        # The actual replay supplies two views of the same stack storage.
        torch.manual_seed(461)
        width = int(model.conceptualSpace.stm.concept_dim)
        operands = (torch.rand(3, 2, width) * .8 + .1).requires_grad_()
        left, right = operands[:, 1], operands[:, 0]
        window = torch.stack((left, right), dim=1)
        candidates = binary._stacked_reduced(window)[:, 0]
        indices = selected[:, None, None].expand(-1, 1, width)
        expected = torch.where(valid[:, None], candidates.gather(1, indices)[:, 0], right)
        # The operators' parameters are out of autograd, the local session's
        # rule (4011121613): nothing differentiates them any more, so the two
        # dispatches are compared in their values and in their derivative at
        # the operands, the stack storage both read.
        assert not any(p.requires_grad for p in binary.parameters())
        expected_grad, = torch.autograd.grad(expected.square().sum(), operands)
        call = language.forward_binary_step
        if compiled:
            call = torch.compile(call, backend="eager", fullgraph=True)
        actual = call(left, right, selected, valid)
        actual_grad, = torch.autograd.grad(actual.square().sum(), operands)
        torch.testing.assert_close(actual, expected)
        assert expected_grad.ne(0).any()
        torch.testing.assert_close(actual_grad, expected_grad, atol=2e-6, rtol=2e-5)
    finally:
        model.End()
        model.symbolSpace.soft_reset()
