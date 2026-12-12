"""The greedy compose stop's reconstruction-only credit."""
import torch
from Language import OperationSelectionLayer
from test_compose_operations import Add, Negate
from chooser_steering import stand_in


def test_greedy_stop_has_operand_gradient_and_no_chooser_gradient():
    layer = OperationSelectionLayer(d_model=1, ops=[Add()], unary_ops=[Negate()])
    stand_in(layer)
    with torch.no_grad():
        layer.stand_in.stop.fill_(100.)
    x = torch.tensor([[[2.], [3.]]], requires_grad=True)
    _, path, route = layer(x, slots=2)
    assert route['stopped'].all()
    path.sum().backward()
    torch.testing.assert_close(x.grad, torch.ones_like(x))
    assert all(p.grad is None for p in layer.parameters())
