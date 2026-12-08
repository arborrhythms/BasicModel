"""An unsigned Sigma over independent for/against lanes."""
import torch
from torch import nn


class Sigma4(nn.Module):
    """A rectangular map with four independent bounded routes per place.

    Tensors end in [lane, coordinate]. Both sums remain available to the
    next operation. The normalized transpose acts on sums before charting.
    """
    def __init__(self, inputs, outputs):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(2, outputs, 2, inputs))
        nn.init.uniform_(self.weight, 0., min(1., inputs ** -.5))
        from Layers import bound_weights
        bound_weights(self.weight, 0., 1.)

    def routes(self):
        from Layers import weight_read
        return weight_read(self.weight, 0., 1.)

    def sums(self, value):
        return torch.einsum('...ci,abci->...ab', value, self.routes())

    def forward(self, value):
        return self.sums(value).tanh()

    def back_sums(self, sums):
        weights = self.routes()
        squared_norm = weights.square().sum((-1, -2))
        norm_floor = 2.0 ** -24 if sums.dtype != torch.float16 else 2.0 ** -6
        normalized = sums / torch.where(squared_norm > norm_floor, squared_norm, 1.)
        return torch.einsum('...ab,abci->...ci', normalized, weights)
