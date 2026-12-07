"""Verb-only illumination, followed by a noun-only read through the lit Pi units."""
import itertools
import pytest
import torch
from torch import nn
from Layers import PiLayer3, SigmaLayer3
from test_cs_sparse_weights import _cs


class IlluminatedProcess(nn.Module):
    def __init__(self, hard, units=24):
        super().__init__()
        self.hard = hard
        self.units = units
        self.pi = PiLayer3(6, units, free=True)
        self.sigma = SigmaLayer3(2 * units, units + 2)
        with torch.no_grad():
            self.pi.raw.zero_()
            for j in range(units):
                self.pi.raw[:, j % 6, j] = 1.
            self.sigma.weight.normal_(0., .15)

    def forward(self, features, illumination):
        products = self.pi(features) * illumination.unsqueeze(-2)
        return self.sigma(products.flatten(-2))

    def verb_state(self, verb):
        cue = torch.full((len(verb), 2, 6), .1)
        cue[torch.arange(len(verb)), :, verb] = 1.
        everything = cue.new_ones(len(verb), self.units)
        drive = self(cue, everything)[:, :self.units]
        if self.hard:
            # Exact membership forward; sigmoid surrogate only in backprop.
            soft = torch.sigmoid(4 * drive)
            return (drive > 0).to(drive) + (soft - soft.detach())
        return drive.clamp(0., 1.)

    def process_noun(self, levels, selected, state):
        inputs = levels.new_full((*levels.shape[:2], 2, 6), .1)
        focus = torch.arange(2) == selected[:, None]
        inputs[..., 2] = focus[:, :, None]
        inputs[..., 3] = (~focus)[:, :, None]
        inputs[..., 4] = levels
        inputs[..., 5] = 1.
        return self(inputs, state[:, None])[..., -2:]


def scenes(pairs, values):
    rows = list(itertools.product(pairs, itertools.product(values, repeat=4)))
    verb, selected = torch.tensor([p for p, _ in rows]).T
    levels = torch.tensor([v for _, v in rows]).reshape(-1, 2, 2)
    target = levels.clone()
    target[torch.arange(len(rows)), selected] += (1 - 2 * verb[:, None]) * torch.tensor([.2, -.2])
    return verb, selected, levels, target


def delayed_state(space, state):
    # Reuse the native concept unit delay at evaluation. Its write detaches
    # evidence, so training unrolls the identical one-step forward value.
    rows = torch.arange(state.shape[1])
    evidence = torch.stack((state, torch.zeros_like(state)), -1).transpose(0, 1)
    space.clear_delay()
    space.keep_concept_activations(evidence.unsqueeze(2), rows)
    space.step_percept_delay()
    return space.delayed_concepts(rows, len(state), state.device)[..., 0].T


@pytest.mark.parametrize("hard", [True, False], ids=["binary", "graded"])
def test_verb_selects_the_process_units_for_the_following_noun(hard):
    space = _cs(nS=64)
    train = scenes([(0, 0), (0, 1), (1, 0)], [.3, .7])
    held = scenes([(1, 1)], [.35, .5, .65])
    for seed in (13, 27, 41):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            net = IlluminatedProcess(hard)
        opt = torch.optim.Adam(net.parameters(), lr=.012)
        verb, selected, levels, target = train
        for _ in range(600):
            pred = net.process_noun(levels, selected, net.verb_state(verb))
            opt.zero_grad()
            (pred - target).square().mean().backward()
            opt.step()
        with torch.no_grad():
            verb, selected, levels, target = held
            cues = net.verb_state(torch.tensor([0, 1]))
            state = delayed_state(space, cues)
            torch.testing.assert_close(state, cues)
            def read(mask):
                return net.process_noun(levels, selected, mask.expand(len(verb), -1))
            dim, bright = read(state[1]), read(state[0])
            lit = state > 0
            # Keep each verb's strengths only on units lit by BOTH verbs.
            common = lit.all(0)
            common_effect = (read(state[0]*common) - read(state[1]*common))[:,1,0].mean()
            full = read(torch.ones_like(state[0]))
            dark = read(torch.zeros_like(state[0]))
            effect = (bright - dim).mean(0)
            errors = (dim - target).abs().mean((0, 2))
            # For a neutral unconditioned forecast score both counterfactual exits.
            bright_target = target.clone()
            bright_target[:, 1] += torch.tensor([.4, -.4])
            full_error = ((full[:, 1] - bright_target[:, 1]).abs().mean()
                          + (full[:, 1] - target[:, 1]).abs().mean()) / 2
            learned_error = ((bright[:, 1] - bright_target[:, 1]).abs().mean()
                             + errors[1]) / 2
            print(f'seed={seed} lit={lit.sum(-1).tolist()} overlap={int(common.sum())} '
                  f'held_MAE_other_selected={errors.tolist()} '
                  f'swap_effect={effect.tolist()} common_effect={float(common_effect):.4f} '
                  f'full_MAE={float(full_error):.4f} selected_MAE={float(learned_error):.4f}')
            assert dark.count_nonzero() == 0
            assert (lit[0] != lit[1]).any()
            assert learned_error < full_error
            assert effect[1, 0] > .25 and effect[1, 1] < -.25
            if hard:
                assert errors[1] < .05
                assert (bright - dim)[:, 0].abs().max() < .01
                assert common_effect == 0
