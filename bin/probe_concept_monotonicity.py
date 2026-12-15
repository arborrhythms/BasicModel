"""Audit the positive evidence path without applying explicit negation."""
import argparse
import json

import torch
from ConceptEvidence import colocate, coincidence
from ConceptPlacement import em_placement_step
from Layers import Pi4, Sigma4
from probe_concept_movement import interaction, move, student


def decreases(layer, low, high):
    """Count coordinates that fall for an ordered input pair."""
    return int((layer(high) < layer(low)).sum())


@torch.no_grad()
def audit(owner):
    # Fixed support throughout these comparisons. Increase just the for lane.
    lower = torch.rand(128, 8, 2)
    upper = lower.clone()
    upper[..., 0] += (1 - lower[..., 0]) * torch.rand_like(lower[..., 0])
    result = {}
    for label, layer in [('Pi4', Pi4(8, 8, lane_dim=-1)),
                         ('Sigma4_nonnegative', Sigma4(8, 8, nonneg=True)),
                         ('Sigma4_default', Sigma4(8, 8))]:
        result[label] = decreases(layer, lower, upper)
    store = owner._concept_allocator.layer(0)
    result['orders'] = []
    for order, sigma in enumerate((owner.order_zero, *store.orders)):
        if not sigma.n_candidates:
            continue
        start, end = sigma.source_range if order else (0, owner.basic_percepts.capacity)
        weights = sigma.candidate_weight[:, start:end]
        record = dict(order=order, negative=int((weights < 0).sum()), total=weights.numel(),
                      collapse=bool(sigma.negation.scale))
        # One real legal column on each side of the weight sign, using
        # the same row with the same input coordinate at two levels.
        for label, flat in [('minimum', weights.argmin()), ('maximum', weights.argmax())]:
            row, col = divmod(int(flat), weights.shape[1])
            levels = weights.new_tensor([.25, .75])
            lanes = torch.stack((levels, torch.zeros_like(levels)), -1).reshape(1, 2, 1, 2)
            out = sigma(lanes, torch.tensor([start + col]), torch.tensor([row + sigma.full_start]),
                        paired=True, presence=order == 0)
            record[label] = dict(local_row=row, column=start + col, coefficient=float(weights[row, col]),
                                 lanes=out.reshape(2, 2).tolist())
        # Restrict the counterexample to seated inputs. Hold one
        # excitatory input fixed and increase a second, inhibitory one.
        active = sorted(owner.basic_percepts.promoted_rows if not order else
                        (r for r in store._tensor_row_keys if start <= r < end))
        if active:
            active = torch.tensor(active)
            live = weights.index_select(1, active - start)
            record.update(live_negative=int((live < 0).sum()), live_total=live.numel())
            low, high = live.min(1), live.max(1)
            can_test = (low.values < 0) & (high.values > 0)
            if can_test.any():
                row = int(torch.where(can_test, -low.values, 0.).argmax())
                inputs = active[torch.stack((high.indices[row], low.indices[row]))]
                # Keep the symbol contribution positive before adding the bias.
                level = min(.75, float(-.75 * high.values[row] / low.values[row]))
                levels = weights.new_tensor([[1., 1.], [level / 3, level]])
                lanes = torch.stack((levels, torch.zeros_like(levels)), -1).unsqueeze(2)
                if order:
                    inputs = torch.cat((inputs, inputs.new_tensor([sigma._bias_column])))
                    lanes = torch.cat((lanes, lanes[:1]))
                out = sigma(lanes, inputs, torch.tensor([row + sigma.full_start]),
                            paired=True, presence=order == 0)
                record['ordered_pair'] = dict(local_row=row, columns=inputs.tolist(),
                                              inputs=lanes[:, :, 0, 0].T.tolist(), output=out.reshape(2, 2).tolist())
        pi = store.field_pi[order]
        if pi.n_candidates:
            x = torch.rand(16, 1, 2, pi.nInput)
            y = x + (1 - x) * torch.rand_like(x)
            stated = x.new_zeros(pi.nOutput, *x.shape[:-1])
            record['field_pi_decreases'] = decreases(lambda z: pi(z, stated)[0], x, y)
        result['orders'].append(record)
    # Adding a nonempty operand changes the set of multiplied factors.
    support = coincidence(torch.tensor([[[0, 1], [0, 1]]]))
    result['temporal_product'] = [float(colocate(torch.tensor([[[[.8, 0.], [x, 0.]]]]),
                                                 support)[0, 0, 0, 0]) for x in (0., .25, .5)]
    # The first head starts below the second in the coordinate order.
    # The second is constant while the first tracks a third and opposes
    # a fourth. Neither the movement nor the input invokes negate().
    initial = torch.tensor([[1., 1.], [1., 2.], [2., 0.], [0., 2.]], device='cpu', dtype=torch.double)
    activity = initial.new_tensor([[1., .5, 1., 0.], [0., .5, 0., 1.]])
    result['placement'] = {'before': initial[:2].tolist()}
    for name, balanced in [('centered', False), ('balanced', True)]:
        changed = move(initial, interaction(activity, balanced), .1, 1)
        result['placement'][name] = changed[:2].tolist()
    em_in = torch.tensor([[0.5, 0.5], [0.5, 1.0]])
    em_parts = torch.tensor([[False, False], [True, False]])
    em_delta = torch.tensor([[1.0, 1.0], [-1.0, -1.0]])
    em_out = em_placement_step(em_in, delta=em_delta, parts=em_parts, rate=0.2)
    result['placement']['em'] = {
        'after': em_out.tolist(),
        'violations': int((em_out[0] > em_out[1]).sum()),
    }
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', default='data/MM_early.xml')
    parser.add_argument('--resume')
    args = parser.parse_args()
    model = student(args.model, args.resume)
    try:
        print(json.dumps(audit(model._concept_owner())))
    finally:
        model.End()
