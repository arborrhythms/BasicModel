"""Item 1.3 two-pass lamp experiment with the existing shared Π–Σ stage."""

import torch

from ExtendPrototype import PiNotSigmaStage


def test_process_feedback_conditions_the_selected_lamp():
    # The two occurrence rows share every weight. The first two input seats
    # carry the previous output. The remaining seats hold current evidence.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(13)
        stage = PiNotSigmaStage(6, 32, 2)
    optimizer = torch.optim.Adam(stage.parameters(), lr=0.02)

    def predictions(examples, clear_feedback=False):
        verb, lamp, levels = examples
        batch = len(verb)
        cue = torch.zeros(batch, 2, 2, 6)
        cue[torch.arange(batch), :, 0, 2 + verb] = 1
        feedback = stage(cue)
        operand = torch.zeros_like(cue)
        if not clear_feedback:
            operand[..., :2] = feedback
        operand[torch.arange(batch), lamp, 0, 4] = 1
        operand[:, :, 0, 5] = levels
        operand[:, :, 1, 5] = 1 - levels
        return stage(operand)[..., 0]

    def examples(pairs):
        rows = [(verb, lamp, a, b) for verb, lamp in pairs
                for a in (0.3, 0.5, 0.7) for b in (0.3, 0.5, 0.7)]
        verb, lamp, a, b = zip(*rows)
        levels = torch.tensor(list(zip(a, b)))
        return torch.tensor(verb), torch.tensor(lamp), levels

    def target(data):
        verb, lamp, levels = data
        future = levels.clone()
        future[torch.arange(len(verb)), lamp] += (1 - 2 * verb) * 0.25
        return torch.stack((future, 1 - future), dim=-1)

    train = examples([(0, 0), (1, 0), (0, 1)])
    observed = target(train)
    for _ in range(240):
        loss = (predictions(train) - observed).square().mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    with torch.no_grad():
        held = examples([(1, 1)])
        predicted = predictions(held)
        expected = target(held)
        # Score each occurrence and evidence lane independently.
        assert (predicted - expected).abs().mean(dim=0).max() < 0.08
        swapped = examples([(0, 1)])
        effect = predictions(swapped) - predicted
        assert effect[:, 1, 0].mean() > 0.35
        assert effect[:, 1, 1].mean() < -0.35
        torch.testing.assert_close(predictions(swapped, True), predictions(held, True))
        other_lamp = examples([(1, 0)])
        moved = predictions(other_lamp) - predicted
        assert moved[:, 0, 0].mean() < -0.15
        assert moved[:, 1, 0].mean() > 0.15

        error = (predicted - expected).abs().mean(dim=0)
        print(f"Held-out mean absolute error [lamp, lane]: {error.tolist()}")
        print(f"Brighten minus dim at the selected lamp: {effect[:, 1].mean(dim=0).tolist()}")
