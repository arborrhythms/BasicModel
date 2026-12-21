"""Exchange only the order-one post-cognition state after B as the common A arrives."""
import torch

import IntensionProcess
from Assessment import preserved
from ModelAttention import stage_symbol_bank
from SymbolField import opening_symbol_reading, opening_transition_loss
from reading_fixtures import use_eager_reading
from test_item16_naming import naming_model, word_of
from test_item16_scene_field import known, present


def _cognize_round(owner, prior_opening):
    """Let order one cognize the previous opening and retain the other orders' opening values."""
    opened = owner._concept_delay_opening[:, :, None, :]
    with torch.no_grad():
        post = IntensionProcess.process(
            owner, opened, previous=prior_opening,
            include_wholes=True, include_parts=False,
        ).squeeze(2)
        # Multiple orders can otherwise encode the same prefix independently
        # in this one upwards pass. The intervention trains and tests the
        # first lift with all other delay coordinates held at the opening.
        lo, hi = owner.order_slice(1)
        post = torch.cat((opened[:lo, :, 0], post[lo:hi], opened[hi:, :, 0]))
        if getattr(owner, '_concept_delay_post', None) is not None:
            owner._concept_delay_post.copy_(post)
    return post


def test_exchange_order_one_after_b_swaps_the_exit_from_a(tmp_path, monkeypatch):
    # The case shapes order zero, the order-one Sigma and the predictor by
    # gradient descent before it exchanges anything. Under
    # ``training.inverseSigmaPi`` those modules are no optimizer's and take
    # no gradient, so the case builds its model with that local learning
    # off, and with the linear predictor its Adam replay was written for.
    import test_compiled_word_chunk as built
    tiny = built._tiny_canonical_model

    def autograd(*args, **kwargs):
        kwargs['training_overrides'] = dict(kwargs.get('training_overrides') or {}, inverseSigmaPi=False)
        kwargs['architecture_overrides'] = dict(kwargs.get('architecture_overrides') or {}, sigmaPiPredictors=False, sparseGraph=False)
        return tiny(*args, **kwargs)
    monkeypatch.setattr(built, '_tiny_canonical_model', autograd)
    model = naming_model(tmp_path, monkeypatch, concept_rows=96, concept_meaning_width=8)
    assert not model.inverse_sigma_pi
    assert not model.symbolSpace.expectation.word_predictor.use_sigma_pi
    use_eager_reading(monkeypatch)
    owner = model._concept_owner()
    paths = ('pbac', 'qbad')

    def show(letter, train):
        present(model, [dict(text=letter, scene=None)], train=train)

    try:
        for letter in 'pqbacd':
            known(model, [dict(text=letter, scene=None)])

        # Strengthen Order-0 recognition on the 6 known letters so each exit symbol has matched presence.
        oz = owner.order_zero
        oz_opt = torch.optim.Adam([p for p in oz.parameters() if p.requires_grad], lr=0.25)
        predictor = model.symbolSpace.expectation
        stage_symbol_bank(model, predictor)
        seats = predictor._bank_addresses.clone()
        ids = predictor._bank_ids.tolist()
        seat_of = {letter: int(seats[ids.index(word_of(model, letter))]) for letter in 'pqbacd'}
        letter_seats = set(seat_of.values())
        pairs = [(p, r) for p, r in owner._concept_allocator.brought.items() if r in letter_seats]
        if pairs:
            k = len(pairs)
            eye = torch.zeros(k, k, 1, 2)
            eye[torch.arange(k), torch.arange(k), 0, 0] = 1.0
            target_oz = torch.eye(k) * 0.85
            in_p = [p for p, _ in pairs]
            out_r = torch.tensor([r for _, r in pairs], dtype=torch.long)
            for _ in range(240):
                lanes = oz(eye, in_p, out_r, paired=True, presence=True)[:, :, 0]
                # Learn recognition from both poles. A negative response
                # has no derivative through its clamped positive lane.
                vals = lanes[..., 0] - lanes[..., 1]
                if (vals.detach() - target_oz).abs().max() < .05:
                    break
                loss_oz = (vals - target_oz).square().mean()
                oz_opt.zero_grad()
                loss_oz.backward()
                oz_opt.step()
        first_order_seats = seats[predictor._bank_orders == 1]
        assert len(first_order_seats) >= 8 and owner.percept_delay
        # Delay buffers are in physical concept coordinates. Exchange the
        # whole native order, including concepts without a principal symbol.
        lower, upper = owner.order_slice(1)
        first_order = slice(lower, upper)

        # Wire a small distributed pool of Order-1 rows to read B currently and P/Q delayed,
        # leaving their weights at their random initialization and relying on native placement codes.
        pool = first_order_seats[:8].tolist()
        book = owner.similarity_codebook
        derived = getattr(book, 'mereology', None)
        with torch.no_grad():
            for idx_row, row in enumerate(pool):
                if derived is not None and derived.meaning_pairs:
                    if float(derived.placement[row].norm()) == 0.0:
                        derived.placement[row, idx_row % derived.meaning_pairs] = 1.0
                    if hasattr(book, 'trust') and float(book.trust.lengths[row, 0]) == 0.0:
                        book.trust.lengths.data[row, 0] = 1.0
                owner.add_concept_edge(row, seat_of['b'])
                owner.link_delayed_concept(row, seat_of['p'])
                owner.link_delayed_concept(row, seat_of['q'])
        if derived is not None:
            derived.begin_forward()
        stage_symbol_bank(model, predictor)

        # Collect path transitions with focused cognitive rounds after each step.
        obs = {}
        for letter in 'pqbacd':
            with preserved(model):
                owner.clear_delay()
                show(letter, False)
                obs[letter] = owner._concept_delay_opening.clone()

        # Train the distributed Order-1 Sigma pool continuously to distinguish P-B from Q-B.
        store = owner._concept_allocator.layer(0)
        sigma1 = store.orders[0]
        sigma_opt = torch.optim.Adam([p for p in sigma1.parameters() if p.requires_grad], lr=0.1)
        for _ in range(60):
            hp = IntensionProcess.process(
                owner, obs['b'][:, :, None, :], previous=obs['p'][:, :, None, :],
                include_wholes=True, include_parts=False,
            ).squeeze(2)[first_order, 0, 0]
            hq = IntensionProcess.process(
                owner, obs['b'][:, :, None, :], previous=obs['q'][:, :, None, :],
                include_wholes=True, include_parts=False,
            ).squeeze(2)[first_order, 0, 0]
            cos = torch.nn.functional.cosine_similarity(hp.unsqueeze(0), hq.unsqueeze(0)).mean()
            loss_s = cos.square() + (0.5 - hp.norm()).relu() + (0.5 - hq.norm()).relu()
            sigma_opt.zero_grad()
            loss_s.backward()
            sigma_opt.step()

        episodes = []
        for path in paths:
            with preserved(model):
                owner.clear_delay()
                prev_open = None
                prev_post = None
                for step_idx, letter in enumerate(path):
                    show(letter, False)
                    cur_open = owner._concept_delay_opening.clone()
                    cur_post = _cognize_round(owner, prev_open)
                    if step_idx == 2:
                        # Entry A -> next step will be C or D, conditioned on B's post-cognition state.
                        b_post = prev_post.clone()
                        a_open = cur_open.clone()
                    elif step_idx == 3:
                        episodes.append((b_post, a_open, cur_open.clone()))
                    prev_open, prev_post = cur_open, cur_post

        # P and Q may distinguish the target through order one only.
        # A differing opening would let the predictor identify its exit
        # without using the exchanged memory at all.
        torch.testing.assert_close(episodes[0][0][:lower], episodes[1][0][:lower], atol=0., rtol=0.)
        torch.testing.assert_close(episodes[0][0][upper:], episodes[1][0][upper:], atol=0., rtol=0.)
        torch.testing.assert_close(episodes[0][1], episodes[1][1], atol=0., rtol=0.)

        # Train the shared symbol predictor on the observed A -> C/D transitions conditioned on B's post-cognition field.
        ep_reads = [
            (opening_symbol_reading(owner, b_post_step),
             opening_symbol_reading(owner, a_step),
             opening_symbol_reading(owner, exit_step))
            for b_post_step, a_step, exit_step in episodes
        ]
        # Train both paths in one balanced batch. The bank contains many
        # rows with constant targets on both paths. Keep their ordinary
        # two-lane BCE, and give the changing portion of the observed
        # exit fields an equal share of the objective.
        prior, current, target = (
            torch.cat([reading[seats].transpose(0, 1) for reading in fields], dim=0)
            .detach().clamp(0., 1.) for fields in zip(*ep_reads)
        )
        prior_field, current_field, next_field = (torch.cat(fields, 1) for fields in zip(*ep_reads))
        present_rows = torch.ones(len(target), dtype=torch.bool, device=target.device)
        change = (target[0] - target[1]).abs()
        assert change.sum() > 0, 'the observed exits must differ'
        exits = [ids.index(word_of(model, letter)) for letter in 'cd']
        expected = target[:, exits, 0]
        target_margin = expected[:, 0] - expected[:, 1]
        assert target_margin[0] > 0 > target_margin[1], f'ambiguous physical exits: {expected.tolist()}'
        optimizer = torch.optim.Adam(predictor.parameters(), lr=.015)
        converged = False
        for _ in range(2400):
            logits = predictor.sequence_logits(current, previous=prior)
            estimate = logits.detach().sigmoid()[:, exits, 0]
            margin = estimate[:, 0] - estimate[:, 1]
            if ((target_margin.sign() * margin) >= .75 * target_margin.abs()).all():
                converged = True
                break
            error = torch.nn.functional.binary_cross_entropy_with_logits(logits, target, reduction='none')
            ordinary, active = opening_transition_loss(
                predictor, current_field, next_field, present_rows, prior=prior_field)
            assert active.all()
            loss = .5 * (ordinary.mean() + (error * change).sum() / (len(target) * change.sum()))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        assert converged, f'training margins {margin.tolist()}, native exit margins {target_margin.tolist()}'

        openings_b = []
        histories = []
        for path in paths:
            with preserved(model):
                owner.clear_delay()
                prev_open = None
                for letter in path[:2]:
                    show(letter, False)
                    cur_open = owner._concept_delay_opening.clone()
                    cur_post = _cognize_round(owner, prev_open)
                    prev_open = cur_open
                openings_b.append(cur_open[first_order].clone())
                histories.append(owner._concept_delay_post[first_order].clone())

        # B's opening itself is delay-free, whereas B's post-cognition Order-1 field distinguishes P vs Q.
        torch.testing.assert_close(openings_b[0], openings_b[1], atol=0.0, rtol=0.0)
        assert not torch.allclose(histories[0], histories[1], atol=1e-4, rtol=0.0)

        results = []
        for exchange in (False, True):
            margins = []
            for index, path in enumerate(paths):
                with preserved(model):
                    owner.clear_delay()
                    prev_open = None
                    for letter in path[:2]:
                        show(letter, False)
                        cur_open = owner._concept_delay_opening.clone()
                        _cognize_round(owner, prev_open)
                        prev_open = cur_open
                    torch.testing.assert_close(owner._concept_delay_post[first_order], histories[index])
                    if exchange:
                        owner._concept_delay_post[first_order].copy_(histories[1 - index])
                    previous = opening_symbol_reading(owner, owner._concept_delay_post)[seats].transpose(0, 1).clone()
                    show('a', False)
                    current = opening_symbol_reading(owner, owner._concept_delay_opening)[seats].transpose(0, 1)
                    forecast = predictor.sequence_logits(current, previous=previous).sigmoid()
                    c, d = forecast[0, exits, 0].tolist()
                    margins.append(c - d)
            results.append(margins)
        (p, q), (swapped_p, swapped_q) = results
        assert p > 0 > q and swapped_p < 0 < swapped_q, f'C minus D for P/Q, intact and exchanged: {results}'
    finally:
        model.End()
