"""Regressions for Item 1.1 end-of-brick ephemeral runs, motor pressure, and multiword reading."""

from types import SimpleNamespace as NS

import pytest
import torch


@pytest.mark.usefixtures('eager_reading')
def test_first_sight_unseen_word_waits_for_end_of_brick_and_upgrades_cleanly(tmp_path_factory):
    from FieldReverse import codebook
    from test_word_store import _build

    model = _build(tmp_path_factory)
    ps = model.perceptualSpace
    store = ps.percept_store
    basic = model._concept_owner().basic_percepts
    raw = b'plumage'
    try:
        # Sight 1 mid-sentence: zero durable OR ephemeral allocation before end of brick.
        with torch.no_grad():
            model._lex_embed_stem(model.inputSpace.prepInput([raw.decode()]))
        assert raw not in store.identity.word_rows
        assert store.form_hits[raw] == 1
        assert raw not in basic._ephemeral_runs
        assert ps.form_links.read(ps.form_links.left.new_tensor([list(raw)]),
                                  ps.form_links.left.new_tensor([len(raw)]), admit=False).item() == -1

        # End of brick: install ephemeral run without polluting durable tables.
        model._flush_partspace_promotions()
        assert raw not in store.identity.word_rows
        assert raw not in basic.form_rows
        assert raw.decode() not in store.identity.added
        assert store.form_hits == {raw: 1}
        assert raw in basic._ephemeral_runs
        eph_row = basic._ephemeral_runs[raw]
        assert basic.runs[eph_row] == raw
        assert ps.form_links.read(ps.form_links.left.new_tensor([list(raw)]),
                                  ps.form_links.left.new_tensor([len(raw)]), admit=False).item() == -1

        # Sight 2 + end of brick (threshold=2): durable upgrade retires the ephemeral slot.
        with torch.no_grad():
            model._lex_embed_stem(model.inputSpace.prepInput([raw.decode()]))
        model._flush_partspace_promotions()
        assert raw in store.identity.word_rows
        assert raw in basic.form_rows
        assert raw not in basic._ephemeral_runs
        assert eph_row in basic._retired_ephemeral_rows
        assert eph_row not in basic.runs
        cb_rows, _ = codebook(basic)
        assert eph_row not in cb_rows

        # Bounded FIFO eviction never grows basic.index beyond cap + initial rows.
        base_rows = len(basic.index)
        byte_atoms = [store.identity.atoms[('part', chr(ord('a') + i))]
                      for i in range(6) if ('part', chr(ord('a') + i)) in store.identity.atoms]
        if len(byte_atoms) >= 3:
            cap = basic._ephemeral_cap
            for i in range(cap + 5):
                # Distinct 4-byte patterns over existing atoms
                w = bytes([ord('a') + ((i // (3 ** k)) % 3) for k in range(4)])
                atoms = [store.identity.atoms[('part', chr(b))] for b in w]
                basic.reserve_ephemeral_run(w, atoms, ())
            assert len(basic._ephemeral_runs) <= cap
            assert len(basic.index) <= base_rows + cap
    finally:
        model.End()


def test_motor_pressure_distinguishes_exact_repeat_from_near_match():
    from CognitiveState import CognitiveState
    from test_attention_look_act import _networks, _state

    net = _networks()
    state = _state()
    repeat_state = state._replace(previous=state.symbols.clone())
    near_symbols = state.symbols.clone()
    near_symbols[:, -1, 0] = near_symbols[:, -1, 0] + 0.5
    near_state = CognitiveState.from_open(near_symbols, primed=state.primed)._replace(
        previous=state.symbols.clone())
    no_prior_state = state._replace(previous=None)

    enc_none = net.shared(no_prior_state, None)
    enc_rep = net.shared(repeat_state, None)
    enc_near = net.shared(near_state, None)

    _, _, p_none = net.act.project_concepts(no_prior_state, encoded=enc_none, return_pressure=True)
    _, _, p_rep = net.act.project_concepts(repeat_state, encoded=enc_rep, return_pressure=True)
    _, _, p_near = net.act.project_concepts(near_state, encoded=enc_near, return_pressure=True)
    assert torch.allclose(p_none, torch.ones_like(p_none))
    assert torch.allclose(p_rep, torch.ones_like(p_rep))
    assert torch.allclose(p_near, torch.ones_like(p_near))

    # Near-match hits a higher pressure band while exact repeat hits band 0 only.
    g_near, = torch.autograd.grad(p_near.sum(), net.act.pressure)
    assert not g_near[0].any() and g_near[1:].abs().sum() > 0

    g_rep, = torch.autograd.grad(p_rep.sum(), net.act.pressure)
    assert g_rep[0].abs().sum() > 0 and not g_rep[1:].any()

    # Driving pressure down on near-match silences near-match while keeping exact repeat at 1.0.
    with torch.no_grad():
        net.act.pressure.sub_(g_near / g_near.norm().clamp_min(1e-8) * 2.0)
    _, _, p_rep_after = net.act.project_concepts(repeat_state, encoded=enc_rep, return_pressure=True)
    _, _, p_near_after = net.act.project_concepts(near_state, encoded=enc_near, return_pressure=True)
    _, _, p_none_after = net.act.project_concepts(no_prior_state, encoded=enc_none, return_pressure=True)
    assert torch.allclose(p_rep_after, torch.ones_like(p_rep_after))
    assert torch.allclose(p_none_after, torch.ones_like(p_none_after))
    assert float(p_near_after.detach().max()) < float(p_near.detach().min())

    # previous_band and current_band isolate exact repeats (band 0) from near-matches (bands 1+).
    mc_rep, _ = net.act.project_concepts(repeat_state, encoded=enc_rep)
    mc_near, _ = net.act.project_concepts(near_state, encoded=enc_near)
    gp_rep, gc_rep = torch.autograd.grad(mc_rep.sum(), (net.act.previous_band, net.act.current_band))
    gp_near, gc_near = torch.autograd.grad(mc_near.sum(), (net.act.previous_band, net.act.current_band))
    assert gp_rep[0].abs().sum() > 0 and not gp_rep[1:].any()
    assert gc_rep[0].abs().sum() > 0 and not gc_rep[1:].any()
    assert not gp_near[0].any() and gp_near[1:].abs().sum() > 0
    assert not gc_near[0].any() and gc_near[1:].abs().sum() > 0


def test_multiword_unread_text_and_ready_emission_credit():
    from SentenceAttends import Attends

    # 3-word cue: unread stays True until at least one live word is pushed (blocking [look, act, done]).
    live3 = torch.ones(1, 3, dtype=torch.bool)
    pushed = torch.tensor([[False, True, True, True, False]])
    path = NS(_walk_state=NS(live=live3), decision_column=lambda name: pushed)
    actions = torch.zeros(1, 6, dtype=torch.long)
    unread = Attends._unread_text(path, actions).tolist()[0]
    # pushed cumsum padded at left: [0, 0, 1, 2, 3, 3] == 0 -> [T, T, F, F, F, F]
    assert unread == [True, True, False, False, False, False]

    # Premature blind act during unseen rounds must not strip act credit from ready rounds.
    logits = torch.zeros(1, 4, 4, requires_grad=True)
    act_seq = torch.tensor([[3, 2, 3, 1]])  # round 0: premature blind act; round 1: push; round 2: ready act
    columns = dict(logits=logits, action=act_seq, eligible=torch.ones_like(act_seq, dtype=torch.bool),
                   failed=torch.zeros_like(act_seq, dtype=torch.bool))
    model = NS(languageSpace=NS(TREE_OPERATORS=('act',), not_trying_cost=8.), round_reverse_rules=False,
               _sentence_answer_questions=('a',), inputSpace=NS(data=NS(what=lambda q: NS(available=True, what=q))))
    chooser = NS(fragment_kinds=(), _push_menu_column=torch.tensor([2]), _tree_menu_columns=torch.tensor([3]))
    path_emit = NS(model=model, walk=NS(chooser=chooser), round_column=columns.get,
                   decision_column=lambda key: torch.tensor([[False, True, False]]),
                   _walk_state=NS(live=torch.ones(1, 1, dtype=torch.bool)),
                   _motor_output=True, _painted=(), _round_count=4, present=torch.tensor([True]),
                   _answer_charge=torch.tensor([4.]))
    Attends.silent_emission_loss(path_emit).sum().backward()
    # Round 2 is the ready (~unseen) first-stroke round; act still receives positive credit (negative CE grad).
    assert logits.grad[0, 2, 3] < 0


def test_sparse_sigma4_filtered_presence_matches_unfiltered_open_state():
    from Layers import NotLayer
    from SigmaPi4 import SparseSigma4

    for scale in (1.0, 0.0):
        sigma = SparseSigma4(12, 16, 4, n_candidates=4, nonlinear=True)
        sigma.negation = NotLayer(scale)
        if not scale:
            sigma.enable_four_route()
        sigma.full_start = 12
        inputs = torch.tensor([0, 1, 2, 3])
        cand_rows = torch.arange(12, 16)
        presence = torch.tensor([1.0, 0.4, 0.0, 0.8]).reshape(4, 1, 1)
        open_lanes = torch.stack((presence, presence), dim=-1)
        filtered = sigma.read_lanes(open_lanes, inputs, cand_rows, filtered_presence=True)
        assert filtered.abs().max() > 0
        if scale:
            single = torch.stack((presence, torch.zeros_like(presence)), dim=-1)
            expected = sigma.read_lanes(single, inputs, cand_rows, presence=True)
        else:
            single = torch.stack((presence, torch.zeros_like(presence)), dim=-1)
            expected = sigma.read_lanes(single, inputs, cand_rows)
        assert torch.allclose(filtered, expected, atol=1e-6)


@pytest.mark.usefixtures('eager_reading')
def test_order_zero_proprioception_candidates_start_silent_for_reverse(tmp_path_factory):
    from Salience import reverse
    from test_word_store import _build

    model = _build(tmp_path_factory)
    try:
        owner = model._concept_owner()
        assert owner.proprioceptive_rows > 0
        sigma = owner.install_order_zero()
        first_proprio = owner.proprioceptive_input(0)
        assert not sigma.candidate_weight[:, first_proprio:].any()
        cand_against = getattr(sigma, 'candidate_against', None)
        if cand_against is not None:
            assert not cand_against[:, first_proprio:].any()

        # Proprioception rows present during look() must not drown out a percept's own reverse() decoding.
        with torch.no_grad():
            model._lex_embed_stem(model.inputSpace.prepInput(['cat']))
        model._flush_partspace_promotions()
        basic = owner.basic_percepts
        atoms = [row for key, row in basic.index.items() if isinstance(key, tuple) and len(key) == 2 and key[1] == ()]
        target = atoms[0]
        rows = torch.arange(len(basic.index))
        streams = 1
        vals = sigma.candidate_weight.new_zeros((1, streams, 1, 2))
        vals[0, 0, 0] = 1.0
        proprio = sigma.candidate_weight.new_ones((streams, owner.proprioceptive_rows))
        # The reading shares one divisor with its unit reference
        # (``NormalizePercepts``, ``normalizationBias``); the reference's gain
        # undoes it on the way back, as ``PerceptField.restore_presence`` does.
        from SigmaPiOperator import divider
        assert owner.normalize_percepts and owner.normalization_bias
        shared, gain = divider(vals, bias=True)
        torch.testing.assert_close(shared, torch.full_like(vals, 1 / 3))
        z = owner._read_percept_lanes(
            shared, torch.tensor([target]), torch.arange(sigma.nOutput),
            publish=False, keep=False, present_only=True, proprio=proprio, partitioned=True,
        )
        pad = torch.nn.functional.pad(z, (0, 0, 0, 0, 0, 0, 0, int(owner.nVectors) - sigma.nOutput))
        lit = reverse(owner, pad, rows.tolist(), charted=True, present_only=True)[:, 0, 0]
        lit = divider.reverse(lit.detach(), gain[0, 0, 0, 0])
        assert int(lit.argmax()) == target and float(lit[target]) > 0.5
    finally:
        model.End()


@pytest.mark.usefixtures('eager_reading')
@pytest.mark.parametrize('inverse', [False, True], ids=['optimizer', 'inverse'])
def test_unsupervised_order_zero_backward_bounds_gradients_and_keeps_unseen_gate_alive(tmp_path_factory, monkeypatch, inverse):
    from Assessment import present_context
    from test_word_store import _build
    from util import TheXMLConfig

    get = TheXMLConfig.get
    monkeypatch.setattr(TheXMLConfig, 'get', lambda key, *args, **kwargs: (
        inverse if key == 'architecture.training.inverseSigmaPi' else get(key, *args, **kwargs)))
    model = _build(tmp_path_factory)
    try:
        owner = model._concept_owner()
        sigma = owner.install_order_zero()
        model.inputSpace.data.has_supervised_outputs = False

        opt = model.getOptimizer()
        opt.zero_grad()
        alloc = getattr(owner, '_concept_allocator', None)
        layer0 = None if alloc is None else alloc.layer(0)
        higher_sigmas = [s for s in getattr(layer0, 'orders', ()) if hasattr(s, 'bound_motor_gradients')]
        all_sigmas = [sigma, *higher_sigmas]
        if inverse:
            # Learning locally, the candidates are not autograd's: no
            # gradient reaches them for bound_motor_gradients to bound, and
            # the local learner bounds its own steps.
            for cand_sigma in all_sigmas:
                assert not cand_sigma.candidate_weight.requires_grad
                assert cand_sigma.candidate_weight.grad is None
                assert all(cand_sigma.candidate_weight is not p
                           for group in opt.param_groups for p in group['params'])
        else:
            _assert_candidate_gradients_bounded(model, opt, all_sigmas)

        # Multiple unsupervised presentations must not blind cross_weight_gate on unseen percept columns.
        opt.zero_grad()
        model.train()
        for word in ('Aster', 'Beryl', 'Linden', 'Sorrel'):
            present_context(model, (word,))
            model.dispatch_per_row_reset([True])
        wp = sigma.candidate_weight.detach().clamp_min(0.0)
        wn = sigma.candidate_against.detach().clamp_min(0.0)
        gate = sigma.cross_weight_gate(wp + wn)
        unseen_col = int(sigma.nInput) - owner.proprioceptive_rows - 10
        assert int((gate[:, unseen_col] > 0.5).sum()) > 0
    finally:
        model.End()


def _assert_candidate_gradients_bounded(model, opt, all_sigmas):
    """A synthetic extreme gradient on order zero's and the higher orders'
    candidates is clamped even without supervised outputs."""
    probe = sum(
        s.candidate_weight.sum()
        + (s.candidate_against.sum() if getattr(s, 'candidate_against', None) is not None else 0.0)
        for s in all_sigmas
    )
    prev_state = (
        getattr(model, '_sentence_backward', False),
        getattr(model, '_sentence_optimizer', None),
        getattr(model, '_sentence_cost_registry', None),
        getattr(model, '_single_sentence_objectives', None),
    )
    try:
        model._sentence_backward = True
        model._sentence_optimizer = opt
        model._sentence_cost_registry = model.errors
        model._single_sentence_objectives = {'probe': probe * 1e6}
        model._backward_training_loss(probe * 1e6, optimizer=opt)
    finally:
        (model._sentence_backward, model._sentence_optimizer,
         model._sentence_cost_registry, model._single_sentence_objectives) = prev_state
    for cand_sigma in all_sigmas:
        limit = cand_sigma._candidate_init_scale()
        assert cand_sigma.candidate_weight.grad is not None
        assert float(cand_sigma.candidate_weight.grad.abs().max()) <= limit + 1e-9
        if getattr(cand_sigma, 'candidate_against', None) is not None:
            assert cand_sigma.candidate_against.grad is not None
            assert float(cand_sigma.candidate_against.grad.abs().max()) <= limit + 1e-9


def test_sparse_sigma4_back_rows_lanes_scale_invariant_at_small_init():
    from Layers import NotLayer
    from SigmaPi4 import SparseSigma4

    sigma = SparseSigma4(12, 16, 4, n_candidates=4)
    sigma.negation = NotLayer(0.0)
    sigma.enable_four_route()
    sigma.full_start = 12
    with torch.no_grad():
        sigma.candidate_weight.fill_(1e-4)
        sigma.candidate_against.fill_(1e-4)
        sigma.candidate_weight[:, 3].zero_()
        sigma.candidate_against[:, 3].zero_()

    ask = torch.ones(16, 1, 2)
    back = sigma.back_rows_lanes(ask, torch.arange(4))
    assert torch.isfinite(back).all()
    assert float(back[:3].min()) > 0.99
    assert float(back[3].abs().max()) == 0.0


@pytest.mark.usefixtures('eager_reading')
def test_multi_reading_opening_preserves_delimiter_split_contrast(tmp_path_factory):
    from Assessment import present_context
    from test_word_store import _build

    model = _build(tmp_path_factory)
    try:
        owner = model._concept_owner()
        oz = owner.install_order_zero()
        model.eval()
        with torch.no_grad():
            model.wholeSpace.atom_level[ord('x')] = 8.0
            model.wholeSpace._predicate_masks()
        present_context(model, ('Aster',))
        with torch.no_grad():
            model.understand(model.inputSpace.prepInput(['Asterx']))
        prev = owner._concept_delay_previous[:oz.nOutput, 0]
        cur = owner._concept_delay_opening[:oz.nOutput, 0]
        assert int(owner._percept_field.values.shape[2]) > 1
        denom = max(float(cur.norm()), float(prev.norm()), 1e-8)
        chg = float((cur - prev).norm()) / denom
        assert chg > 0.05
    finally:
        model.End()


def test_boundary_evidence_accumulates_past_small_window_for_space_cut(tmp_path):
    from AgeChart import echo_lesson
    from test_wholespace_property_migration import _small_property_model

    model = _small_property_model(tmp_path)
    try:
        ws = model.wholeSpace
        with torch.no_grad():
            ws.atom_level.fill_(-4.0)
        ws.boundary_update_every = 4
        ws.boundary_recurrence = 3
        ws.boundary_learning_rate = 1.0
        echo_cases = echo_lesson()
        boilerplate = ('What was there?', 'What did you see?', 'Ash', 'Ashx', 'Bay', 'Bayx')
        for start in range(0, len(echo_cases), 4):
            for case in echo_cases[start:start + 4]:
                surface = torch.tensor([list(case.text.encode('utf8'))], dtype=torch.long)
                ws.observe_boundaries(surface)
                ws._update_boundary_predicates()
            for text in boilerplate:
                surface = torch.tensor([list(text.encode('utf8'))], dtype=torch.long)
                ws.observe_boundaries(surface)
                ws._update_boundary_predicates()
        assert float(ws.atom_level[ord(' ')]) > 0.0
        assert float(ws.atom_level[ord('x')]) < 0.0
    finally:
        model.End()


def test_unread_text_requires_push_and_allows_single_look_echo():
    from SentenceAttends import Attends

    live4 = torch.ones(1, 4, dtype=torch.bool)
    pushed = torch.tensor([[False, True, True, True]])
    actions = torch.zeros(1, 5, dtype=torch.long)

    path6 = NS(model=NS(attention_budget=6), _walk_state=NS(live=live4), decision_column=lambda _: pushed)
    assert Attends._unread_text(path6, actions).tolist()[0] == [True, True, False, False, False]

    path12 = NS(model=NS(attention_budget=12), _walk_state=NS(live=live4), decision_column=lambda _: pushed)
    assert Attends._unread_text(path12, actions).tolist()[0] == [True, True, False, False, False]


@pytest.mark.usefixtures('eager_reading')
def test_ephemeral_promotion_transfers_and_resets_recycled_order_zero_column(tmp_path_factory, monkeypatch):
    from test_word_store import _build
    from util import TheXMLConfig

    # The case moves the optimizer's moments of the order-zero candidates:
    # they have moments only when the candidates learn by autograd
    # (inverseSigmaPi false). Learning locally, they are not the optimizer's.
    get = TheXMLConfig.get
    monkeypatch.setattr(TheXMLConfig, 'get', lambda key, *args, **kwargs: (
        False if key == 'architecture.training.inverseSigmaPi' else get(key, *args, **kwargs)))
    model = _build(tmp_path_factory)
    try:
        owner = model._concept_owner()
        basic = owner.basic_percepts
        ps = model.perceptualSpace
        oz = owner.install_order_zero()

        # First sighting installs an ephemeral run for b'Bay'.
        with torch.no_grad():
            model._lex_embed_stem(model.inputSpace.prepInput(['Bay']))
        model._flush_partspace_promotions()
        assert b'Bay' in basic._ephemeral_runs
        r_ephem = basic._ephemeral_runs[b'Bay']

        # Exercise Adam's recycled-column state explicitly. The default
        # inverse learner now owns this parameter outside the optimizer.
        opt = torch.optim.Adam([oz.candidate_weight.requires_grad_(True)])
        model._optimizer = opt
        marker = oz.candidate_weight.new_full((oz.n_candidates,), 0.0123)
        with torch.no_grad():
            oz.candidate_weight[:, r_ephem].copy_(marker)
        loss = (oz.candidate_weight[:, r_ephem] * 1.0).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
        state_key = next(
            k for k, v in opt.state[oz.candidate_weight].items()
            if torch.is_tensor(v) and v.shape == oz.candidate_weight.shape
        )
        with torch.no_grad():
            oz.candidate_weight[:, r_ephem].copy_(marker)
            opt.state[oz.candidate_weight][state_key][:, r_ephem].fill_(0.5)

        # Repeated sightings promote b'Bay' to a durable row and retire r_ephem.
        threshold = int(ps.form_links.threshold)
        for _ in range(threshold):
            with torch.no_grad():
                model._lex_embed_stem(model.inputSpace.prepInput(['Bay']))
            model._flush_partspace_promotions()
        assert b'Bay' in basic.form_rows
        assert b'Bay' not in basic._ephemeral_runs
        dur_row = basic.form_rows[b'Bay'][0]
        assert torch.allclose(oz.candidate_weight[:, dur_row], marker)
        assert float(oz.candidate_weight[:, r_ephem].abs().max()) == 0.0
        assert float(opt.state[oz.candidate_weight][state_key][:, r_ephem].abs().max()) == 0.0

        # A recycled seat must lose its old activation even in a different stream.
        owner._make_delay('percept', basic.capacity, 2, oz.candidate_weight.device)
        traces = [owner._percept_delay_buf(key) for key in
                  ('_percept_delay_current', '_percept_delay_previous',
                   '_percept_pair_current', '_percept_pair_previous')]
        for trace in traces:
            trace[r_ephem, 1].fill_(1)
            trace[dur_row, 1].fill_(1)
        # A new unseen word b'Bayx' recycles r_ephem with fresh initialization and zeroed moments.
        with torch.no_grad():
            model._lex_embed_stem(model.inputSpace.prepInput(['Bayx']))
        model._flush_partspace_promotions()
        assert basic._ephemeral_runs.get(b'Bayx') == r_ephem
        for trace in traces:
            assert not trace[r_ephem, 1].any()
            assert trace[dur_row, 1].all()
        recycled_col = oz.candidate_weight[:, r_ephem]
        assert float(recycled_col.min()) >= 0.0
        assert float(recycled_col.max()) > 0.0
        # Reserve re-initializes with |N(0, 1)| * scale matching SparseSigma4._init_candidate_lanes.
        assert float(recycled_col.max()) <= 8.0 * oz._candidate_init_scale()
        assert not torch.allclose(recycled_col, marker)
        assert float(opt.state[oz.candidate_weight][state_key][:, r_ephem].abs().max()) == 0.0
    finally:
        model.End()


@pytest.mark.usefixtures('eager_reading')
def test_salience_above_matches_field_pi_on_forward_output(tmp_path_factory, monkeypatch):
    from Salience import descend_orders
    from test_word_store import _build
    from util import TheXMLConfig

    # Each concept's value is its own read of the rows below, so the way down
    # returns nothing. The order's masked softmax (``NormalizeConcepts``,
    # default true since 208fc64bae) divides that value after the read.
    get = TheXMLConfig.get
    monkeypatch.setattr(TheXMLConfig, 'get', lambda key, *args, **kwargs: (
        False if key == 'architecture.NormalizeConcepts' else get(key, *args, **kwargs)))
    model = _build(tmp_path_factory)
    try:
        owner = model._concept_owner()
        oz = owner.install_order_zero()
        store = owner._concept_allocator.layer(0)
        assert hasattr(store, 'field_pi') and oz.n_candidates > 0
        assert not owner.normalize_concepts
        model.eval()
        with torch.no_grad():
            model.understand(model.inputSpace.prepInput(['1']))
            op = owner._concept_delay_opening[:, :1, None, :]
            prev = torch.zeros(int(owner.nVectors), 1, 2, device=op.device, dtype=op.dtype)
            down = descend_orders(owner, op, charted=True, previous=prev)
        start = int(getattr(oz, 'full_start', 0))
        o0 = slice(start, start + int(oz.n_candidates))
        rel_err = float((down[o0] - op[o0]).norm() / op[o0].norm().clamp_min(1e-12))
        assert rel_err < 1e-4
    finally:
        model.End()


@pytest.mark.usefixtures('eager_reading')
def test_salience_above_ignores_single_width_percept_spans(tmp_path_factory):
    from Salience import descend_orders
    from test_word_store import _build

    model = _build(tmp_path_factory)
    try:
        owner = model._concept_owner()
        oz = owner.install_order_zero()
        store = owner._concept_allocator.layer(0)
        assert hasattr(store, 'field_pi') and oz.n_candidates > 0
        pf = NS(
            values=torch.zeros(1, 1, 1, 2),
            where=torch.zeros(1, 1, 1, dtype=torch.long),
            when=torch.zeros(1, 1, 1, dtype=torch.long),
        )
        owner._percept_field = pf
        op = torch.zeros(int(owner.nVectors), 1, 1, 2)
        op[int(getattr(oz, 'full_start', 0)), 0, 0, 0] = 0.5
        down = descend_orders(owner, op, charted=True, previous=op[:, :, 0])
        assert torch.isfinite(down).all()
        assert down.shape == op.shape
    finally:
        model.End()


@pytest.mark.usefixtures('reduced_evidence')
def test_salience_above_preserves_sub_eps_order_zero_values_and_gradients():
    """A symbol held at 1.5e-7 is above ``tiny`` (1e-8), so a concept that
    asks more of it moves the word by the ratio, which divides by the
    symbol's other factor. A symbol held under ``tiny`` has no ratio and the
    word takes the request itself. A floor of 1e-6 would clamp both and cut
    every gradient."""
    from Salience import descend_orders
    from symbol_fixtures import weigh
    from test_cs_sparse_weights import _cs, _mint_row

    owner = _cs(nS=16, order=3)
    store = owner._concept_allocator.layer(0)
    ids = [owner.new_concept() for _ in range(3)]
    word, peer, upper = (_mint_row(owner, order, cid) for order, cid in zip((0, 0, 1), ids))
    weight, factor = 0.7, 0.5
    weigh(owner, owner.add_concept_edge(upper, word), weight)
    store.symbol_table.admit(word, ids[1], 1.0)

    def read(amount, demand):
        concepts = torch.zeros(store.nOutput, 1, 1, 2)
        for row, value in ((word, amount), (peer, factor), (upper, demand)):
            concepts[row, 0, 0, 0] = value
        concepts.requires_grad_(True)
        down = descend_orders(owner, concepts, charted=True)[word, 0, 0, 0]
        down.backward()
        grad = concepts.grad[:, 0, 0, 0]
        assert torch.isfinite(down) and torch.isfinite(grad).all()
        return down.item(), grad[word].item(), grad[peer].item(), grad[upper].item()

    # Nothing asked: the word keeps its value and its own gradient.
    assert read(3e-7, 0.) == pytest.approx((3e-7, 1., 0., 0.), rel=1e-5)
    # The ratio: the word becomes demand / (weight * factor). That is the
    # whole inverse, so what the word was no longer enters it.
    demand = 3e-7
    value, _, to_factor, to_demand = read(3e-7, demand)
    assert value == pytest.approx(demand / (weight * factor), rel=1e-4)
    assert to_demand == pytest.approx(1 / (weight * factor), rel=1e-4)
    assert to_factor == pytest.approx(-demand / (weight * factor ** 2), rel=1e-4)
    # Held under ``tiny``: the request alone, with no other factor in it.
    value, _, to_factor, to_demand = read(1e-9, demand)
    assert value == pytest.approx(demand / weight, rel=1e-4)
    assert to_demand == pytest.approx(1 / weight, rel=1e-4) and to_factor == 0.


@pytest.mark.usefixtures('eager_reading')
@pytest.mark.parametrize('sigma_pi', (False, True), ids=('linear', 'sigma_pi'))
def test_motor_pressure_silenced_band_is_exact_zero_forward_with_recovery_gradient(tmp_path_factory, monkeypatch,
                                                                                   sigma_pi):
    from CognitiveState import CognitiveState
    from test_word_store import _build
    from util import TheXMLConfig

    get = TheXMLConfig.get
    monkeypatch.setattr(TheXMLConfig, 'get', lambda key, *args, **kwargs: (
        sigma_pi if key == 'architecture.sigmaPiPredictors' else get(key, *args, **kwargs)))
    model = _build(tmp_path_factory)
    try:
        owner = model._concept_owner()
        V = int(owner.nVectors)
        mnet = model.outputSpace.motor_network
        mnet.zero_grad()
        sym = torch.zeros(1, V, 2)
        sym[0, 0, 0] = 0.9
        prev = torch.zeros(1, V, 2)
        prev[0, 1, 0] = 0.9
        cog = CognitiveState.from_open(sym)._replace(previous=prev)
        encoded = model.shared_encoding(cog)
        assert mnet.use_sigma_pi == sigma_pi
        if mnet.use_sigma_pi:
            # The Sigma/Pi pressure head's own weights cannot be written by
            # hand: it is taught by gradient to silence this state.
            weights = list(mnet.pressure_sp.parameters())
            mnet.eval()
            teacher = torch.optim.Adam(weights, lr=.01)
            for _ in range(1000):
                teacher.zero_grad()
                _, _, taught = mnet(cog, encoded=encoded, return_pressure=True)
                if float(taught.detach().item()) == 0.0:
                    break
                taught.sum().backward()
                teacher.step()
            mnet.zero_grad()
        else:
            weights = [mnet.pressure]
            q, _ = mnet._query(encoded)
            with torch.no_grad():
                mnet.pressure.copy_(-0.05 * q.detach().sign().expand_as(mnet.pressure))

        def recovery():
            grads = [w.grad for w in weights if w.grad is not None]
            assert grads and all(torch.isfinite(g).all() for g in grads)
            assert max(float(g.abs().max()) for g in grads) > 0.0

        mnet.eval()
        _, _, pressure_eval = mnet(cog, encoded=encoded, return_pressure=True)
        assert float(pressure_eval.detach().item()) == 0.0
        pressure_eval.sum().backward()
        recovery()

        mnet.zero_grad()
        mnet.train()
        _, _, pressure_train = mnet(cog, encoded=encoded, return_pressure=True)
        assert float(pressure_train.detach().item()) == pytest.approx(1e-4)
        pressure_train.sum().backward()
        recovery()
    finally:
        model.End()


def test_silent_emission_loss_clears_pending_after_double_look_push_and_excludes_empty_push_from_explore():
    from SentenceAttends import Attends

    # Episode [look, look, enqueue, act]: round 3 has an empty buffer despite 2 looks before 1 enqueue,
    # and explore on a missed stroke must not reward empty-buffer enqueue (action 2).
    logits = torch.zeros(1, 4, 4, requires_grad=True)
    actions = torch.tensor([[0, 0, 2, 3]])
    columns = dict(
        logits=logits,
        action=actions,
        eligible=torch.ones_like(actions, dtype=torch.bool),
        failed=torch.zeros_like(actions, dtype=torch.bool),
    )
    model = NS(
        languageSpace=NS(TREE_OPERATORS=('act',), not_trying_cost=8.0),
        round_reverse_rules=False,
        _sentence_answer_questions=('a',),
        inputSpace=NS(data=NS(what=lambda q: NS(available=True, what=q))),
    )
    chooser = NS(fragment_kinds=(), _push_menu_column=torch.tensor([2]), _tree_menu_columns=torch.tensor([3]))
    path = NS(
        model=model,
        walk=NS(chooser=chooser),
        round_column=columns.get,
        decision_column=lambda key: torch.tensor([[False, False, True]]),
        _walk_state=NS(live=torch.ones(1, 1, dtype=torch.bool)),
        _motor_output=True,
        _painted=(),
        _round_count=4,
        present=torch.tensor([True]),
        _answer_charge=torch.tensor([8.0]),
    )
    Attends.silent_emission_loss(path).sum().backward()
    # On round 3 (~pending, explore=True): both done (col 1) and empty-buffer push (col 2)
    # are excluded from alternatives so only look (col 0) receives negative CE gradient.
    assert float(logits.grad[0, 3, 1]) > 0.0 and float(logits.grad[0, 3, 2]) > 0.0
    assert float(logits.grad[0, 3, 0]) < 0.0

    # When look is illegal (-inf) and push is not pending, alternatives is all-False on
    # a missed stroke; backward must remain completely finite (no 0 * exp(+1e30) = NaN).
    logits_empty = torch.tensor(
        [[[0.0, 0.0, 0.0, 0.0],
          [0.0, 0.0, 0.0, 0.0],
          [0.0, 0.0, 0.0, 0.0],
          [float('-inf'), 0.0, 0.0, 0.0]]],
        requires_grad=True,
    )
    columns['logits'] = logits_empty
    Attends.silent_emission_loss(path).sum().backward()
    assert torch.isfinite(logits_empty.grad).all()


@pytest.mark.usefixtures('eager_reading')
def test_begin_opened_matches_percept_union_opening_on_multiword_sentence(tmp_path_factory, monkeypatch):
    import SentenceAttends
    from Assessment import present_context
    from test_word_store import _build

    model = _build(tmp_path_factory)
    try:
        owner = model._concept_owner()
        oz = owner.install_order_zero()
        K = int(oz.nOutput)
        model.eval()
        with torch.no_grad():
            model.wholeSpace.atom_level[ord(' ')] = 8.0
            model.wholeSpace._predicate_masks()
        present_context(model, ('Aster',))

        captured = []
        orig_begin = SentenceAttends.Attends.begin

        def spy_begin(self, stack=None):
            res = orig_begin(self, stack)
            captured.append((
                self._look_inputs.state.opened[:, :K].detach().clone(),
                owner._concept_delay_opening[:K, :1].transpose(0, 1).clamp(0.0, 1.0).detach().clone(),
            ))
            return res

        monkeypatch.setattr(SentenceAttends.Attends, 'begin', spy_begin)
        with torch.no_grad():
            model.understand(model.inputSpace.prepInput(['What was there?']))
        assert len(captured) == 1
        opened_slice, union_opening = captured[0]
        torch.testing.assert_close(opened_slice, union_opening, rtol=0.0, atol=1e-6)
    finally:
        model.End()


@pytest.mark.usefixtures('eager_reading')
def test_activating_space_delimiter_retires_stale_multiword_ephemeral_runs(tmp_path_factory):
    from test_word_store import _build

    model = _build(tmp_path_factory)
    try:
        owner = model._concept_owner()
        oz = owner.install_order_zero()
        basic = owner.basic_percepts
        store = model.perceptualSpace.percept_store
        phrase = b'this Felix here'
        word = b'Aster'

        with torch.no_grad():
            model.wholeSpace.atom_level[ord(' ')] = -8.0
            model.wholeSpace._predicate_masks()
            model._lex_embed_stem(model.inputSpace.prepInput([phrase.decode()]))
            model._lex_embed_stem(model.inputSpace.prepInput([word.decode()]))
        model._flush_partspace_promotions()

        phrase_row = basic._ephemeral_runs.get(phrase)
        word_row = basic._ephemeral_runs.get(word)
        assert phrase_row is not None and word_row is not None
        store.form_hits[b'other phrase'] = 1

        cap = int(basic.capacity)
        width = int(oz.candidate_weight.shape[1])
        phrase_cols = [c for c in (phrase_row, cap + phrase_row) if 0 <= c < width]
        word_cols = [c for c in (word_row, cap + word_row) if 0 <= c < width]
        assert phrase_cols and word_cols
        cand_params = [p for p in (oz.candidate_weight, getattr(oz, 'candidate_against', None)) if p is not None]
        with torch.no_grad():
            for p in cand_params:
                for c in phrase_cols + word_cols:
                    p[:, c].fill_(0.25)
            model.wholeSpace.atom_level[ord(' ')] = 8.0
            model.wholeSpace._predicate_masks()

        retired = model.perceptualSpace.retire_delimiter_ephemerals(whole_space=model.wholeSpace)
        assert retired == 1
        assert phrase not in basic._ephemeral_runs
        assert phrase_row not in basic.runs
        assert b'other phrase' not in store.form_hits
        for p in cand_params:
            for c in phrase_cols:
                assert float(p[:, c].abs().max()) == 0.0
            for c in word_cols:
                assert float(p[:, c].min()) == pytest.approx(0.25)
        assert word in basic._ephemeral_runs
        assert basic.runs[word_row] == word

        # Recycling the retired ephemeral slot re-initializes it with |N(0, 1)| * scale energy.
        recycled_word = b'Beryl'
        with torch.no_grad():
            model._lex_embed_stem(model.inputSpace.prepInput([recycled_word.decode()]))
        model._flush_partspace_promotions()
        assert basic._ephemeral_runs.get(recycled_word) == phrase_row
        scale = oz._candidate_init_scale()
        K = int(oz.candidate_weight.shape[0])
        for c in phrase_cols:
            col = oz.candidate_weight[:, c]
            assert torch.isfinite(col).all() and (col >= 0).all()
            assert 0.0 < float(col.max()) <= 8.0 * scale
    finally:
        model.End()


def test_linear_cgls_solve_free_large_rhs_stays_finite():
    from SigmaPi4 import linear_cgls_solve_free

    W = (torch.randn(8, 12) * 0.5).requires_grad_(True)
    b = (torch.randn(2, 8) * 1e22).requires_grad_(True)
    x = linear_cgls_solve_free(W, b, steps=12, damping=1e-3)
    assert torch.isfinite(x).all()
    x.sum().backward()
    assert W.grad is not None and torch.isfinite(W.grad).all()
    assert b.grad is not None and torch.isfinite(b.grad).all()


def test_blind_act_with_zero_charge_earns_no_answer_return(monkeypatch):
    import Output
    from SentenceAttends import Attends
    from Understanding import MotorCortex

    actions = torch.tensor([[3, 1, 1], [0, 3, 1], [0, 2, 3]])
    columns = dict(action=actions, failed=torch.zeros_like(actions, dtype=torch.bool),
                   proposal=torch.ones_like(actions))
    data = NS(what=lambda q: NS(available=True, what=q))
    language = NS(not_trying_cost=8., TREE_OPERATORS=('act',))
    model = NS(languageSpace=language, inputSpace=NS(data=data),
               _sentence_answer_questions=('a', 'b', 'c'),
               _output_target_cost=lambda *_: torch.ones(3))
    chooser = NS(fragment_kinds=(), _push_menu_column=torch.tensor([2]), _tree_menu_columns=torch.tensor([3]))
    path = NS(model=model, walk=NS(chooser=chooser), round_column=columns.get,
              decision_column=lambda key: actions[:, :-1].eq(2),
              _walk_state=NS(live=torch.ones(3, 1, dtype=torch.bool)),
              _painted=(None, None, None, torch.ones(3)))
    field = MotorCortex(torch.tensor([0]), torch.ones(1, 3, 1, 2), torch.zeros(3, 1, 2),
                        torch.zeros(3, 1, 2), None, motor_activity=torch.ones(1, 3, 1))
    construction = Output.AnswerConstruction(actual=None, derivation=None, answer_field=field,
                                              byte_amounts=torch.zeros(3, 1, 256))
    monkeypatch.setattr(Output, 'single_output', lambda *_: construction)
    delta = Attends._answer_returns(path, construction, torch.zeros(3))
    torch.testing.assert_close(delta, torch.tensor([[0., 0., 0.], [-8., 0., 0.], [-8., -8., -8.]]))


def test_progress_scores_preserve_ordering_without_saturation_tie():
    from AttentionNetwork import AttentionNetwork

    pm = torch.zeros(3, 95)
    pm[0, 31] = 0.014
    pm[0, 40] = 0.011
    owner = NS(progress_menu=torch.nn.Parameter(pm))
    scores = torch.zeros(1, 95)
    out = AttentionNetwork.progress_scores(
        owner, scores, torch.tensor([True]), torch.tensor([False]), torch.tensor([False]))
    assert float(out[0, 31] - out[0, 40]) > 1.0
    out[0, 40].backward()
    assert owner.progress_menu.grad is not None
    assert float(owner.progress_menu.grad[0, 40]) > 1.0


def test_silent_emission_loss_explore_gradient_is_bounded_when_policy_is_confident():
    from SentenceAttends import Attends

    logits = torch.tensor(
        [[[0.0, -9.0, -12.0, -12.0],
          [-5.0, -9.0, 0.0, -12.0],
          [-5.0, -9.0, -12.0, 14.0],
          [-5.0, 10.0, -12.0, -12.0]]],
        requires_grad=True,
    )
    actions = torch.tensor([[0, 2, 3, 1]])
    columns = dict(
        logits=logits,
        action=actions,
        eligible=torch.ones_like(actions, dtype=torch.bool),
        failed=torch.zeros_like(actions, dtype=torch.bool),
    )
    model = NS(
        languageSpace=NS(TREE_OPERATORS=('act',), not_trying_cost=8.0),
        round_reverse_rules=False,
        _sentence_answer_questions=('a',),
        inputSpace=NS(data=NS(what=lambda q: NS(available=True, what=q))),
    )
    chooser = NS(fragment_kinds=(), _push_menu_column=torch.tensor([2]), _tree_menu_columns=torch.tensor([3]))
    path = NS(
        model=model,
        walk=NS(chooser=chooser),
        round_column=columns.get,
        decision_column=lambda key: actions[:, :-1].eq(2),
        _walk_state=NS(live=torch.ones(1, 1, dtype=torch.bool)),
        _motor_output=True,
        _painted=(),
        _round_count=4,
        present=torch.tensor([True]),
        _answer_charge=torch.tensor([128.0]),
    )
    loss = Attends.silent_emission_loss(path)
    assert loss.isfinite().all()
    assert float(loss.abs().max()) <= 1.0
    loss.sum().backward()
    assert 0.0 <= float(logits.grad[0, 2, 3]) < 1e-4
    assert -1e-4 < float(logits.grad[0, 2, 0]) <= 0.0





