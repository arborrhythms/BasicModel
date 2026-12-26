"""Tests for direct-to-LTM remember(), its conceptual-field reconstruction loss and legality,
and unified CognitiveState reserved-tail perception."""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("BASICMODEL_DEVICE", "cpu")

import pytest
import torch

_ROOT = Path(__file__).resolve().parent.parent
_BIN = _ROOT / "bin"
if str(_BIN) not in sys.path:
    sys.path.insert(0, str(_BIN))

from CognitiveState import CognitiveState  # noqa: E402
from Language import OperatorControl  # noqa: E402
from Memory import STMChunks  # noqa: E402
from ValueOps import cover_loss, remember_clause  # noqa: E402
from reading_fixtures import push_action, pushing, use_eager_reading  # noqa: E402
from test_compiled_word_chunk import _tiny_canonical_model  # noqa: E402


def _small_model(
    tmp_path,
    monkeypatch,
    *,
    batch_size=1,
    rules_available="look done enqueue remember",
    architecture_overrides=None,
):
    tmp_path.mkdir(parents=True, exist_ok=True)
    use_eager_reading(monkeypatch)
    model = _tiny_canonical_model(
        tmp_path,
        monkeypatch,
        batch_size=batch_size,
        concept_rows=64,
        dimension=16,
        ltm_capacity=64,
        language_overrides={"rulesAvailable": rules_available},
        architecture_overrides=architecture_overrides,
    )
    # These rows are read with no answer supplied.
    model.inputSpace.data.has_supervised_outputs = False
    return model


def test_remember_clause_joins_gated_rows_and_charges_field_reconstruction_loss():
    B, V, D = 2, 12, 8
    decoder = torch.randn(V, D)
    idea = torch.randn(B, D, requires_grad=True)
    field = torch.rand(B, V, 2)
    gate = torch.tensor([True, False])
    zero = torch.zeros(B, V, 2)

    res = remember_clause(zero, idea, field, symbol_decoder=decoder, gate=gate)
    assert res["cover"].shape == (B, V, 2) and res["loss"].shape == (B,)
    assert float(res["cover"][0].detach().abs().sum()) > 0.0 and float(res["cover"][1].detach().abs().sum()) == 0.0
    # The ungated row is charged for a field nothing covers.
    torch.testing.assert_close(res["loss"][1], cover_loss(zero, field)[1])
    res["loss"].sum().backward()
    assert idea.grad is not None and float(idea.grad[0].abs().sum()) > 0.0
    assert float(idea.grad[1].abs().sum()) == 0.0


def test_remember_writes_directly_to_ltm_with_recon_loss(tmp_path, monkeypatch):
    from SentenceAttends import Attends
    from taught_cut import install as install_cut, taught_cut
    from test_item17_places import nominate
    from test_item18_expect import read

    model = install_cut(
        _small_model(
            tmp_path,
            monkeypatch,
            rules_available="look done enqueue remember dequeue",
            architecture_overrides={
                "stmSentenceReset": True,
            },
        ),
        taught_cut(),
    )
    try:
        nominate(model, ("alpha", "beta", "gamma"))
        chooser = model._stm_reducer()
        choose_look = chooser.choose_look
        names = OperatorControl.TREE_OPERATORS
        remember_idx = names.index("remember")

        # A root is remembered once as it stands: the first leaves before
        # the second arrives and is remembered in its turn.
        plan = ["enqueue", "remember", "dequeue", "enqueue"]
        open_after = []
        taken = []
        depths_after_remember = []
        observed_records = []
        attends_calls = 0
        choose_round = Attends._choose_round
        orig_attends_run = Attends.run

        def scripted_choice(key, can_look, **options):
            push = pushing(chooser, options, can_look)
            push_col = int(push_action(chooser, options))
            step = plan[len(taken)] if len(taken) < len(plan) else None
            if "remember" in taken:
                open_after.append(bool(options["tree_open"][0, remember_idx]))
            if step == "enqueue" and bool(push.any()):
                taken.append(step)
                action = can_look.long().new_full(can_look.shape, push_col)
            elif step in ("remember", "dequeue"):
                if step == "remember":
                    assert bool(options["tree_open"][0, remember_idx]), "remember must be legal on a new root"
                taken.append(step)
                action = can_look.long().new_full(can_look.shape, push_col + 1 + names.index(step))
            elif bool(can_look.any()):
                action = torch.zeros_like(can_look, dtype=torch.long)
            else:
                action = torch.ones_like(can_look, dtype=torch.long)
            options["replay_action"] = action
            return choose_look(key, can_look, **options)

        def inspect_round(self, state, rounds, inputs, held_stack, slots, grammar, buffer,
                          pool_carry=None, rem_carry=None, cur_live=None, **options):
            if rem_carry is not None:
                from SentenceAttends import REM_VALID
                count, nodes, valid = rem_carry[0], rem_carry[1], rem_carry[REM_VALID]
                assert valid.shape[1] == 1          # one sentence is remembered in a row
                assert nodes.shape[:3] == (1, valid.shape[1], held_stack[STMChunks.ROWS].shape[1])
                observed_records.append((
                    int(count[0].item()),
                    int(held_stack[STMChunks.DEPTH][0].item()),
                    tuple(bool(x) for x in valid[0].tolist()),
                    held_stack[STMChunks.BUFFER][0, int(STMChunks.root(held_stack)[0])].clone(),
                ))
                if int(count[0].item()) > len(depths_after_remember):
                    depths_after_remember.append(int(held_stack[STMChunks.DEPTH][0].item()))
            return choose_round(
                self, state, rounds, inputs, held_stack, slots, grammar, buffer,
                pool_carry=pool_carry, rem_carry=rem_carry, cur_live=cur_live, **options,
            )

        def spy_run(self, *args, **kwargs):
            nonlocal attends_calls
            attends_calls += 1
            return orig_attends_run(self, *args, **kwargs)

        monkeypatch.setattr(chooser, "choose_look", scripted_choice)
        monkeypatch.setattr(Attends, "_choose_round", inspect_round)
        monkeypatch.setattr(Attends, "run", spy_run)

        read(model, "alpha beta gamma", training=True)

        assert attends_calls == 1
        assert taken == plan
        # remember leaves STM as it was: the root it recorded still stands.
        # One sentence is remembered in a row: after it remember is closed,
        # on the new root as on the old.
        assert open_after and not any(open_after)
        assert depths_after_remember == [1]
        assert all(s == 1 and slots[:1] == (True,) for s, _, slots, _ in observed_records if s)
        assert any(s == 1 for s, _, slots, _ in observed_records)

        from test_item11_state_and_wff import _what
        ltm = model.ltm
        # The sentence's root is written as its own head: no row holds it.
        vec = ltm._fit(next(root for s, _, _, root in observed_records if s == 1))
        rows = [row for row in range(len(ltm))
                if torch.allclose(_what(ltm, ltm.slots[row]), _what(ltm, vec), atol=1e-4)
                and not list(ltm.parts.wholes(ltm.occurrence_reference(row)))]
        assert rows
        assert not hasattr(model.ltm, "_state_codes")
        assert not hasattr(model._concept_owner().mtm, "retrieved")
        assert not hasattr(model._concept_owner().mtm, "_retrieved_meta")
        assert not hasattr(model._concept_owner().mtm, "remembered_buffer")
        assert not hasattr(model._concept_owner().mtm, "objects")
        assert getattr(model, "_pending_direct_remembers", None) is None
    finally:
        model.End()


def test_remember_legality_needs_a_root_not_remembered_as_it_stands(tmp_path, monkeypatch):
    from taught_cut import install as install_cut, taught_cut
    from test_item17_places import nominate
    from test_item18_expect import read

    model = install_cut(
        _small_model(
            tmp_path,
            monkeypatch,
            rules_available="look done enqueue remember",
            architecture_overrides={"stmSentenceReset": True},
        ),
        taught_cut(),
    )
    try:
        nominate(model, ("alpha", "beta", "gamma"))
        chooser = model._stm_reducer()
        choose_look = chooser.choose_look
        remember_idx = OperatorControl.TREE_OPERATORS.index("remember")
        rootless_illegal = 0
        remembered_illegal = 0
        remembers = 0
        rooted = False

        def check_legality(key, can_look, **options):
            nonlocal rootless_illegal, remembered_illegal, remembers, rooted
            legal = bool(options["tree_open"][0, remember_idx])
            push = pushing(chooser, options, can_look)
            push_col = int(push_action(chooser, options))
            # remember is legal exactly when STM holds a root it has not
            # recorded: never before a push, and never again on the root that
            # stands, which no later push replaces.
            assert legal == (rooted and remembers == 0)
            if not rooted:
                rootless_illegal += 1
            elif not legal:
                remembered_illegal += 1
            if legal:
                remembers += 1
                action = can_look.long().new_full(can_look.shape, push_col + 1 + remember_idx)
            elif bool(push.any()):
                rooted = True
                action = can_look.long().new_full(can_look.shape, push_col)
            elif bool(can_look.any()):
                action = torch.zeros_like(can_look, dtype=torch.long)
            else:
                action = torch.ones_like(can_look, dtype=torch.long)
            options["replay_action"] = action
            return choose_look(key, can_look, **options)

        monkeypatch.setattr(chooser, "choose_look", check_legality)
        with torch.no_grad():
            read(model, "alpha beta gamma")

        assert remembers == 1
        assert rootless_illegal >= 1 and remembered_illegal >= 2
    finally:
        model.End()


@pytest.mark.parametrize("sigma_pi", [True], ids=["sigma_pi"])
def test_attention_network_reads_reserved_tail_uniformly_and_owns_params_cleanly(tmp_path, monkeypatch, sigma_pi):
    """Attention's first layer reads the reserved bind tail
    (``encoded.tail``) and its weights have one writer, the model's local
    session, which moves them by the chooser's proposals alone. The model's attention network is the Sigma/Pi cost critic
    whatever ``architecture.sigmaPiPredictors`` says (d557574741), so the
    tail is one slice of the live Sigma/Pi downward input; the linear
    ``tail_proj`` reader is no longer built for a model."""
    from LocalLearning import LocalLearningSession
    model = _small_model(
        tmp_path,
        monkeypatch,
        rules_available="look done enqueue remember",
        architecture_overrides={"sigmaPiPredictors": sigma_pi},
    )
    try:
        att_net = model.attention.network
        assert att_net.use_sigma_pi and att_net.sigma_pi_critic
        assert not hasattr(att_net, "tail_proj")
        # One writer: the local session (4011121613). No optimizer group and
        # no factor frame of the session's holds the reader's weights, and
        # they are out of autograd; the critic's correction to the control
        # field is taught through ``Downward.teach``, as Q proposals.
        session = model.getOptimizer()
        assert isinstance(session, LocalLearningSession)
        groups = {name: {id(p) for p in group}
                  for name, group in model.objective_parameter_groups(session).items()}
        assert not hasattr(att_net, 'encoder')
        reader = att_net.downward
        reader_ids = {id(p) for p in reader.parameters()}
        assert reader_ids
        assert not any(p.requires_grad for p in reader.parameters())
        assert not reader_ids & set().union(*groups.values())
        assert not reader_ids & {id(p) for p in session.predictors}
        source = torch.rand(2, reader.stages[0].pi.inputs) * 2 - 1
        width = reader.stages[0].sigma.rf_indices.shape[0]
        lift = reader.prepare(torch.eye(width))
        wanted = torch.full((2, width), .5)
        session.clear()
        held = {name: p.detach().clone() for name, p in model.named_parameters()}
        from SigmaPi4 import smooth_lanes
        response = reader(smooth_lanes(source))
        reader.teach(source, wanted, wanted @ lift.T, session.q)
        taught = {id(p): set(changes) for p, changes in session.changes.items()}
        assert taught and set(taught) <= reader_ids
        assert all(writers == {'Q'} for writers in taught.values())
        # Nothing moves until the session publishes, and then the reader alone.
        assert all(torch.equal(p, held[name]) for name, p in model.named_parameters())
        session.commit()
        moved = {id(p) for name, p in model.named_parameters() if not torch.equal(p, held[name])}
        assert moved and moved <= reader_ids
        assert float(((reader(smooth_lanes(source)) - response) * wanted).sum()) > 0

        V = int(model._concept_owner().nVectors)
        D = int(model.conceptualSpace.concept_dim)
        cog_base = CognitiveState.from_open(torch.zeros((1, V, 2)))
        cog_a = CognitiveState.from_open(torch.zeros((1, V, 2)), bind_slots=4)
        cog_a = cog_a.write_bind_seats(torch.ones((1, 4, 2)))
        cog_b = cog_a.write_bind_seats(torch.tensor([[[1.0, 0.0], [0.0, 1.0], [0.0, 0.0], [0.0, 0.0]]]))
        stm = STMChunks.empty(1, model.conceptualSpace.stm.capacity, D, percepts=2)


        def read(cognitive):
            # The Summit's input: the committed field, then the encoding's tail.
            return att_net.cortex(*cognitive.conceptual_fields(), att_net.encoding(cognitive, stm))
        h_base = read(cog_base)
        h_a = read(cog_a)
        h_b = read(cog_b)
        assert not torch.allclose(h_a, h_base)
        assert not torch.allclose(h_a, h_b)
    finally:
        model.End()


def test_remember_and_tail_fullgraph_compile():
    device = torch.device("mps" if os.environ.get("BASICMODEL_DEVICE", "cpu") == "mps" and torch.backends.mps.is_available() else "cpu")
    B, V, D = 2, 16, 8
    decoder = torch.randn(V, D, device=device)

    def fn(cover, idea, field, dec, gate, stm):
        res = remember_clause(cover, idea, field, symbol_decoder=dec, gate=gate)
        can = STMChunks.closed(stm) & ~STMChunks.remembered(stm)
        marked = STMChunks.mark_remembered(stm, gate & can)
        clause = STMChunks.clause(marked)
        return res["loss"], res["cover"], res["residual"], can, STMChunks.remembered(marked), clause["nodes"]

    idea = torch.ones((B, D), device=device)
    field = torch.rand((B, V, 2), device=device)
    cover = torch.zeros((B, V, 2), device=device)
    gate = torch.tensor([True, False], device=device)
    stm, _ = STMChunks.deposit(STMChunks.empty(B, 4, D, device=device), idea, torch.ones(B, dtype=torch.bool, device=device))
    eager = fn(cover, idea, field, decoder, gate, stm)
    assert eager[3].tolist() == [True, True] and eager[4].tolist() == [True, False]
    backend = "inductor" if device.type == "mps" else "eager"
    compiled = torch.compile(fn, backend=backend, fullgraph=True)
    for got, want in zip(compiled(cover, idea, field, decoder, gate, stm), eager):
        if want.dtype == torch.bool:
            assert torch.equal(got, want)
        else:
            torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-4)


def test_ltm_compaction_and_long_run_scratch_cleanup(tmp_path, monkeypatch):
    model = _small_model(tmp_path, monkeypatch)
    try:
        ltm = model.ltm
        r0 = ltm.append_idea(torch.ones(ltm.nDim), trust=0.8, source_event_id=("s", 0))
        r1 = ltm.append_idea(-torch.ones(ltm.nDim), trust=0.6, source_event_id=("s", 1))
        assert r0 == 0 and r1 == 1
        ltm.compact_rows([r1])
        assert len(ltm) == 1
        # The row that was kept moved to the first seat with its trust.
        assert float(ltm.trust[0]) == pytest.approx(0.6)
        assert ltm.rows_for_source_event(("s", 0)) == ()
        assert ltm.rows_for_source_event(("s", 1)) == (0,)

        model.inputSpace.look_network.clear_caches()
        assert model.shared_encoding._field_cache == {}
        assert model.shared_encoding._inv_norm_cache is None
        assert model.inputSpace.look_network._inv_norm_cache is None
    finally:
        model.End()
