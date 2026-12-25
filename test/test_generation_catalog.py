"""Declared output catalogues share numerical owners, never input choices."""
from types import SimpleNamespace

import pytest
import torch

from test_meronomy_ladder import _build_ladder_variant


def _model(tmp_path):
    return _build_ladder_variant(tmp_path, "generation_catalog", [])


def test_declared_generation_catalog_shares_one_optimizer_owner(tmp_path):
    from Language import TheGrammar

    model = _model(tmp_path)
    try:
        language = model.attention.control
        names = language._generate_binary_names + language._generate_unary_names
        assert set(names) == {rule.method_name for rule in TheGrammar.rules_downward}
        assert language._generate_choices > 0  # output owns its rows in either output mode
        shared = model.symbolSpace.subspace._resolve_rule_layer("CS", "change")
        assert language.resolve_generation_op("CS", "change") is shared
        assert shared in language._generate_binary_ops
        # The one trainer is the local session (4011121613): it holds every
        # parameter out of autograd and keeps no groups, so the shared
        # operator cannot have a second writer. Synthesis still enlists none
        # of its parameters as its own.
        from LocalLearning import LocalLearningSession
        opt = model.getOptimizer(lr=1e-3)
        assert isinstance(opt, LocalLearningSession) and opt.model is model
        assert not any(group["params"] for group in opt.param_groups)
        dedicated = {id(p) for p in model.synthesis_parameters()}
        parameters = list(shared.parameters())
        assert parameters
        for parameter in parameters:
            assert not parameter.requires_grad
            assert id(parameter) not in dedicated
        assert not any("generation_ops." in key for key in model.state_dict())
        with pytest.raises(KeyError, match="undeclared"):
            language.resolve_generation_op("CS", "not_a_declared_operator")
    finally:
        model.End()
        model.symbolSpace.soft_reset()


def test_shared_generation_weights_and_adam_survive_strict_reload(tmp_path):
    model = _model(tmp_path)
    fresh = None
    try:
        model._materialize_answer_path()
        shared = model.attention.control.resolve_generation_op("CS", "change")
        # The local session is the trainer (4011121613): it keeps no Adam
        # moments, and its saved state is its rate. One committed proposal
        # moves the shared weights, as an optimizer step did.
        opt = model.getOptimizer(lr=.001)
        model._optimizer = opt
        started = {name: p.detach().clone() for name, p in shared.named_parameters()}
        assert started
        opt.clear()
        for p in shared.parameters():
            opt.reconstruct(p, -(2 * p.detach() + .25))
        opt.commit()
        expected = {name: p.detach().clone() for name, p in shared.named_parameters()}
        assert any(not torch.equal(expected[name], value) for name, value in started.items())
        checkpoint = tmp_path / "shared_catalog.ckpt"
        model.save_weights(str(checkpoint))
        fresh = _model(tmp_path)
        assert fresh.load_weights(str(checkpoint), strict=True, require_match=True)
        restored = fresh.attention.control.resolve_generation_op("CS", "change")
        assert restored is fresh.symbolSpace.subspace._resolve_rule_layer("CS", "change")
        restored_opt = fresh.getOptimizer(lr=.002)
        assert restored_opt.state_dict() == opt.state_dict() == dict(local_learning=1, lr=.001)
        for name, parameter in restored.named_parameters():
            assert not parameter.requires_grad
            torch.testing.assert_close(parameter, expected[name], rtol=0, atol=0)
        restored_opt.clear()
        for p in restored.parameters():
            restored_opt.reconstruct(p, -2 * p.detach() - 1.)
        restored_opt.commit()
        assert any(not torch.equal(p, expected[name]) for name, p in restored.named_parameters())
        # The catalogue adds no numerical checkpoint keys. A missing host
        # parameter is still a strict error, never filled from a second copy.
        saved = torch.load(checkpoint, weights_only=False)
        parameter = next(restored.parameters())
        name = next(name for name, p in fresh.named_parameters() if p is parameter)
        del saved["state_dict"][name]
        torch.save(saved, checkpoint)
        assert fresh.load_weights(str(checkpoint), strict=True, require_match=True) is False
    finally:
        for instance in (model, fresh):
            if instance is not None:
                instance.End()
                instance.symbolSpace.soft_reset()


def test_alias_catalog_reordering_preserves_shared_identity_and_separate_policy(monkeypatch):
    import Language
    import util

    source = torch.nn.Linear(4, 4)
    coordinator = SimpleNamespace(
        languageLayer=SimpleNamespace(operation_layer=SimpleNamespace(ops=(), unary_ops=())), muxedSize=4, _grammar_is_default_only=False,
        _host_layer_registry={("CS", "sum"): source},
        _resolve_rule_layer=lambda role, name: source)
    grammar = SimpleNamespace(rules_upward=[], rule_table=[], rules_downward=[],
                              compose_operators=(), generate_operators=())
    monkeypatch.setattr(Language, "TheGrammar", grammar)
    monkeypatch.setattr(util.TheXMLConfig, "training", lambda name, default=None: False)

    def catalog(roles):
        grammar.rules_downward = [Language.Grammar.RuleDef(
            space_role=role, arity=2, method_name="sum", lhs="X,Y", rhs_symbols=('Z',),
            canonical="X,Y = sum.reverse(Z)", width_min=None, width_max=None)
            for role in roles]
        result = Language.OperatorControl(SimpleNamespace(subspace=coordinator))
        assert result.resolve_generation_op("CS", "sum") is source
        assert result.resolve_generation_op("SS", "sum") is source
        # The walk's choices are rows of the operation layer's one chooser;
        # the language space holds no parameter of its own. Two rules and stop.
        assert result._generate_choices == 3 and list(result.parameters()) == []
        assert list(result.decomposition_chooser.parameters()) == []
        assert {name for name in result.state_dict() if not name.startswith('_generate_')} == {
            'parts_of_speech._extra_state', 'rule_available', 'tree_available', '_extra_state'}
        return result

    first = catalog(("CS", "SS"))
    second = catalog(("SS", "CS"))
    assert first._generate_binary_ops == second._generate_binary_ops == (source, source)
    grammar.rules_downward.clear()
    assert first.resolve_generation_op("CS", "sum") is source


def test_default_catalog_does_not_borrow_a_natural_fold_from_another_space(monkeypatch):
    import Language
    import util

    shared = torch.nn.Linear(4, 4)
    rules = [Language.Grammar.RuleDef(space_role="SS", arity=1, method_name="sigma", lhs=role, rhs_symbols=(role,),
                             canonical=f"{role} -> sigma.reverse({role})",
                             width_min=None, width_max=None) for role in ("P", "S")]
    grammar = SimpleNamespace(rules_upward=[], rules_downward=rules,
                              rules=rules, rule_table=[], compose_operators=(), generate_operators=())
    coordinator = SimpleNamespace(
        languageLayer=SimpleNamespace(operation_layer=SimpleNamespace(ops=(), unary_ops=())), muxedSize=4, _grammar_is_default_only=True,
        _host_layer_registry={("SS", "sigma"): shared},
        _default_generate_rules=lambda: {"subsymbolic": [[0]], "SS": [[1]]},
        _resolve_rule_layer=lambda role, name: shared)
    monkeypatch.setattr(Language, "TheGrammar", grammar)
    monkeypatch.setattr(util.TheXMLConfig, "training", lambda name, default=None: False)
    language = Language.OperatorControl(SimpleNamespace(subspace=coordinator))
    assert language._generate_unary_rule_ids.tolist() == [1]
    assert language._generate_unary_ops == (shared,)
    assert language.resolve_generation_op("SS", "sigma") is shared
    with pytest.raises(KeyError, match="undeclared"):
        language.resolve_generation_op("subsymbolic", "sigma")


def test_output_dispatch_scope_uses_declared_shared_inverse_and_resets_on_error(tmp_path, monkeypatch):
    from Language import TheGrammar
    from test_subspace_what_stm_contract import (
        _make_minimal_signal_router, _make_stack_subspace_with_where)

    model = _model(tmp_path)
    try:
        language = model.attention.control
        source = model.symbolSpace.subspace._resolve_rule_layer("CS", "change")
        monkeypatch.setattr(source, "reverse", lambda parent, **kwargs: (parent + .1, parent - .1))
        router = _make_minimal_signal_router(D=8)
        rule = next(i for i, r in enumerate(TheGrammar.rules_upward) if r.method_name == "change")
        syntactic = SimpleNamespace(space_role="CS", _word_space=model.symbolSpace.subspace,
                                    _by_name={"change": source})
        calls = []
        resolve = language.resolve_generation_op

        def record(role, name):
            calls.append((role, name))
            return resolve(role, name)

        monkeypatch.setattr(language, "resolve_generation_op", record)

        def read():
            sub = _make_stack_subspace_with_where(B=1, K=4, D=8, W=2)
            router.shift(sub, torch.zeros(1, 8), where_id=TheGrammar.where_id_for_rule(rule))
            router.unreduce(sub, syntactic, grammar=TheGrammar)
            return sub.materialize(mode="what")[0, 0]

        expected = read()
        assert not calls
        with pytest.raises(RuntimeError, match="probe output failure"):
            with language.generation_scope():
                torch.testing.assert_close(read(), expected)
                assert calls == [("CS", "change")]
                with language.generation_scope():
                    assert language._generation_active
                assert language._generation_active
                raise RuntimeError("probe output failure")
        calls.clear()
        torch.testing.assert_close(read(), expected)
        assert not calls
        # Removing a declaration must fail in output; a compose registration
        # cannot silently provide an undeclared generation alternative.
        monkeypatch.delitem(language._generation_resolved, ("CS", "change"))
        with language.generation_scope(), pytest.raises(KeyError, match="undeclared"):
            read()
    finally:
        model.End()
        model.symbolSpace.soft_reset()


@pytest.mark.parametrize("stop_walk", [False, True])
def test_normal_supervised_output_respects_gradient_contract(tmp_path, monkeypatch, stop_walk, eager_reading):
    """A real runBatch/Adam step, with no forced generate actions or answer seeds."""
    import json
    import util
    from What import What
    from test_output_path_supervised import _native_answer_model

    monkeypatch.setattr(util, "TheCompileBackend", "none")
    model = _native_answer_model(tmp_path, stop_walk)
    optimizer = model.getOptimizer(lr=.001)
    recorded, observed = {}, {}
    record, backward = model.record_loss, model._backward_training_loss
    sentence_sources = []
    path_cost = model._sentence_path_cost

    def capture_sentence_source(path, *args):
        sentence_sources.append(path[0][0])
        return path_cost(path, *args)

    monkeypatch.setattr(model, '_sentence_path_cost', capture_sentence_source)

    def record_loss(name, value, **kwargs):
        recorded[name] = value
        return record(name, value, **kwargs)

    def check_gradients(total, amp_scaler=None, **kwargs):
        sentence = getattr(model, '_sentence_backward', False)
        if sentence:
            assert 'output' not in recorded
            reader = model._single_sentence_objectives
            if not reader:
                return backward(total, amp_scaler, **kwargs)
            loss = reader['output']
        else:
            loss = recorded['output']
        construction = model._last_answer_construction
        assert loss.requires_grad and float(loss.detach()) > 0
        assert all(not field.end_state.requires_grad
                   for field in construction.derivation.sentence_states if field is not None)
        # The committed field is detached at its closing. Keep the actual
        # pre-commit tensors to check that answer loss cannot revisit them.
        sources = [value for value in sentence_sources if value.requires_grad]
        assert sources, "the sentence trials must carry live compose conclusions"
        groups = {str(i): tuple(op.parameters()) for i, op in
                  enumerate(model.attention.control._tree_layer(2).ops)}
        named = [(name, p) for name, params in groups.items() for p in params]
        conditioner = model.question_conditioners[str(model.conceptualSpace.stm.concept_dim)].weight
        gradients = torch.autograd.grad(loss, [conditioner] + sources + [p for _, p in named],
                                        retain_graph=True, allow_unused=True)
        assert gradients[0] is not None and bool(gradients[0].any())
        assert all(g is None or not bool(g.any()) for g in gradients[1:1 + len(sources)])
        reached = [(name, p, float(g.detach().norm())) for (name, p), g in
                   zip(named, gradients[1 + len(sources):]) if g is not None and bool(g.any())]
        # An unselected walk may stop or use parameter-free operators. Record
        # absent shared credit as absent. The fixed-action mechanism case in
        # test_prepared_answer_boundary requires nonzero shared-inverse credit;
        # this ordinary run must not select a seed just to visit that branch.
        assert all(g is None or bool(torch.isfinite(g).all()) for g in gradients)
        observed["reached"] = [(name, p, p.detach().clone(), norm) for name, p, norm in reached]
        observed["conditioner"] = (conditioner, conditioner.detach().clone())
        observed["loss"] = float(loss.detach())
        return backward(total, amp_scaler, **kwargs)

    monkeypatch.setattr(model, "record_loss", record_loss)
    monkeypatch.setattr(model, "_backward_training_loss", check_gradients)
    try:
        batch = (model.inputSpace.prepInput(["1 plus 2", "3 plus 4"]), torch.zeros(2, 1, 1))
        model.runBatch(train=True, batchSize=2, split="train", optimizer=optimizer,
                       batch_override=batch, questions=(What.supervised(0), What.supervised(1)))
        owned = [id(p) for group in optimizer.param_groups for p in group["params"]]
        assert model._sentence_reader_updates == 1
        conditioner, before = observed["conditioner"]
        assert not torch.equal(conditioner, before) and optimizer.state.get(conditioner)
        assert all(owned.count(id(p)) == 1 for _, p, _, _ in observed["reached"])
        print("generation-gradient-evidence " + json.dumps({
            "stop_walk": stop_walk, "initialization": "ambient RNG", "output_loss": observed["loss"],
            "reached_shared_groups": sorted({name for name, _, _, _ in observed["reached"]}),
            "conclusion_gradient": 0}))
    finally:
        model.End()
        model.symbolSpace.soft_reset()
        torch._dynamo.reset()
