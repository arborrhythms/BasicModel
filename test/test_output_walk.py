"""Compiled reverse-loops plan, slice 3: the answer-side generate walk as
the second compiled loop (doc/plans/2026-09-12-compiled-reverse-loops.md)."""
import sys
from pathlib import Path

import torch
import ThoughtStream
import pytest

_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_ROOT / "bin"), str(_ROOT / "test")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from test_meronomy_ladder import _build_ladder  # noqa: E402


def _model():
    import tempfile
    from pathlib import Path as _P
    from test_meronomy_ladder import _build_ladder_variant
    m = _build_ladder_variant(_P(tempfile.mkdtemp()), "walk", [])
    return m


def _stamped_event(m, rule_name, N=4):
    """A ``[1, N, D]`` event whose top live slot is stamped with the
    global rule id of ``rule_name``; slots below it are terminals."""
    import Language
    language = m.languageSpace
    names = list(language._generate_binary_names)
    idx = names.index(rule_name)
    global_id = int(language._generate_binary_rule_ids[idx])
    gl = language._generate_binary_ops[idx]
    cw = int(m.symbolSpace.subspace.nWhat)                 # the stamp channel
    D = int(m.conceptualSpace.stm.concept_dim)
    torch.manual_seed(0)
    event = torch.zeros(1, N, D)
    live = 2
    event[0, :live, :cw] = (1 + torch.tanh(torch.randn(live, cw) * 0.5)) / 2
    event[0, 0, cw] = 0.0                                                   # a plain concept slot
    event[0, 1, cw] = 0.0  # location metadata is not an identity coordinate  # the rule on top
    return event, gl, cw, live


def _prefer(m, choice):
    """Score the generate walk's choices to prefer one (a rule index or stop)."""
    from generation_fixtures import prefer
    prefer(m.languageSpace, choice)


def _stop(m):
    _prefer(m, int(m.languageSpace._generate_choices) - 1)


def _walk_control_oracle(monkeypatch):
    """Isolate chooser credit/trace plumbing from §11's semantic eligibility.

    The historical STOP/undo assertions are retained against declared legal
    transitions. Production support eligibility has separate real-op probes.
    """
    from Language import LanguageSpace
    from generation_fixtures import all_available
    monkeypatch.setattr(LanguageSpace,'decoder_eligibility',staticmethod(all_available))


def _independent_split(m, rule, event):
    """An explicit two-child bank and a tensor policy; no compose journal."""
    language=m.languageSpace
    index=list(language._generate_binary_names).index(rule)
    op=language._generate_binary_ops[index]
    left,right=event[:,0].clone(),event[:,1].clone()
    cw=m._stamp_channel(event.shape[-1])
    left[:,cw:]=0;right[:,cw:]=0
    parent=op.compose(left,right)
    event=event.clone()
    event[:,0]=left*.17
    event[:,1]=parent
    bank=torch.stack((left,right),1)
    def policy(top,features=None):
        match=(top-parent).abs().amax(-1)<1e-6
        scores=top.new_full((top.shape[0],language._generate_choices),-1000.)
        scores[:,-1]=0.
        scores[:,index]=torch.where(match,1.,-1.)
        return scores
    language.generate_policy_logits=policy
    return event,bank


def test_walk_unreduces_an_independently_selected_parent_and_emits_its_constituents():
    m = _model()
    for rule in ('change',):
        event,gl,cw,live=_stamped_event(m,rule)
        event,bank=_independent_split(m,rule,event)
        out,n_emitted,truncated,_cost=m._output_generate_walk(event,8,basis=bank, basis_valid=torch.ones(bank.shape[:2],dtype=torch.bool))
        assert n_emitted.tolist()==[live+1]
        assert not bool(truncated.any())
        below,left,right=out[0,0],out[0,1],out[0,2]
        torch.testing.assert_close(below,event[0,0],rtol=0,atol=0)
        assert float(left[cw])==0. and float(right[cw])==0.
        recomposed=gl.compose(left[None],right[None])[0]
        assert torch.allclose(recomposed[:cw],event[0,1,:cw],atol=1e-3),rule
        assert float(out[0,3:].abs().sum())==0.


def test_walk_emits_terminals_in_order_and_reports_no_truncation():
    m = _model()
    _stop(m)
    event, gl, cw, live = _stamped_event(m, "change")
    event[0, 1, cw] = 0.0                                   # no rule stamp on top
    out, n_emitted, truncated, _cost = m._output_generate_walk(event, budget=8,
        basis=event[:, :live], basis_valid=torch.ones(1, live, dtype=torch.bool))
    assert n_emitted.tolist() == [live] and not bool(truncated.any())
    assert torch.equal(out[0, :live], event[0, :live])       # left to right


def test_walk_reports_truncation_when_work_is_pending():
    """An unresolved top stays pending without an implicit terminal emit."""
    m = _model()
    event,gl,cw,live=_stamped_event(m,'change',N=2)
    language=m.languageSpace
    _prefer(m,len(language._generate_binary_ops)+list(language._generate_unary_names).index('null'))
    # No lexical terminal is available. Approximate native emission now
    # permits a poor but admitted terminal; this case tests an unavailable one.
    event[0, 1].zero_()
    event[0, 1, :2] = .8
    bank = torch.zeros_like(event[:, :2])
    bank[0, 0, :2] = bank.new_tensor([.1, .2])
    bank[0, 1, :2] = bank.new_tensor([.2, .1])
    out,n_emitted,truncated,_cost=m._output_generate_walk(event,budget=3,
        basis=bank, basis_valid=torch.ones(1, 2, dtype=torch.bool),
        terminal_valid=torch.zeros(1, 2, dtype=torch.bool))
    assert bool(truncated.all()) and n_emitted.tolist()==[0]


def test_walk_compiles_fullgraph_and_matches_eager():
    m = _model()
    _stop(m)
    event, gl, cw, live = _stamped_event(m, "change")
    basis = dict(basis=event[:, :live], basis_valid=torch.ones(1, live, dtype=torch.bool))
    eager = m._output_generate_walk(event, budget=8, **basis)
    torch.testing.assert_close(eager[0][:, :live], event[:, :live])
    torch._dynamo.reset()
    torch._dynamo.utils.counters.clear()
    compiled = torch.compile(m._output_generate_walk, backend="eager", fullgraph=True)
    try:
        out, n_emitted, truncated, cost = compiled(event, 8, **basis)
        assert int(torch._dynamo.utils.counters["stats"]["unique_graphs"]) == 1
        assert torch.allclose(out, eager[0], atol=1e-6)
        assert torch.equal(n_emitted, eager[1]) and torch.equal(truncated, eager[2])
        assert torch.allclose(cost, eager[3], atol=1e-6)
    finally:
        torch._dynamo.reset()


def test_walk_handles_mixed_output_lengths_per_row(eager_reading):
    m=_model()
    e0,gl,cw,live=_stamped_event(m,'change')
    e0,bank=_independent_split(m,'change',e0)
    e1=e0.clone();e1[:,1]=bank[:,0]
    event=torch.cat((e0,e1),0)
    out,n_emitted,truncated,_cost=m._output_generate_walk(event,8,basis=bank.expand(2,-1,-1),basis_valid=torch.ones(2,2,dtype=torch.bool))
    assert n_emitted.tolist()==[live+1,live]
    assert not bool(truncated.any())
    assert torch.equal(out[1,:live],event[1,:live])
    assert float(out[0,2].abs().sum())>0.


def test_walk_is_invariant_to_reconstruction_only_state():
    """Output gate: the walk reads nothing of the input reconstruction
    (contract 5): changing the reconstruction results leaves it unchanged."""
    m = _model()
    _stop(m)
    event, gl, cw, live = _stamped_event(m, "change")
    basis = dict(basis=event[:, :live], basis_valid=torch.ones(1, live, dtype=torch.bool))
    base = m._output_generate_walk(event, budget=8, **basis)
    torch.testing.assert_close(base[0][:, :live], event[:, :live])
    D = int(m.conceptualSpace.stm.concept_dim)
    object.__setattr__(m, "_recon_ideas", torch.randn(1, 4, D))
    object.__setattr__(m, "_recon_cost", torch.tensor([7.0]))
    object.__setattr__(m, "_recon_truncated", torch.tensor([True]))
    again = m._output_generate_walk(event, budget=8, **basis)
    assert torch.equal(again[0], base[0])
    assert torch.equal(again[1], base[1]) and torch.equal(again[2], base[2])


def test_free_generate_policy_has_no_numerical_credit(monkeypatch, eager_reading):
    """Free inference has no policy gradient; the compose teacher owns CE."""
    _walk_control_oracle(monkeypatch)
    m=_model()
    try:
        language=m.languageSpace
        event,gl,cw,live=_stamped_event(m,'change')
        _stop(m)
        m.zero_grad(set_to_none=True)
        deterministic=m._output_generate_walk(event,8,basis_valid=torch.ones(event.shape[0],live,dtype=torch.bool),basis=event[:,:live])
        assert not bool(deterministic[3].any())
        # Stop is the sampled choice whatever the draw (and on any device's
        # stream): every other choice has probability exactly zero.
        from generation_fixtures import prefer
        prefer(language, int(language._generate_choices) - 1, strength=1e4)
        out,n_emitted,truncated,cost=m._output_generate_walk(event,8,basis_valid=torch.ones(event.shape[0],live,dtype=torch.bool),basis=event[:,:live],sample_actions=True)
        assert cost.shape == (1, 3) and not cost.detach().any()
        assert torch.isfinite(cost).all()
        out.square().sum().backward()
        assert all(p.grad is None or not p.grad.any() for p in language.generate_parameters())
    finally:
        m.End();m.symbolSpace.soft_reset()


def test_generate_policy_decides_an_unstamped_top(monkeypatch):
    """Contract 5: without a rule stamp the policy decides; preferring a
    binary rule un-reduces (work pending after one trip), preferring stop
    emits the live slots as they are."""
    _walk_control_oracle(monkeypatch)
    m = _model()
    language = m.languageSpace
    names = list(language._generate_binary_names)
    event, gl, cw, live = _stamped_event(m, "change")
    event[0, 1, cw] = 0.0                                   # unstamped top
    _prefer(m, names.index("change"))
    out, n_emitted, truncated, cost = m._output_generate_walk(event, budget=1, basis=event[:, :live],basis_valid=torch.ones(event.shape[0],live,dtype=torch.bool))
    assert n_emitted.tolist() == [0] and bool(truncated.all())
    assert cost.shape == (1, 3) and (cost > 0).any()  # The pending frontier has residual, not imitation loss.
    _stop(m)
    out2, n_emitted2, truncated2, _c = m._output_generate_walk(event, budget=8)
    assert n_emitted2.tolist() == [live] and not bool(truncated2.any())
    assert torch.equal(out2[0, :live], event[0, :live])


def test_answer_materialises_as_its_own_conceptual_idea_and_realises_through_the_walk(eager_reading, monkeypatch):
    """The answer-materialisation boundary (spec sections 1-2): after
    resolution the answer is its own conceptual idea, [B, 3, D] at the
    concept width (the three LTM slots), the operand of the output loop;
    for the present relation it is the understanding's own end state with
    the question conditioning the root slot (zero at initialisation);
    reverseOutput un-folds it and realises the words through the reverse
    chain, reporting the idea's sources."""
    import tempfile
    from pathlib import Path as _P
    from test_meronomy_ladder import _build_ladder_variant
    from test_compiled_word_chunk import _stage_fullgraph_tensor_peer
    from What import What
    m = _build_ladder_variant(_P(tempfile.mkdtemp()), "walk_e2e", [])
    m._tensor_peer_while_eager = True
    m._chart_compose_per_word = lambda: None
    m.reconstruct_in_loop = False
    m.loss.reconstruction_scale = 0.
    # This boundary contract is for an absolute idea. A fresh grammar can
    # select a three-role relation, whose semantic and STM slot orders differ.
    from reading_fixtures import force_absolute_reading
    from nomination_fixtures import nominated_forms
    nominated_forms(m, ["one plus two", "three plus four"])
    _stage_fullgraph_tensor_peer(m, ["one plus two", "three plus four"])
    from reading_fixtures import supply_object
    for word in sorted(m._concept_owner().interpret.objectless()):
        supply_object(m._concept_owner(), word)
    m._staged_in_sub = None  # Subsequent raw forwards own fresh lexical staging.
    force_absolute_reading(m)
    from reading_fixtures import read_in_source_order, take_binary_rules
    read_in_source_order(m, monkeypatch)
    take_binary_rules(m, monkeypatch, operation='conjunction')
    from meaning_fixtures import replay_thought_plan
    replay_thought_plan(m, monkeypatch, lambda root, active, actions, **kw: None)
    with torch.no_grad():
        u = _capture_program_probe(m, ["one plus two", "three plus four"])
        derivation = m.resolveAnswer(u, What.supervised(0))
        idea, resolved, sources, references = m._materialize_answer_idea(u, derivation, What.supervised(0))
    D = int(m.conceptualSpace.stm.concept_dim)
    assert tuple(idea.shape) == (2, 3, D) and bool(resolved.all())
    assert all(src.startswith("idea:") for src in sources)
    end = torch.stack([field.end_state for field in u.sentence_states])
    assert torch.allclose(idea, end)                        # zero-initialised conditioning
    T = m._walk_budget()
    assert references == tuple(tuple(ref for meaning in row for ref in meaning.role_refs)
                               for row in derivation.answer_meanings)
    # Pin lexical realization with an explicitly representable resolved
    # answer. The fresh compound above tests materialization, not learned
    # compound recovery; truncation cannot satisfy this realization check.
    from dataclasses import replace
    from Meaning import ConceptualMeaning
    from Understanding import SentenceEndState
    with torch.no_grad():
        bank = u.sentence_records[-1].primed
        chosen = bank.terminal_valid.long().argmax(-1)
        native = torch.zeros_like(idea)
        native[:, 0] = bank.codes[torch.arange(2), chosen]
        held = replace(derivation, conceptual_answer=native,
            sentence_states=tuple(SentenceEndState(ConceptualMeaning.from_description(row))
                                  for row in native[:, 0]), answer_meanings=((), ()))
        idea, resolved, _, _ = m._materialize_answer_idea(u, held, What.supervised(0))
        torch.testing.assert_close(idea, native)
        _stop(m)
        words, n_emitted, truncated, cost = m._output_generate_walk(
            m._walk_operand(idea), T, False, None,
            basis=bank.codes, basis_valid=bank.valid, terminal_valid=bank.terminal_valid,
            constituents=u.sentence_records[-1].constituents,
            constituent_valid=u.sentence_records[-1].constituent_valid,
            constituent_families=u.sentence_records[-1].constituent_families)
        text = m._generated_word_text(words, n_emitted, bank=bank)
    assert tuple(words.shape) == (2, T, D)
    assert n_emitted.tolist() == [1, 1] and not truncated.any()
    torch.testing.assert_close(words[:, 0], native[:, 0])
    expected = tuple(bytes(bank.bytes[b, j][bank.byte_valid[b, j]].tolist()).decode('utf8')
                     for b, j in enumerate(chosen.tolist()))
    assert text == expected and all(text)
    m.End(); m.symbolSpace.soft_reset()



def test_output_ignores_input_derivation_on_conceptual_slots(monkeypatch):
    """The input compose trace belongs to reconstruction, even when passed
    to the output walk's compatibility argument in training or evaluation."""
    from test_compiled_word_chunk import _stage_fullgraph_tensor_peer
    _walk_control_oracle(monkeypatch)
    m = _model()
    m._tensor_peer_while_eager = True
    m._chart_compose_per_word = lambda: None
    try:
        _stage_fullgraph_tensor_peer(m, ["12 plus 1", "3 plus 4"])
        with torch.no_grad():
            out = m._forward_with_compiled_sentence_state(None)
            m._publish_compiled_sentence_state(out)
        T = m._walk_budget()
        targets = m._parse_program(None)[2][:, :T]
        assert bool((targets >= 0).any())
        idea = m._walk_operand(m._sentence_end_state(None))
        _stop(m)
        for sample in (False, True):
            torch.manual_seed(13)
            with_targets = m._output_generate_walk(idea, T, False, targets, sample)
            torch.manual_seed(13)
            without = m._output_generate_walk(idea, T, False, None, sample)
            for a, b in zip(with_targets, without):
                torch.testing.assert_close(a, b, rtol=0, atol=0)
            if not sample:
                assert not bool(with_targets[2].any())
                assert not bool(with_targets[3].any())
    finally:
        m.End()
        m.symbolSpace.soft_reset()


def _local_generate_stages(m, generate):
    """The Sigma/Pi stages that hold the generate parameters no optimizer
    owns (``training.inverseSigmaPi``), each with its inverse receipt."""
    from SigmaPi4 import SigmaPi4Layer
    local = {id(p) for p in generate if not p.requires_grad}
    chooser = m.languageSpace.language_layer.operation_layer.chooser
    stages = [stage for stage in chooser.modules() if isinstance(stage, SigmaPi4Layer)
              and any(id(p) in local for p in stage.parameters())]
    assert all(hasattr(stage, '_inverse_receipt') for stage in stages)
    assert {id(p) for stage in stages for p in stage.parameters()} >= local
    return stages


def _receipt_errors(grads, params, stages):
    """The parameters' gradients, then the output error on each stage's
    receipt (which holds the input, the output error and a count)."""
    return (*grads[:len(params)], *(None if g is None else g[2 * stage.pi.nInput:-1]
                                    for g, stage in zip(grads[len(params):], stages)))


def _policy_training_probe(m, opt, questions):
    """Inspect the shared projection and the unchanged walk-credit owners."""
    # Supply the absolute reading this ownership fixture needs. Derived PS
    # codes may make the untrained relative grammar choose an already-flat
    # readback, which says nothing about which objective owns the decoder.
    from reading_fixtures import force_absolute_reading
    if not getattr(m, '_ownership_reading_forced', False):
        force_absolute_reading(m)
        m._ownership_reading_forced = True
    generate=list(m.languageSpace.generate_parameters())
    # An optimizer's generate parameters take the gradient. Under
    # ``training.inverseSigmaPi`` a Sigma/Pi projection's are no optimizer's:
    # its stages learn locally from the output error their receipts take.
    params=[p for p in generate if p.requires_grad]
    stages=_local_generate_stages(m, generate)
    leaves=(*params, *(stage._inverse_receipt for stage in stages))
    def credit(value):
        grads=torch.autograd.grad(value.sum(), leaves, allow_unused=True, retain_graph=True)
        return _receipt_errors(grads, params, stages)
    backward=m._backward_training_loss
    observed={'reconstruction':[], 'output':[], 'walk_routes':[], 'late_reconstruction':[]}
    before=[p.detach().clone() for p in generate]
    path_cost = m._sentence_path_cost
    def reconstruction_probe(*args, **kwargs):
        value = path_cost(*args, **kwargs)
        # The reconstruction teaches the policy only by its charge of the
        # undone steps (sixteenth pass, item 4); nothing else in it does.
        from Layers import Error
        registry = m._sentence_cost_registry
        rest = Error(row_mask=registry.row_mask)
        rest._terms = {name: term for name, term in registry._terms.items()
                       if name != 'reconstruction.walk_policy'}
        rest._disabled = set(registry._disabled)
        loss = rest.total(objective='reconstruction')
        observed['reconstruction'].append(credit(loss) if loss is not None and loss.requires_grad
            else (None,) * len(leaves))
        return value
    m._sentence_path_cost = reconstruction_probe
    def probe(*args,**kwargs):
        costs = m._single_sentence_objectives
        if costs is not None:
            # Restored walk credit is booked after the path-cost probe.
            value = costs.get('reconstruction')
            observed['late_reconstruction'].append(credit(value)
                if value is not None and value.requires_grad else (None,) * len(leaves))
        result=backward(*args,**kwargs)
        owner='output'  # the common sentence step contains both projection sides
        observed[owner].append(_receipt_errors(
            tuple(None if leaf.grad is None else leaf.grad.detach().clone() for leaf in leaves), params, stages))
        return result
    m._backward_training_loss=probe
    try:
        # Words exercise the serial decoder. Numeric percepts are a separate
        # field under the fixed letters-only word extent (6.8 §3a).
        batch=(m.inputSpace.prepInput(['one plus two','three plus four']),torch.empty(2,0))
        # Isolate ownership from whether this fresh grammar happens to offer
        # two supported actions. The support masks have their own real-op
        # contracts in test_review11_contracts.
        with pytest.MonkeyPatch.context() as patch:
            _walk_control_oracle(patch)
            from Layers import Error
            add = Error.add
            def record_credit(registry, name, value, **kwargs):
                if name.endswith('.walk_credit'):
                    observed['walk_routes'].append((name, kwargs['objective'], kwargs['side']))
                return add(registry, name, value, **kwargs)
            patch.setattr(Error, 'add', record_credit)
            patch.setattr(m.inputSpace.data, 'text_answers', {'train': ['one', 'three']})
            m.runBatch(train=True,batchSize=2,split='train',optimizer=opt,batch_override=batch,questions=questions)
    finally:
        m._backward_training_loss=backward
        m._sentence_path_cost=path_cost
    observed['changed']=[not torch.equal(p,old) for p,old in zip(generate,before)]
    observed['mask']=m._last_answer_mask.tolist()
    assert not hasattr(m,'_output_policy_cost')
    assert all(g is None or not bool(g.abs().any()) for row in observed['reconstruction'] for g in row)
    return observed


@pytest.mark.parametrize('supplied',[True,False])
def test_runbatch_trains_generate_policy_from_output(supplied,eager_reading):
    from What import What
    m=_model();m._tensor_peer_while_eager=True;m._chart_compose_per_word=lambda:None
    m.inputSpace.data.has_supervised_outputs=supplied
    opt=m.getOptimizer(lr=1e-3)
    try:
        got=_policy_training_probe(m,opt,(What.supervised(0),What.supervised(1)))
        owned=[id(p) for group in opt.param_groups for p in group['params']]
        generate=m.languageSpace.generate_parameters()
        # A Sigma/Pi projection learns locally: no optimizer owns it.
        trained=[p for p in generate if p.requires_grad]
        assert trained and all(owned.count(id(p))==1 for p in trained)
        assert not any(id(p) in owned for p in generate if not p.requires_grad)
        groups=m.objective_parameter_groups(opt)
        assert all(any(p is candidate for candidate in groups['output']) for p in trained)
    finally:
        m.End();m.symbolSpace.soft_reset()


def test_runbatch_answer_availability_never_reassigns_the_decoder(eager_reading):
    from What import What
    m=_model();m._tensor_peer_while_eager=True;m._chart_compose_per_word=lambda:None
    opt=m.getOptimizer(lr=1e-3)
    try:
        for supplied in (True,False):
            m.inputSpace.data.has_supervised_outputs=supplied
            got=_policy_training_probe(m,opt,(What.supervised(0),What.supervised(1)))
            groups=m.objective_parameter_groups(opt)
            assert not any(any(p is q for q in groups['reconstruction']) for p in m.languageSpace.generate_parameters())
        m.answer_synthesis=False
        m.inputSpace.data.has_supervised_outputs=False
        got=_policy_training_probe(m,opt,(What.inference(0, split='train'),What.inference(1, split='train')))
        assert got['mask'] == [False, False]
        assert got['walk_routes'] == []
        groups = m.objective_parameter_groups(opt)
        assert not any(any(p is q for q in groups['reconstruction'])
                       for p in m.languageSpace.generate_parameters())
        if any(g is not None and bool(g.abs().any()) for row in got['output'] for g in row):
            assert any(g is not None and bool(g.abs().any())
                       for row in got['late_reconstruction'] for g in row)
    finally:
        m.End();m.symbolSpace.soft_reset()


def test_runbatch_output_masks_rows_without_reassigning_decoder_credit(eager_reading):
    from What import What
    m=_model();m._tensor_peer_while_eager=True;m._chart_compose_per_word=lambda:None
    opt=m.getOptimizer(lr=1e-3)
    try:
        got=_policy_training_probe(m,opt,(What.supervised(0),What.inference(1,split='train')))
        assert got['mask']==[True,False]
    finally:
        m.End();m.symbolSpace.soft_reset()


def test_question_conditioners_persist_per_answer_width():
    """Historical widths remain loadable and retain their weights; each
    answer actively uses its conceptual width once."""
    m = _model()
    dev, dt = torch.device("cpu"), torch.float32
    narrow = m._question_conditioner(104, device=dev, dtype=dt)
    with torch.no_grad():
        narrow.weight.fill_(0.5)
    wide = m._question_conditioner(1000, device=dev, dtype=dt)
    assert wide is not narrow and wide.out_features == 1000
    again = m._question_conditioner(104, device=dev, dtype=dt)
    assert again is narrow and float(again.weight.abs().sum()) > 0
    assert set(m.question_conditioners.keys()) == {"104", "1000"}
    keys = [k for k in m.state_dict() if k.startswith("question_conditioners.")]
    assert any(k.startswith("question_conditioners.104.") for k in keys)
    assert any(k.startswith("question_conditioners.1000.") for k in keys)
    m.End(); m.symbolSpace.soft_reset()


def _conditioner_pair(m):
    modules = [m._question_conditioner(width, device=torch.get_default_device(),
                                       dtype=torch.float32)
               for width in (m._generate_walk_width(), 1000)]
    with torch.no_grad():
        for i, module in enumerate(modules):
            module.weight.fill_(0.125 * (i + 1))
    return modules


def test_question_conditioner_checkpoint_reloads_both_widths_strictly(tmp_path):
    """Codex item 5: reload both saved widths, including a checkpoint whose
    singular compatibility alias points to the last-created, wider module."""
    m = _model()
    modules = _conditioner_pair(m)
    m._materialize_answer_path()
    assert m.question_conditioner is modules[1]
    checkpoint = tmp_path / "conditioners.ckpt"
    m.save_weights(str(checkpoint))
    fresh = _model()
    try:
        assert fresh.load_weights(str(checkpoint), strict=True, require_match=True)
        native_width = str(m._generate_walk_width())
        assert set(fresh.question_conditioners) == {native_width, "1000"}
        for module in modules:
            restored = fresh.question_conditioners[str(module.out_features)]
            torch.testing.assert_close(restored.weight, module.weight, rtol=0, atol=0)
        assert fresh.question_conditioner is fresh.question_conditioners[native_width]
        assert set(fresh.state_dict()) == set(m.state_dict())
    finally:
        for model in (m, fresh):
            model.End()
            model.symbolSpace.soft_reset()


def test_question_conditioner_optimizer_steps_both_widths(eager_reading):
    """Both widths join the real runBatch optimizer once and can be stepped,
    even when only one width is used by that batch's answer path."""
    from What import What
    m = _model()
    m._tensor_peer_while_eager = True
    m._chart_compose_per_word = lambda: None
    modules = _conditioner_pair(m)
    opt = m.getOptimizer(lr=1e-3)
    try:
        batch = (m.inputSpace.prepInput(["12 plus 1", "3 plus 4"]),
                 torch.zeros(2, 1, 1))
        m.runBatch(train=True, batchSize=2, split="train", optimizer=opt,
                   batch_override=batch,
                   questions=(What.supervised(0), What.supervised(1)))
        owned = [id(p) for group in opt.param_groups for p in group["params"]]
        answer_only = [id(p) for p in m.synthesis_parameters()]
        for module in modules:
            assert owned.count(id(module.weight)) == 1
            assert answer_only.count(id(module.weight)) == 1
        before = [module.weight.detach().clone() for module in modules]
        opt.zero_grad()
        probe = sum(module(torch.ones(2, module.in_features)).square().mean()
                    for module in modules)
        probe.backward()
        opt.step()
        for module, previous in zip(modules, before):
            assert not torch.equal(module.weight, previous)
        m._collect_fresh_synthesis_modules()
        assert not m._fresh_synthesis_params
    finally:
        m.End()
        m.symbolSpace.soft_reset()


def test_question_conditioner_legacy_singular_checkpoint_reloads_strictly(tmp_path):
    m = _model()
    m._materialize_answer_path()
    with torch.no_grad():
        m.question_conditioner.weight.fill_(0.25)
    checkpoint = tmp_path / "legacy-conditioner.ckpt"
    m.save_weights(str(checkpoint))
    saved = torch.load(checkpoint, weights_only=False)
    state = saved["state_dict"]
    for key in list(state):
        if key.startswith("question_conditioners."):
            del state[key]
    torch.save(saved, checkpoint)
    fresh = _model()
    try:
        assert fresh.load_weights(str(checkpoint), strict=True, require_match=True)
        torch.testing.assert_close(fresh.question_conditioner.weight,
                                   m.question_conditioner.weight, rtol=0, atol=0)
        assert fresh.question_conditioner is fresh.question_conditioners[str(m._generate_walk_width())]
    finally:
        for model in (m, fresh):
            model.End()
            model.symbolSpace.soft_reset()


@pytest.mark.usefixtures('taught_models')
def test_materialised_idea_follows_the_symbol_rows(eager_reading, monkeypatch):
    """A completed answer owns its field; a new reading uses its own words.

    Exchanging the later input's row staging cannot alter the held answer.
    Reading those exchanged words produces a distinct field through the same
    sentence driver. Generation has no reading actions to replay.
    """
    from test_compiled_word_chunk import _stage_fullgraph_tensor_peer
    from What import What
    m = _model()
    from nomination_fixtures import nominated_forms
    nominated_forms(m, ["one plus two", "three plus four"])
    _stage_fullgraph_tensor_peer(m, ["one plus two", "three plus four"])
    from reading_fixtures import supply_object, force_absolute_reading
    for word in sorted(m._concept_owner().interpret.objectless()):
        supply_object(m._concept_owner(), word)
    m._staged_in_sub = None  # Subsequent raw forwards own fresh lexical staging.
    force_absolute_reading(m)
    from reading_fixtures import read_in_source_order, take_binary_rules
    read_in_source_order(m, monkeypatch)
    take_binary_rules(m, monkeypatch, operation='conjunction')
    from meaning_fixtures import replay_thought_plan
    replay_thought_plan(m, monkeypatch, lambda root, active, actions, **kw: None)
    m._tensor_peer_while_eager = True
    m._chart_compose_per_word = lambda: None
    m.reconstruct_in_loop = False
    m.loss.reconstruction_scale = 0.
    with torch.no_grad():
        u = _capture_program_probe(m, ["one plus two", "three plus four"])
        derivation = m.resolveAnswer(u, (What.supervised(0), What.supervised(1)))
        idea0, resolved, sources, targets = m._materialize_answer_idea(u, derivation, (What.supervised(0), What.supervised(1)))
        end = torch.stack([field.end_state for field in u.sentence_states])
        assert torch.allclose(idea0, end, atol=1e-4), float((idea0 - end).abs().max())
        rows = m._word_symbol_rows()
        assert bool((rows[:, (0, 2)] >= 0).all()) and bool((rows[:, 0] != rows[:, 2]).all())
        isp = m.inputSpace
        from PrependedSymbols import word_view
        for name in ("object_rows", "concept_rows"):
            table = word_view(isp, name)
            table[:, (0, 2)] = table[:, (0, 2)].flip(1)
        assert torch.equal(m._word_symbol_rows()[:, (0, 2)], rows[:, (0, 2)].flip(1))
        held, _r, _s, _t = m._materialize_answer_idea(u, derivation, (What.supervised(0), What.supervised(1)))
        torch.testing.assert_close(held, idea0, rtol=0, atol=0)
        exchanged = _capture_program_probe(m, ["plus one three", "plus two four"])
        new_derivation = m.resolveAnswer(exchanged, (What.supervised(0), What.supervised(1)))
        idea1, _r, _s, targets1 = m._materialize_answer_idea(
            exchanged, new_derivation, (What.supervised(0), What.supervised(1)))
    assert not torch.allclose(idea1, idea0, atol=1e-4)
    assert targets == tuple(tuple(ref for meaning in row for ref in meaning.role_refs)
                            for row in derivation.answer_meanings)
    assert targets1 == tuple(tuple(ref for meaning in row for ref in meaning.role_refs)
                             for row in new_derivation.answer_meanings)
    m.End(); m.symbolSpace.soft_reset()



@pytest.mark.usefixtures('eager_reading')
def test_reverseoutput_evaluation_uses_its_policy_with_input_trace_present(monkeypatch, tmp_path):
    from dataclasses import replace
    from Meaning import ConceptualMeaning
    from Understanding import SentenceEndState
    from test_compiled_word_chunk import _stage_fullgraph_tensor_peer
    from What import What
    _walk_control_oracle(monkeypatch)
    # Give the policy exactly the two transitions under test.
    m = _generate_variant(tmp_path, ('sum',))
    m.eval()
    m._tensor_peer_while_eager = True
    m._chart_compose_per_word = lambda: None
    m.reconstruct_in_loop = False
    m.loss.reconstruction_scale = 0.
    try:
        from reading_fixtures import supply_object, force_absolute_reading
        # MTM nominates a form on recurrence (sigma-pi §21, rule 20).
        from nomination_fixtures import nominated_sentences; nominated_sentences(m, ["12 plus 1", "3 plus 4"])
        _stage_fullgraph_tensor_peer(m, ["12 plus 1", "3 plus 4"])
        for word in sorted(m._concept_owner().interpret.objectless()):
            supply_object(m._concept_owner(), word)
        m._staged_in_sub = None
        force_absolute_reading(m)
        with torch.no_grad():
            u = _capture_program_probe(m, ["12 plus 1", "3 plus 4"])
            derivation = m.resolveAnswer(u, What.supervised(0))
            bank = u.sentence_records[-1].primed
            assert bank.terminal_valid.any(-1).all()
            chosen = bank.terminal_valid.long().argmax(-1)
            native = bank.codes[torch.arange(2), chosen]
            meanings = tuple(ConceptualMeaning.from_description(value) for value in native)
            derivation = replace(derivation, conceptual_answer=torch.stack([value.roles for value in meanings]),
                sentence_states=tuple(SentenceEndState(value) for value in meanings),
                answer_meanings=tuple((value,) for value in meanings))
        # The standalone kernel leaves an unrelated open reading record. It
        # reads with no sentence, so it admits no word and says nothing: no
        # idea, no action in its record (1.8 §68.89). Output must ignore the
        # record and continue from the held completed field.
        _stage_fullgraph_tensor_peer(m, ["12 plus 1", "3 plus 4"])
        with torch.no_grad():
            out = m._forward_with_compiled_sentence_state(None)
            m._publish_compiled_sentence_state(out)
            assert not bool(m._attention_words.accepted.any())
            assert not bool(m._stm_single_S.any())
            targets = m._parse_program(None)[2][:, :m._walk_budget()]
            assert not bool((targets >= 0).any())
            choices = [t.clone() for t in m._reconstruction_stack().choices()]
            from generation_fixtures import prefer
            language = m.languageSpace
            prefer(language, language._generate_choices - 1, strength=1e4)
            motor = m.reverseOutput(u, derivation)
            assert motor.trace[-1]['operation'] == 'output:single'
            # A completed sentence realizes its motor canvas. The independent
            # generator takes a prepared answer without a sentence canvas.
            prepared = replace(u, sentence_records=(), motor_cortex=None)
            stopped = m.reverseOutput(prepared, derivation)
            words = stopped.concepts.clone()
            stop_truncated = m._output_truncated.clone()
            prefer(language, list(language._generate_binary_names).index("sum"), strength=1e4)
            expanded = m.reverseOutput(prepared, derivation)
            expanded_truncated = m._output_truncated.clone()
            replay = m.reverseOutput(u, derivation)
            torch.testing.assert_close(motor.surface, replay.surface, rtol=0, atol=0)
        assert not torch.equal(words, expanded.concepts)
        assert not bool(stop_truncated.any())
        assert bool(expanded_truncated.all())
        for before, after in zip(choices, m._reconstruction_stack().choices()):
            assert torch.equal(before, after)
    finally:
        m.End()
        m.symbolSpace.soft_reset()



def _generate_variant(tmp_path, names, remove_compose=(), sigma_pi=None):
    import xml.etree.ElementTree as ET
    from test_meronomy_ladder import _build_ladder_variant
    grammar = ET.parse(_ROOT / "data" / "ladder.grammar")
    generate = grammar.find(".//Symbolic/generate")
    compose = grammar.find(".//Symbolic/compose")
    assert generate is not None and compose is not None
    for rule in list(generate):
        if not any(f"= {name}(" in (rule.text or "") for name in names):
            generate.remove(rule)
    for rule in list(compose):
        if any(f"= {name}(" in (rule.text or "") for name in remove_compose):
            compose.remove(rule)
    path = tmp_path / "independent.grammar"
    grammar.write(path, encoding="unicode")
    replacements = [("<grammar>ladder.grammar</grammar>", f"<grammar>{path}</grammar>")]
    if sigma_pi is not None:
        replacements.append(("<architecture>", "<architecture>\n    <sigmaPiPredictors>"
                             f"{str(bool(sigma_pi)).lower()}</sigmaPiPredictors>"))
    return _build_ladder_variant(tmp_path, "independent_generate", replacements)


def test_output_rule_inventory_comes_from_generate_even_without_compose_rule(tmp_path):
    m=_generate_variant(tmp_path,('sum',),remove_compose=('sum',))
    try:
        language=m.languageSpace
        assert 'sum' not in language._tree_layer(2).op_names
        assert language._generate_choices==2
        event,_,cw,live=_stamped_event(m,'sum')
        event,bank=_independent_split(m,'sum',event)
        out,count,truncated,cost=m._output_generate_walk(event,8,basis=bank, basis_valid=torch.ones(bank.shape[:2],dtype=torch.bool))
        assert count.tolist()==[live+1]
        assert not bool(truncated.any()) and not bool(cost.any())
        torch.testing.assert_close((out[:,1]+out[:,2])/2,event[:,1])
        compiled=torch.compile(m._output_generate_walk,backend='eager',fullgraph=True)
        result=compiled(event,8,basis=bank, basis_valid=torch.ones(bank.shape[:2],dtype=torch.bool))
        for actual,expected in zip(result,(out,count,truncated,cost)):
            torch.testing.assert_close(actual,expected)
    finally:
        m.End();m.symbolSpace.soft_reset()


@pytest.mark.parametrize("sigma_pi", [False, True], ids=['linear', 'sigma_pi'])
@pytest.mark.parametrize("new_action", [False, True])
def test_generate_checkpoint_keeps_the_walks_rows_and_their_moments(tmp_path, new_action, sigma_pi):
    """The walk's choices are rows of the one chooser: a checkpoint keeps
    them and their Adam moments; one saved with the walk's own linear layer
    (``generate_policy``) loads without it, the rows keeping their values."""
    removed = ("sum",) if new_action else ()
    m = _generate_variant(tmp_path, ("sum",), remove_compose=removed, sigma_pi=sigma_pi)
    language = m.languageSpace
    assert language.language_layer.operation_layer.chooser.use_sigma_pi is sigma_pi
    rows = language.generate_parameters()
    assert rows and not hasattr(language, 'generate_policy')
    m._materialize_answer_path()
    opt = m.getOptimizer(lr=1e-3)
    m._optimizer = opt
    choices = language._generate_choices
    language.generate_policy_logits(torch.ones(1, language._generate_policy_width),
                                    torch.ones(1, choices, 8)).square().mean().backward()
    opt.step()
    # A Sigma/Pi projection is no optimizer's (``training.inverseSigmaPi``):
    # its stages take the same backward's error and step locally, and it
    # has no moments.
    session = getattr(m, '_inverse_session', None)
    if session is not None:
        session.commit()
    expected = [p.detach().clone() for p in rows]
    # Every row an optimizer owns took this cost and so has its moments.
    assert all(p in opt.state for p in rows if p.requires_grad), \
        [tuple(p.shape) for p in rows if p.requires_grad and p not in opt.state]
    moments = [{key: value.detach().clone() for key, value in opt.state[p].items()}
               if p.requires_grad else None for p in rows]
    path = tmp_path / "generate.ckpt"
    m.save_weights(str(path))
    fresh = _generate_variant(tmp_path, ("sum",), remove_compose=removed, sigma_pi=sigma_pi)
    try:
        assert fresh.load_weights(str(path), strict=True, require_match=True)
        restored_opt = fresh.getOptimizer(lr=1e-3)
        owned = [id(q) for group in restored_opt.param_groups for q in group['params']]
        for p, value, moment in zip(fresh.languageSpace.generate_parameters(), expected, moments, strict=True):
            torch.testing.assert_close(p, value, rtol=0, atol=0)
            if moment is None:
                assert id(p) not in owned
                continue
            for key, saved in moment.items():
                torch.testing.assert_close(restored_opt.state[p][key], saved, rtol=0, atol=0)
        # A checkpoint of the walk's own layer: its keys are dropped.
        state = {'generate_policy.weight': torch.zeros(2, 4), 'generate_policy.bias': torch.zeros(2)}
        assert fresh.languageSpace.migrate_generate_checkpoint(state, '') == {}
        assert not any(key.startswith('generate_policy.') for key in state)
    finally:
        for model in (m, fresh):
            model.End()
            model.symbolSpace.soft_reset()


def test_generate_walk_with_no_declared_rules_only_emits(tmp_path):
    # The private loop is compiled directly here rather than through
    # ``reverseOutput`` / ``_compiled_output_walk``.  Prepare its eager
    # carry anchors just as those production entries do before capture.
    from Models import _ensure_grad_anchors

    m = _generate_variant(tmp_path, ())
    try:
        language = m.languageSpace
        assert language._generate_choices == 1
        assert not language._generate_binary_ops and not language._generate_unary_ops
        D = int(m.conceptualSpace.stm.concept_dim)
        idea = torch.zeros(1, 4, D)
        idea[:, :2] = 0.5
        _ensure_grad_anchors(idea.device, (idea.dtype,))
        compiled = torch.compile(m._output_generate_walk, backend="eager", fullgraph=True)
        out, count, truncated, cost = compiled(idea, 4, False,
            basis=idea[:, :1], basis_valid=torch.ones(1, 1, dtype=torch.bool))
        assert count.tolist() == [2] and not bool(truncated.any())
        torch.testing.assert_close(out[:, :2], idea[:, :2])
        assert not bool(cost.any())
    finally:
        m.End()
        m.symbolSpace.soft_reset()


def _capture_program_probe(m, texts):
    m._install_unit_span_fn()
    out = m(m.inputSpace.prepInput(texts))
    u = m._capture_understanding(out)
    m._last_understanding = u
    return u


def acted(m, derivation):
    """``derivation`` with an ``act`` thought for each row, emitting the
    row's answer: spoken output requires an act emission (a6802ab33b; Alec,
    2026-12-07: "if act() is not voluntary chosen, no action happens"), and
    a test of the walk that speaks a held answer supplies it. Each act is
    formed and executed by the grammar's own ``act`` executor, as the
    thought controller runs it (``test_sentence_path``); only the choice of
    ``act`` is supplied."""
    from dataclasses import replace
    from Meaning import ConceptualMeaning
    from Models import SelectedThoughtResult
    from QueryWork import QueryWorkBudget
    from Thoughts import ThoughtRecord
    registry = m.grammatical_thoughts
    thoughts = []
    for row in range(len(derivation.conceptual_answer)):
        meanings = derivation.answer_meanings[row] if row < len(derivation.answer_meanings) else ()
        value = (meanings[0] if meanings else
                 ConceptualMeaning.from_description(derivation.conceptual_answer[row, 0]))
        request = registry.form('act', value)
        work = QueryWorkBudget(32)
        with m._query_boundary_scope((row,)):
            context = m._thought_grammar_context(request, row=row, work=work, continuation=None)
            result = registry.execute(request, context)
        record = ThoughtRecord(0, 0, 'thought', 0, request, operation='act', result=result)
        thoughts.append((row, SelectedThoughtResult(value, dict(result.evidence), work, (record,), result)))
    return replace(derivation, selected_thoughts=tuple(thoughts))


@pytest.mark.usefixtures('eager_reading')
def test_held_answer_idea_ignores_later_staging_and_memory_context():
    from What import What, LTMSlot
    from Layers import WhatInteractionMemory
    m = _model()
    m._tensor_peer_while_eager = True
    m._chart_compose_per_word = lambda: None
    # A real interaction memory, including configurations without discourse.
    memory = m._what_memory()
    if memory is None:
        memory = WhatInteractionMemory(batch=2, capacity=8)
        object.__setattr__(m.symbolSpace, "what_memory", memory)
    questions = (What.supervised(0), What.supervised(1))
    try:
        with torch.no_grad():
            u = _capture_program_probe(m, ["12 plus 1", "3 plus 4"])
            D = int(m.conceptualSpace.stm.concept_dim)
            module = m._question_conditioner(D, device=torch.device("cpu"), dtype=torch.float32)
            torch.manual_seed(19)
            module.weight.normal_(0, 0.04)  # zero init must not hide live context reads
            d = m.resolveAnswer(u, questions)
            before = m._materialize_answer_idea(u, d, questions)[0].clone()
            _capture_program_probe(m, ["8 plus 2", "5 plus 9"])
            # Legacy parity injection cannot share ordinary thought history.
            memory.reset()
            for b in range(2):
                memory.append_what_slot(LTMSlot(input=torch.full((D,), 7.0),
                                               output=torch.full((D,), -3.0)), b=b)
            after = m._materialize_answer_idea(u, d, questions)[0]
        torch.testing.assert_close(after, before, rtol=0, atol=0)
    finally:
        m.End()
        m.symbolSpace.soft_reset()


@pytest.mark.usefixtures('eager_reading')
def test_materialised_answer_uses_one_conditioning_application():
    from What import What
    m = _model()
    m._tensor_peer_while_eager = True
    m._chart_compose_per_word = lambda: None
    calls = []
    hook = None
    try:
        with torch.no_grad():
            u = _capture_program_probe(m, ["12 plus 1", "3 plus 4"])
            D = int(m.conceptualSpace.stm.concept_dim)
            module = m._question_conditioner(D, device=torch.device("cpu"), dtype=torch.float32)
            hook = module.register_forward_hook(lambda *_args: calls.append(1))
            d = m.resolveAnswer(u, What.supervised(0))
            m._materialize_answer_idea(u, d, What.supervised(0))
        assert len(calls) == 1
    finally:
        if hook is not None:
            hook.remove()
        m.End()
        m.symbolSpace.soft_reset()


@pytest.mark.usefixtures('eager_reading')
def test_resolved_recall_keeps_its_program_after_memory_advances(tmp_path, monkeypatch):
    from What import What
    from test_meronomy_ladder import _build_ladder_variant
    m = _build_ladder_variant(tmp_path, "owned_recall", [
        ("<sentenceExpectation>false</sentenceExpectation>", "<sentenceExpectation>true</sentenceExpectation>")])
    m._tensor_peer_while_eager = True
    m._chart_compose_per_word = lambda: None
    # This ownership check selects a past field explicitly. An untrained
    # parse of the fixture must not replace it with an unrelated thought.
    monkeypatch.setattr(ThoughtStream, 'resolve_fields', lambda *a, **kw: ())
    # The subject is the recall of a past field: each word a look takes is
    # pushed, supplied in the test only (an untaught chooser may push none,
    # and a sentence with nothing on its tree leaves nothing to recall).
    from reading_fixtures import push_where_offered
    push_where_offered(m, monkeypatch)
    from nomination_fixtures import nominated_forms
    nominated_forms(m, ["12 plus 1", "3 plus 4", "8 plus 2", "5 plus 9", "4 plus 1"])
    try:
        with torch.no_grad():
            first = _capture_program_probe(m, ["12 plus 1", "3 plus 4"])
            disc = m.symbolSpace.expectation
            assert disc is not None
            current = _capture_program_probe(m, ["8 plus 2", "5 plus 9"])
            questions = (What.past(1), What.past(1))
            d = m.resolveAnswer(current, questions)
            assert d.row_sources == ("recall", "recall")
            before = m._materialize_answer_idea(current, d, questions)[0].clone()
            _capture_program_probe(m, ["5 plus 9", "4 plus 1"])
            after = m._materialize_answer_idea(current, d, questions)[0]
            # A pooled AR prediction is not a conceptual answer program.
            future = m.resolveAnswer(current, (What.future(0), What.future(1)))
            assert future.sentence_states == (None, None) and not future.resolved
            idea, resolved, sources, _ = m._materialize_answer_idea(
                current, future, (What.future(0), What.future(1)))
            assert not bool(resolved.any()) and not bool(idea.any())
            assert sources == ("idea:no-concept-predictor",) * 2
        torch.testing.assert_close(after, before, rtol=0, atol=0)
    finally:
        m.End()
        m.symbolSpace.soft_reset()



@pytest.mark.slow
def test_compiled_understanding_captures_explicit_sentence_products():
    from What import What
    from test_compiled_word_chunk import _stage_fullgraph_tensor_peer
    m = _model()
    m._chart_compose_per_word = lambda: None
    torch._dynamo.reset()
    compiled = torch.compile(m._forward_with_compiled_sentence_state,
                             backend="eager", fullgraph=True)
    try:
        # MTM nominates a form on recurrence (sigma-pi §21, rule 20).
        from nomination_fixtures import nominated_sentences; nominated_sentences(m, ["12 plus 1", "3 plus 4"])
        _stage_fullgraph_tensor_peer(m, ["12 plus 1", "3 plus 4"])
        with torch.no_grad():
            explicit = compiled(None)
            assert len(explicit) == 21
            # The kernel ABI stays fixed. The common sentence driver then
            # owns the completed fields and discards its operation journal.
            m._tensor_peer_while_eager = True
            u = _capture_program_probe(m, ["12 plus 1", "3 plus 4"])
            d = m.resolveAnswer(u, What.supervised(0))
            idea, resolved, _, _ = m._materialize_answer_idea(u, d, What.supervised(0))
            assert torch.is_tensor(idea) and bool(idea.abs().sum() > 0)
            assert bool(resolved.all())
            assert len(u.execution) == 4
            m._last_understanding = u
            _stop(m)
            m.ask(What.supervised(0), execution=u.execution, record=False, iteration=1)
            assert m._last_understanding is u
            for b, record in enumerate(u.sentence_states):
                assert record is not None
                torch.testing.assert_close(record.end_state, m._sentence_fields[0][b].end_state)
                assert int(record.meaning.role_mask.sum()) in (1, 3)
                assert not hasattr(record, 'actions')
                assert not hasattr(record, 'leaves')
    finally:
        torch._dynamo.reset()
        m.End()
        m.symbolSpace.soft_reset()


def test_packed_recall_observes_captured_sentence_programs(tmp_path, eager_reading):
    from What import What
    from test_reverse_traversal import _stage_packed
    from test_meronomy_ladder import _build_ladder_variant
    m = _build_ladder_variant(tmp_path, "owned_packed", [
        ("<occurrenceCapacity>8</occurrenceCapacity>", "<occurrenceCapacity>16</occurrenceCapacity>"),
        ("<sentenceExpectation>false</sentenceExpectation>", "<sentenceExpectation>true</sentenceExpectation>")])
    m._tensor_peer_while_eager = True
    m._chart_compose_per_word = lambda: None
    m._install_unit_span_fn()
    try:
        # MTM nominates a form on recurrence (sigma-pi §21, rule 20).
        from nomination_fixtures import nominated_sentences; nominated_sentences(m, [["12 plus 1", "3 plus 4"], ["8 plus 2"]])
        with torch.no_grad():
            for brick, (eos, expected_counts) in (
                (["12 plus 1", "8 plus 2"], ([False, True], (1, 1))),
                (["3 plus 4", ""], ([True, True], (2, 1))),
            ):
                inputs = m.inputSpace.prepInput(brick)
                out = m(inputs)
                expected_present = torch.tensor([bool(x) for x in brick])
                assert torch.equal(m.inputSpace._sentence_present_mask, expected_present)
                u = m._capture_understanding(out)
                assert u.sentence_fields[0][0] is not None
                assert (u.sentence_fields[0][1] is not None) == bool(brick[1])
                assert u.sentence_states[0] is u.sentence_fields[0][0]
                for b, count in enumerate(expected_counts):
                    history = m._recall_sentence_history()[b]
                    assert len(history) == count
                    if brick[b]:
                        owned = u.sentence_fields[0][b]
                        saved = history[-1]
                        torch.testing.assert_close(saved.end_state, owned.end_state.cpu())
                        assert saved.refs == owned.refs
                        assert not saved.meaning.roles.requires_grad
                m.flush_word_buffers()
                m.dispatch_sentence_soft_reset(eos)
                m.dispatch_per_row_reset(eos)
                m.dispatch_soft_reset()
                m.post_tick_compact()
    finally:
        m.End()
        m.symbolSpace.soft_reset()
