"""Supervised training on the ``reverseOutput()`` path (Alec 2026-09-09:
"this will need supervised training on the output() path; do we have
tests that provide that?").

On the parallel XOR topology the answer path memorizes supervised labels
(the Step-7 causal test already trained it).  On the SERIAL grammar
topology (``MM_phrase_decode``: symbolicOrder 1, complete.grammar, word
analysis, 1024 wide) it did not until the answer path was seeded from
the grammar's ROOT IDEA (``Understanding.answer_seed``): the ``symbols``
tensor there is the symbol-space activation over a codebook with two
active rows at initialization and is the same for every sentence
(relative spread ~0.03 against ~0.5 for the root idea).  With the seed
the path memorizes eight labels at lr 1e-3 (5e-3 diverges on this
1024-wide topology)."""
import os
import sys
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("BASICMODEL_DEVICE", "cpu")
os.environ.setdefault("MODEL_COMPILE", "eager")

import pytest
import torch

_ROOT = Path(__file__).resolve().parent.parent
_BIN = _ROOT / "bin"
_DATA = _ROOT / "data"
if str(_BIN) not in sys.path:
    sys.path.insert(0, str(_BIN))

from What import What  # noqa: E402


def _build(config_path, dataset):
    import Language
    from util import init_config
    from data import TheData
    import Models

    init_config(path=str(config_path), defaults_path=str(_DATA / "model.xml"))
    Language.TheGrammar._configured = False
    TheData.load(dataset)
    m, _ = Models.BaseModel.from_config(str(config_path), data=TheData)
    return m.to("cpu")


def _spread(t):
    n = t.shape[0]
    t = t.reshape(n, -1)
    d = torch.cdist(t, t)
    return float(d[~torch.eye(n, dtype=torch.bool)].mean() / (t.norm(dim=-1).mean() + 1e-9))


def _train_accuracy(m):
    data = m.inputSpace.data
    n = data.what_extent("train")
    m.eval()
    with torch.no_grad():
        x = m.inputSpace.prepInput(list(data.train_input))
        y = m.outputSpace.prepOutput(list(data.train_output))
        answers = m._answer_batch(tuple(What.supervised(i) for i in range(n)), x)
        pred = torch.stack([a.what.reshape(-1) for a in answers])
        target = y.reshape(n, -1)
    m.train()
    if target.shape[-1] == 1:
        return float(((pred > 0.5).float() == target).float().mean())
    return float((pred.argmax(-1) == target.argmax(-1)).float().mean())


def _memorize(m, epochs, lr=5e-3, batch=8):
    opt = m.getOptimizer(lr=lr)
    best = 0.0
    for epoch in range(1, epochs + 1):
        m.train()
        m.runEpoch(optimizer=opt, batchSize=batch, split="train")
        if epoch % 10 == 0:
            best = max(best, _train_accuracy(m))
            if best >= 1.0:
                break
    return best


@pytest.fixture(scope="module")
def xor_synth_config(tmp_path_factory):
    src = (_DATA / "MM_text.xml").read_text()
    src = src.replace("<architecture>", "<architecture>\n    <answerSynthesis>true</answerSynthesis>", 1)
    path = tmp_path_factory.mktemp("cfg") / "MM_xor_synth.xml"
    path.write_text(src)
    return path


@pytest.fixture(scope="module")
def serial_synth_config(tmp_path_factory):
    src = (_DATA / "MM_ladder.xml").read_text()
    assert src.count("<answerSynthesis>true</answerSynthesis>") == 1
    path = tmp_path_factory.mktemp("cfg") / "MM_phrase_synth.xml"
    path.write_text(src)
    return path


@pytest.mark.slow
def test_output_path_memorizes_supervised_labels_on_the_parallel_topology(xor_synth_config, eager_reading):
    from numeric_xor import certificate
    model,answers,error=certificate()
    assert float(((answers>.5)==torch.tensor([False,True,True,False])).float().mean())>=1.0


@pytest.mark.slow
def test_serial_answer_path_varies_with_the_input(serial_synth_config, eager_reading):
    """The answer path can only be trained on what varies with the input:
    the symbolic root that seeds synthesis must differ across different
    sentences at least as much as the conceptual state does."""
    m = _build(serial_synth_config, "phrases")
    m.eval()
    data = m.inputSpace.data
    # MTM nominates a form on recurrence (sigma-pi §21, rule 20).
    from nomination_fixtures import nominated_sentences; nominated_sentences(m, list(data.train_input))
    with torch.no_grad():
        x = m.inputSpace.prepInput(list(data.train_input))
        u = m.understand(x)
        c = m.reverseOutput(u, m.resolveAnswer(u, tuple(What.supervised(i) for i in range(len(data.train_input)))))
    # Serial understanding owns completed fields; dense compatibility
    # carriers are absent. Compare the owned roots and resolved answer input.
    conceptual = _spread(torch.stack([field.end_state for field in u.sentence_states]))
    seed = _spread(c.derivation.conceptual_answer)
    actual = _spread(c.actual)
    assert conceptual > 0.3, conceptual                    # the understanding varies
    assert seed > 0.3, seed                                # so does what seeds the answer
    assert actual > 0.1, actual                            # and the emitted answer


@pytest.mark.slow
@pytest.mark.trained('ask')
def test_output_path_memorizes_supervised_labels_on_the_serial_topology(serial_synth_config, eager_reading):
    m = _build(serial_synth_config, "phrases")
    completed = m.understand(m.inputSpace.prepInput(
        list(m.inputSpace.data.train_input[:2]))).sentence_states
    assert len(completed) == 2 and all(torch.is_tensor(field.end_state) for field in completed)
    from slow_budget import slow_count
    assert _memorize(m, epochs=slow_count(40), lr=1e-3) >= 1.0



_NATIVE_CONCEPT_WIDTHS = [
    pytest.param(264, id="development"),
    pytest.param(1032, id="production", marks=pytest.mark.slow),
]


def _native_answer_model(tmp_path, output_loop=False, *, concept_width=272, answer_synthesis=True):
    """Distinct concept/percept widths; production width is an explicit slow case."""
    from architecture import WHEN_WIRES, WHERE_WIRES
    from test_meronomy_ladder import _build_ladder_variant
    if concept_width <= 128 + WHERE_WIRES + WHEN_WIRES:
        raise ValueError("native fixture requires concepts wider than percepts")
    src = (_DATA / "MM_ladder.xml").read_text()
    def block(name):
        start = src.index("<" + name + ">")
        end = src.index("</" + name + ">", start) + len(name) + 3
        return src[start:end]
    cs, ws, output = block("ConceptualSpace"), block("WholeSpace"), block("OutputSpace")
    # The fixture declares a 156-wide native face, the resolved percept
    # event: 128 of content and one percept band. Resolution retains the
    # meaning complement.
    declared_width = concept_width
    native_cs = cs
    for tag in ("nInputDim", "nDim", "nOutputDim"):
        native_cs = native_cs.replace(f"<{tag}>156</{tag}>", f"<{tag}>{declared_width}</{tag}>")
    native_cs = (native_cs.replace("<nVectors>4096</nVectors>", "<nVectors>256</nVectors>")
                 .replace("<activeVectors>4096</activeVectors>", "<activeVectors>256</activeVectors>"))
    native_ws = ws.replace("<nInputDim>156</nInputDim>", f"<nInputDim>{declared_width}</nInputDim>")
    native_output = output.replace("<nInputDim>156</nInputDim>", f"<nInputDim>{declared_width}</nInputDim>")
    replacements = [(cs, native_cs), (ws, native_ws), (output, native_output)]
    if not answer_synthesis:
        replacements.append(("<answerSynthesis>true</answerSynthesis>", "<answerSynthesis>false</answerSynthesis>"))
    # The widths asserted below are the property tower's.
    from property_wholes import property_wholes
    with property_wholes():
        m = _build_ladder_variant(tmp_path, "native_answer", replacements)
    m._tensor_peer_while_eager = True
    m._chart_compose_per_word = lambda: None
    m.synthesis_bindings = 0  # named percepts must not hide a dead answer operand
    assert m.answer_synthesis is answer_synthesis
    # 128 of content and one percept band: a start, an end and a time.
    assert m.wholeSpace.subspace.muxedSize == 128 + WHERE_WIRES + WHEN_WIRES
    assert m.conceptualSpace.stm.concept_dim == concept_width
    return m


@pytest.mark.usefixtures('taught_models')
@pytest.mark.parametrize("concept_width", _NATIVE_CONCEPT_WIDTHS)
@pytest.mark.parametrize("output_loop", [False, True])
def test_native_answer_uses_owned_ideas_without_dense_symbol_state(tmp_path, output_loop, concept_width, eager_reading, monkeypatch):
    from dataclasses import replace
    from test_output_walk import _capture_program_probe, _stop
    m = _native_answer_model(tmp_path, output_loop, concept_width=concept_width)
    # The forms are words, nominated by MTM before this reading.
    from nomination_fixtures import nominated_forms
    nominated_forms(m, ["1 plus 2", "3 plus 4"])
    from reading_fixtures import read_in_source_order
    read_in_source_order(m, monkeypatch)
    from reading_fixtures import take_binary_rules
    take_binary_rules(m, monkeypatch, operation='sum')
    m.eval()
    if output_loop:
        _stop(m)
    try:
        with torch.no_grad():
            u = _capture_program_probe(m, ["1 plus 2", "3 plus 4"])
            assert len(u.sentence_states) == 2 and all(p is not None for p in u.sentence_states)
            # The untrained binder may legitimately select the same referent
            # in both parses. This reader contract needs two distinct native
            # ideas, not an assumption about that untrained policy's choices.
            from Meaning import ConceptualMeaning
            owner = m._concept_owner()
            native_rows = torch.tensor([next(row for identity in owner.word_concepts(word)
                if (row := owner._concept_row_of(identity)) is not None) for word in ('1', '3')],
                device=owner.similarity_codebook.getW().device)
            ideas = owner.similarity_codebook.lookup_rows(native_rows)
            fields = tuple(replace(field, meaning=ConceptualMeaning.from_description(idea),
                                   query=None, thought_completed=True)
                           for field, idea in zip(u.sentence_states, ideas))
            u = replace(u, sentence_states=fields)
            # These dense compatibility carriers cannot own a production answer.
            owned = replace(u, symbolic_state=None, conceptual_state=None, answer_seed=None)
            derivation = m.resolveAnswer(owned, (What.supervised(0), What.supervised(1)))
            motor = m.reverseOutput(owned, derivation)
            assert motor.trace[-1]['operation'] == 'output:single'
            assert motor.concepts.shape == (2, 0, 1)
            if owned.motor_cortex is None:
                assert not motor.surface.any()
            # Exercise the standalone generator with the same owned ideas.
            prepared = replace(owned, sentence_records=(), motor_cortex=None)
            c = m.reverseOutput(prepared, derivation)
        assert c.derivation.resolved
        assert c.concepts.shape[0] == 2 and c.concepts.shape[-1] == concept_width
        assert not torch.equal(c.concepts[0], c.concepts[1])
        assert bool(torch.isfinite(c.actual).all())
        assert not torch.equal(c.actual[0], c.actual[1])
        for saved, selected in zip(owned.sentence_states, c.derivation.sentence_states):
            assert selected is saved
    finally:
        m.End()
        m.symbolSpace.soft_reset()
        torch._dynamo.reset()


def _assert_output_owns_the_walk(m):
    # The shared chooser is trained by reconstruction, and no separate
    # output_policy loss is registered; the answer's trace names its owner.
    assert any(item.get('owner') == 'output'
               for item in m._last_answer_construction.trace)


def _dedicated_answer_parameters(m):
    return [p for p in m.synthesis_parameters() if p.requires_grad]


def _answer_training_probe(m, opt, questions):
    """Observe real answer loss, the trained total, and the resulting step."""
    initial_params = _dedicated_answer_parameters(m)
    initial_values = [p.detach().clone() for p in initial_params]
    observed, recorded = {}, {}
    backward, record = m._backward_training_loss, m.record_loss
    constructions=[]
    reverse_output=m.reverseOutput
    def capture_construction(*args, **kwargs):
        value=reverse_output(*args, **kwargs)
        constructions.append(value)
        return value
    m.reverseOutput=capture_construction

    def record_probe(name, value, **kwargs):
        recorded[name] = value
        if name == 'output':
            # Generation may materialize a reader before registering its
            # cost. Capture it here even if no batch backward is needed.
            params = _dedicated_answer_parameters(m)
            initial = dict(zip(map(id, initial_params), initial_values))
            observed.setdefault('params', params)
            observed.setdefault('before', [initial.get(id(p), p.detach().clone()) for p in params])
        return record(name, value, **kwargs)

    def backward_probe(total, amp_scaler=None, **kwargs):
        sentence = getattr(m, '_sentence_backward', False)
        if sentence:
            assert 'output' not in recorded
            reader = m._single_sentence_objectives
            if 'output' not in reader:
                return backward(total, amp_scaler, **kwargs)
            total = reader['output']
        params = _dedicated_answer_parameters(m)
        observed["params"] = params
        initial = dict(zip(map(id, initial_params), initial_values))
        observed["before"] = [initial.get(id(p), p.detach().clone()) for p in params]
        observed["total_grads"] = torch.autograd.grad(
            total, params, retain_graph=True, allow_unused=True)
        answer_loss = total if sentence else recorded["output"]
        c = m._last_answer_construction
        if sentence:
            candidates=[value for value in constructions if value.actual.requires_grad]
            grads=torch.autograd.grad(answer_loss, [value.actual for value in candidates],
                                      retain_graph=True, allow_unused=True)
            c=next((value for value,grad in zip(candidates,grads)
                    if grad is not None and bool(grad.any())),c)
        observed["answer_loss"] = float(answer_loss.detach())
        observed["answer_requires_grad"] = answer_loss.requires_grad
        active = m.question_conditioners[str(m.conceptualSpace.stm.concept_dim)].weight
        observed["active_index"] = next(i for i, p in enumerate(params) if p is active)
        if answer_loss.requires_grad:
            observed["realization_grad"] = torch.autograd.grad(
                c.percepts.sum(), active, retain_graph=True, allow_unused=True)[0]
            observed["actual_grad"] = torch.autograd.grad(
                answer_loss, c.actual, retain_graph=True, allow_unused=True)[0]
            if torch.is_tensor(c.surface) and c.surface.requires_grad:
                observed["surface_grad"] = torch.autograd.grad(
                    answer_loss, c.surface, retain_graph=True, allow_unused=True)[0]
        return backward(total, amp_scaler, **kwargs)

    m.record_loss, m._backward_training_loss = record_probe, backward_probe
    try:
        batch = (m.inputSpace.prepInput(["1 plus 2", "3 plus 4"]),
                 torch.zeros(2, 1, 1))
        m.runBatch(train=True, batchSize=2, split="train", optimizer=opt,
                   batch_override=batch, questions=questions)
    finally:
        m.record_loss, m._backward_training_loss = record, backward
        m.reverseOutput=reverse_output
    if "answer_loss" not in observed:
        # A no-answer batch can finish with trial steps alone. Keep the same
        # no-credit and unchanged-weight assertions without inventing a step.
        answer_loss = recorded["output"]
        observed.update(total_grads=tuple(p.grad for p in observed['params']),
            answer_loss=float(answer_loss.detach()),
            answer_requires_grad=answer_loss.requires_grad)
    observed["changed"] = [not torch.equal(p, old) for p, old in
                           zip(observed["params"], observed["before"])]
    observed["mask"] = m._last_answer_mask.tolist()
    observed["recorded"] = recorded
    return observed


@pytest.mark.slow
@pytest.mark.parametrize("concept_width", _NATIVE_CONCEPT_WIDTHS)
@pytest.mark.parametrize("output_loop", [False, True])
def test_native_realized_answer_loss_trains_the_active_conditioner(tmp_path, output_loop, concept_width, eager_reading):
    m = _native_answer_model(tmp_path, output_loop, concept_width=concept_width)
    opt = m.getOptimizer(lr=1e-3)
    try:
        got = _answer_training_probe(m, opt, (What.supervised(0), What.supervised(1)))
        i = got["active_index"]
        assert got["answer_loss"] > 0 and got["answer_requires_grad"]
        assert got["total_grads"][i] is not None
        assert bool(got["total_grads"][i].abs().sum() > 0)
        # The landed form/meaning split realizes the native form directly.
        # Its percept loss trains form conditioning, never the meaning band;
        # meaning-loss inverse credit has its own paired-kernel certificate.
        native_width = int(m.perceptualSpace.subspace.muxedSize)
        assert bool(got["realization_grad"][:native_width].abs().sum() > 0)
        assert torch.count_nonzero(got["realization_grad"][native_width:]) == 0
        assert m._last_answer_construction.percepts.shape[-1] == native_width
        assert got["changed"][i]
        assert got["actual_grad"] is not None and bool(got["actual_grad"].abs().sum() > 0)
        owned = [id(p) for group in opt.param_groups for p in group["params"]]
        assert owned.count(id(got["params"][i])) == 1
        # A completed field may decline an episode and have no legacy slot.
        # Its owned derivation still retains the exact source field.
        for b, field in enumerate(m._last_answer_construction.derivation.sentence_states):
            assert field is m._last_understanding.sentence_states[b]
            root_input = field.end_state
            assert root_input.shape[-1] == concept_width
            expected = m._last_understanding.sentence_states[b].end_state
            torch.testing.assert_close(root_input.reshape_as(expected), expected)
    finally:
        m.End()
        m.symbolSpace.soft_reset()
        torch._dynamo.reset()


@pytest.mark.slow
def test_available_input_targets_do_not_train_answer_modules_after_adam(eager_reading):
    from copy import deepcopy
    from test_output_walk import _model
    m = _model()
    m._tensor_peer_while_eager = True
    m._chart_compose_per_word = lambda: None
    data = m.inputSpace.data
    saved_addresses = deepcopy(data.source_addresses["train"])
    had_outputs = data.has_supervised_outputs
    for address in data.source_addresses["train"]:
        address["document"] = 0
        address["sentence"] = address["row"]
    opt = m.getOptimizer(lr=1e-3)
    try:
        supplied = (What.supervised(0), What.supervised(1))
        # Warm the live generate chooser's Adam moments before testing both
        # output modes. Shared maps may still learn from reconstruction;
        # only dedicated answer parameters must stop receiving credit.
        got = _answer_training_probe(m, opt, supplied)
        assert got["changed"][got["active_index"]]
        _assert_output_owns_the_walk(m)
        assert all(opt.state.get(p) for p in _dedicated_answer_parameters(m))
        for family, questions in (
                ("present", (What.present(0), What.present(1))),
                ("past", (What.past(1), What.past(2))),
                ("future", (What.future(0), What.future(1))),
                ("missing-label", supplied)):
            if family == "missing-label":
                data.has_supervised_outputs = False
            else:
                assert all(data.what(q).available for q in questions)
            baselines = (m.__dict__.get("_output_policy_baseline"),
                         m.__dict__.get("_selected_thought_policy_baseline"))
            got = _answer_training_probe(m, opt, questions)
            assert got["mask"] == [False, False], family
            assert got["answer_loss"] == 0 and not got["answer_requires_grad"], family
            assert all(g is None for g in got["total_grads"]), family
            assert not any(got["changed"]), family
            assert baselines == (m.__dict__.get("_output_policy_baseline"),
                                 m.__dict__.get("_selected_thought_policy_baseline")), family
    finally:
        data.has_supervised_outputs = had_outputs
        data.source_addresses["train"] = saved_addresses
        m.End()
        m.symbolSpace.soft_reset()
        torch._dynamo.reset()


@pytest.mark.usefixtures('property_wholes')
def test_mixed_supplied_numeric_and_automatic_text_trains_only_supplied_row(tmp_path, monkeypatch, eager_reading):
    from copy import deepcopy
    m = _native_answer_model(tmp_path, False, answer_synthesis=False)
    from nomination_fixtures import nominated_sentences
    from reading_fixtures import read_in_source_order, take_binary_rules
    nominated_sentences(m, ['1 plus 2', '3 plus 4'])
    read_in_source_order(m, monkeypatch)
    take_binary_rules(m, monkeypatch, operation='sum')
    data = m.inputSpace.data
    saved_addresses = deepcopy(data.source_addresses['train'])
    for address in data.source_addresses['train']:
        address['document'] = 0
        address['sentence'] = address['row']
    # The reader is taught by the local session (4011121613): the session
    # takes the supplied target and the mask of the rows it may teach, and
    # proposes the reader's correction from them. What each row asks of the
    # reader is its masked error, where the gradient at its readout was.
    from LocalLearning import LocalLearningSession
    corrections = []
    numeric = LocalLearningSession.numeric_target
    def taught(session, target, mask=None):
        if session.numeric is None:
            return numeric(session, target, mask)
        layer, _, read = session.numeric
        assert layer is m.outputSpace.field_readout and mask is not None
        error = target.reshape_as(read).to(read) - read
        corrections.append((mask.detach().clone(), (error * mask.reshape(-1, 1)).detach().clone()))
        return numeric(session, target, mask)
    monkeypatch.setattr(LocalLearningSession, 'numeric_target', taught)
    before = [p.detach().clone() for p in m.outputSpace.field_readout.parameters()]
    try:
        questions = (What.future(0), What.supervised(1))
        assert all(data.what(q).available for q in questions)
        m.runBatch(train=True, optimizer=m.getOptimizer(lr=1e-3), batchSize=2,
            split='train', questions=questions,
            batch_override=(m.inputSpace.prepInput(['1 plus 2', '3 plus 4']), torch.zeros(2, 1, 1)))
        assert m._last_answer_mask.tolist() == [False, True]
        assert corrections
        assert all(mask.tolist() == [False, True] for mask, _ in corrections)
        assert all(not correction[0].any() for _, correction in corrections)
        assert sum(correction[1].abs().sum() for _, correction in corrections) > 0
        assert any(not torch.equal(old, parameter) for old, parameter in
                   zip(before, m.outputSpace.field_readout.parameters()))
    finally:
        data.source_addresses['train'] = saved_addresses
        m.End(); m.symbolSpace.soft_reset(); torch._dynamo.reset()


@pytest.mark.slow
def test_supplied_text_scores_fixed_surface_and_masks_automatic_text(eager_reading):
    from test_output_walk import _model
    m = _model()
    assert next(m.parameters()).device.type == torch.device(
        os.environ["BASICMODEL_DEVICE"]).type
    m._tensor_peer_while_eager = True
    m._chart_compose_per_word = lambda: None
    data = m.inputSpace.data
    saved_outputs = data.train_output
    opt = m.getOptimizer(lr=1e-3)
    questions = (What.supervised(0), What.present(1))
    try:
        data.train_output = ["9 minus 8", "2 times 3"] + list(saved_outputs[2:])
        got = _answer_training_probe(m, opt, questions)
        assert got["mask"] == [True, False]
        assert got["answer_loss"] > 0 and got["answer_requires_grad"]
        assert got["surface_grad"] is not None
        assert bool(got["surface_grad"][0].abs().sum() > 0)
        assert torch.count_nonzero(got["surface_grad"][1]) == 0
        _assert_output_owns_the_walk(m)
        c = m._last_answer_construction
        before = {name: getattr(c, name).detach().clone()
                  for name in ("actual", "concepts", "percepts", "surface")}
        with torch.no_grad():
            before_target, before_mask = m._what_answer_target(
                questions, torch.zeros(2, 1, 1), supervised_only=True)
            before_cost = float(m._reverse_event_loss(
                c.surface[before_mask], before_target[before_mask]))
        # A different desired answer changes scoring only. Reuse exactly
        # the existing construction and do not run forward/output again.
        data.train_output = ["1 plus 2", "3 plus 4"] + list(saved_outputs[2:])
        m._last_what_desired = tuple(data.what(q) for q in questions)
        with torch.no_grad():
            after_target, mask = m._what_answer_target(
                questions, torch.zeros(2, 1, 1), supervised_only=True)
            after_cost = float(m._reverse_event_loss(
                c.surface[mask], after_target[mask]))
        assert mask.tolist() == [True, False]
        assert not torch.equal(before_target, after_target)
        assert abs(after_cost - before_cost) > 1e-6
        for name, value in before.items():
            torch.testing.assert_close(getattr(m._last_answer_construction, name),
                                       value, rtol=0, atol=0)
    finally:
        data.train_output = saved_outputs
        m.End()
        m.symbolSpace.soft_reset()
        torch._dynamo.reset()


@pytest.mark.parametrize("concept_width", _NATIVE_CONCEPT_WIDTHS)
def test_legacy_parity_memory_cannot_change_an_owned_conceptual_answer(tmp_path, concept_width, eager_reading):
    from What import LTMSlot
    from Layers import WhatInteractionMemory
    from test_output_walk import _capture_program_probe
    m = _native_answer_model(tmp_path, False, concept_width=concept_width)
    m.eval()
    m.what_thinking_iterations = 2
    # This fixture replaces the normal memory; preserve enough history for
    # any legal unseeded episode and its nested-context drain records.
    memory = WhatInteractionMemory(batch=2, capacity=2 * m.attention_budget + 4)
    object.__setattr__(m.symbolSpace, "what_memory", memory)
    questions = (What.supervised(0), What.supervised(1))
    try:
        # MTM nominates a form on recurrence (sigma-pi §21, rule 20).
        from nomination_fixtures import nominated_sentences; nominated_sentences(m, ["1 plus 2", "3 plus 4"])
        with torch.no_grad():
            u = _capture_program_probe(m, ["1 plus 2", "3 plus 4"])
            base = torch.stack([field.end_state for field in u.sentence_states])
            module = m._ltm_attention(concept_width, 104, device=base.device, dtype=base.dtype)
            module["value"].weight.fill_(0.003)
            module["out"].weight.copy_(torch.eye(concept_width) * 0.1)
            response = torch.linspace(0.1, 0.3, 104)
            # Inject a legacy context through its own API; an unseeded
            # reading may have produced ordinary thought records beforehand.
            memory.reset()
            for b in range(2):
                memory.append_what_slot(LTMSlot(input=torch.zeros(104), output=response), b=b)
            deltas = torch.stack([m._attend_ltm(base[b, 0], [response]) for b in range(2)])
            assert bool(deltas.abs().sum() > 0)
            d = m._resolve_answer(u, questions)
            assert m.ltm_attention is module
            assert d.conceptual_answer.shape == (2, 3, concept_width)
            torch.testing.assert_close(d.conceptual_answer[:, 0], base[:, 0])
            torch.testing.assert_close(d.conceptual_answer[:, 1:], base[:, 1:])
            idea = m._materialize_answer_idea(u, d, questions)[0]
            torch.testing.assert_close(idea, d.conceptual_answer)
            # A lexical referent resolves through its definition row;
            # the completed row has no remembered word list.
            owner = m._concept_owner()
            # This is a lexical reader fixture: supply its DEF explicitly.
            # An unforced presentation admits a form without promising an object.
            from definition_fixtures import witness_object
            word_id = owner.interpret.word_for_form('plus')
            assert word_id is not None
            witness_object(owner, word_id)
            concept_id, = owner.definitions.objects(word_id)
            expected = owner.similarity_codebook.getW()[owner._concept_row_of(concept_id)]
            query = m._referent_representation(
                u, 0, ('1', 'plus', '2'), 'plus', base[:1], detach=False)
            torch.testing.assert_close(query[0, 0], expected)
            # Later state changes cannot revise the resolved thinking result.
            _capture_program_probe(m, ["5 plus 6", "7 plus 8"])
            memory.reset()
            memory.append_what_slot(LTMSlot(input=torch.ones(104),
                                           output=torch.full((104,), 8.0)), b=0)
            again = m._materialize_answer_idea(u, d, questions)[0]
            torch.testing.assert_close(again, idea, rtol=0, atol=0)
    finally:
        m.End()
        m.symbolSpace.soft_reset()
        torch._dynamo.reset()


@pytest.mark.parametrize("concept_width", _NATIVE_CONCEPT_WIDTHS)
@pytest.mark.parametrize("legacy_only", [False, True])
@pytest.mark.usefixtures('property_wholes')
def test_native_checkpoint_restores_active_answer_widths(tmp_path, legacy_only, concept_width, eager_reading):
    from test_output_walk import _capture_program_probe
    m = _native_answer_model(tmp_path, False, concept_width=concept_width)
    fresh = None
    try:
        with torch.no_grad():
            u = _capture_program_probe(m, ["1 plus 2", "3 plus 4"])
            m.reverseOutput(u, m.resolveAnswer(u, (What.supervised(0), What.supervised(1))))
            m.question_conditioners[str(concept_width)].weight.fill_(0.02)
            m.attention.router.operation_layer.chooser.menu_embedding[1, 0] = 0.17
            # The common decoder no longer constructs this legacy reader.
            from Spaces import OutputSpace
            OutputSpace.from_percepts(m.outputSpace, torch.zeros(2, *m.perceptualSpace.outputShape))
            m.outputSpace.percept_adapter.raw_L[32, 3] = -0.11
            if legacy_only:
                narrow = m._question_conditioner(136, device=torch.device("cpu"), dtype=torch.float32)
                narrow.weight.fill_(0.03)
                del m.question_conditioners[str(concept_width)]
        path = tmp_path / "native.ckpt"
        m.save_weights(str(path))
        folder = tmp_path / "fresh"
        folder.mkdir()
        fresh = _native_answer_model(folder, False, concept_width=concept_width)
        assert fresh.load_weights(str(path), strict=True)
        for before, after in zip(m.attention.router.operation_layer.chooser.parameters(), fresh.attention.router.operation_layer.chooser.parameters(),
                                 strict=True):
            torch.testing.assert_close(after, before, rtol=0, atol=0)
        for before, after in (
                (m.outputSpace.percept_adapter, fresh.outputSpace.percept_adapter),):
            assert getattr(before,"nInput",before.weight.shape[1] if hasattr(before,"weight") else None) == getattr(after,"nInput",after.weight.shape[1] if hasattr(after,"weight") else None)
            for key, value in before.state_dict().items():
                torch.testing.assert_close(after.state_dict()[key], value, rtol=0, atol=0)
        if legacy_only:
            assert torch.count_nonzero(fresh.question_conditioners[str(concept_width)].weight) == 0
            torch.testing.assert_close(fresh.question_conditioners["136"].weight,
                                       m.question_conditioners["136"].weight, rtol=0, atol=0)
        else:
            torch.testing.assert_close(fresh.question_conditioners[str(concept_width)].weight,
                                       m.question_conditioners[str(concept_width)].weight, rtol=0, atol=0)
        # The one trainer is the local session (4011121613). It keeps no
        # optimizer groups, so no synthesis parameter can be enlisted twice,
        # and it holds each of them out of autograd.
        from LocalLearning import LocalLearningSession
        opt = fresh.getOptimizer(lr=1e-3)
        assert isinstance(opt, LocalLearningSession)
        assert not any(group["params"] for group in opt.param_groups)
        synthesis = list(fresh.synthesis_parameters())
        assert synthesis or not legacy_only
        assert not any(p.requires_grad for p in synthesis)
    finally:
        for model in (m, fresh):
            if model is not None:
                model.End()
                model.symbolSpace.soft_reset()
        torch._dynamo.reset()


def test_question_conditions_the_first_occupied_answer_role():
    from Models import BasicModel
    m = BasicModel()
    answer = torch.tensor([[[0., 0.], [.2, .3], [.4, .5]]])
    module = m._question_conditioner(2, device=answer.device, dtype=answer.dtype)
    context = torch.ones(1, module.in_features)
    with torch.no_grad():
        module.weight.fill_(.01)
    got = m._condition_answer_on_question(answer, context)
    torch.testing.assert_close(got[:, 0], answer[:, 0], rtol=0, atol=0)
    torch.testing.assert_close(got[:, 2], answer[:, 2], rtol=0, atol=0)
    from Layers import cube_translate
    torch.testing.assert_close(got[:, 1], cube_translate(answer[:, 1], module(context)))
    got[:, 1].sum().backward()
    assert module.weight.grad.abs().sum() > 0
