"""Prepared answer reasoning must finish before surface realization begins."""
import pytest
import torch

from What import What
from generation_fixtures import standalone_answer
from test_output_path_supervised import _native_answer_model
from test_output_walk import _capture_program_probe, _stop
from nomination_fixtures import nominated_forms


def _given_idea(derivation, codes):
    """Supply an answer's content and occupancy together, independently of a question."""
    from dataclasses import replace
    from Meaning import ConceptualMeaning
    from Understanding import SentenceEndState
    meanings = tuple(ConceptualMeaning.from_description(row[0]) for row in codes)
    return replace(derivation, conceptual_answer=codes, conditioning_context=None,
        sentence_states=tuple(SentenceEndState(value) for value in meanings),
        answer_meanings=tuple((value,) for value in meanings))


def _with_identity_bank(model, understanding, codes):
    """Supply the lexical support of an explicit concluded working idea."""
    from dataclasses import replace

    record = understanding.sentence_records[-1]
    bank = record.primed
    batch, count = codes.shape[:2]
    from Corpus import admit_training_forms
    forms = ['fixture' + chr(97 + index) for index in range(count)]
    admitted = dict(nominated_forms(model, forms))
    owner = model._concept_owner()
    rows = codes.new_tensor([owner._concept_row_of(admitted[form.encode()])
                            for form in forms], dtype=torch.long)[None].expand(batch, -1)
    # The emitted point now stimulates the complete native inventory (§3.3),
    # rather than copying just the selected bank row. Give these fixture
    # identities the same declared codes at both reads.
    torch.testing.assert_close(codes, codes[:1].expand_as(codes))
    native_lookup = owner.similarity_codebook.lookup_rows
    declared = dict(zip(rows[0].tolist(), codes[0].unbind(0)))
    def lookup(requested, **kwargs):
        native = native_lookup(requested, **kwargs)
        return torch.stack([declared.get(int(row), value).to(native)
                            for row, value in zip(torch.as_tensor(requested).flatten(),
                                native.reshape(-1, native.shape[-1]))]).reshape_as(native)
    owner.similarity_codebook.lookup_rows = lookup
    bank = replace(bank, codes=codes, rows=rows,
                   weights=codes.new_ones(batch, count),
                   own=torch.ones(batch, count, dtype=torch.bool),
                   bytes=bank.bytes[:, :1].expand(-1, count, -1),
                   byte_valid=bank.byte_valid[:, :1].expand(-1, count, -1),
                   surface_present=bank.surface_present[:, :1].expand(-1, count),
                   primitive_support=bank.primitive_support[:, :1].expand(-1, count, -1),
                   forms=codes[..., :bank.forms.shape[-1]], form_wholes=None)
    return bank


@pytest.mark.parametrize("output_loop", [False, True])
@pytest.mark.usefixtures('property_wholes')
def test_realization_uses_a_held_derivation_without_running_resolution(
        tmp_path, monkeypatch, output_loop, eager_reading):
    model = _native_answer_model(tmp_path, output_loop)
    model.eval()
    if output_loop:
        _stop(model)
    questions = (What.supervised(0), What.supervised(1))
    try:
        with torch.no_grad():
            understanding = _capture_program_probe(model, ["1 plus 2", "3 plus 4"])
            held = model._resolve_answer(understanding, questions)

            def forbidden(*args, **kwargs):
                raise AssertionError("output realization must not run query or answer resolution")

            def rescan(*args, **kwargs):
                raise AssertionError("a held answer must reuse its bounded lexical read")

            resolve = model._resolve_answer
            monkeypatch.setattr(model, "_resolve_answer", forbidden)
            monkeypatch.setattr(model, "_resolve_step", forbidden, raising=False)
            monkeypatch.setattr(model, "answer_query", forbidden)
            import Generative
            with monkeypatch.context() as prepared:
                prepared.setattr(Generative, "lexical_candidates", rescan)
                tick = model.present()
                prepared.setattr(model, '_produced_when', tick, raising=False)
                first = model.reverseOutput(understanding, held)
            with monkeypatch.context() as next_sentence:
                next_sentence.setattr(model, "_resolve_answer", resolve)
                _capture_program_probe(model, ["5 plus 6", "7 plus 8"])
            with monkeypatch.context() as prepared:
                prepared.setattr(Generative, "lexical_candidates", rescan)
                # Both calls are trials of the same produced sentence. Its
                # shared tick is explicit; resetting the model clock alone
                # cannot rewind the retained occurrence clock (section 17.15).
                model.when_time.fill_(tick)
                model.when_encoding.t = tick
                prepared.setattr(model, '_produced_when', tick, raising=False)
                second = model.reverseOutput(understanding, held)
        assert first.derivation is held and second.derivation is held
        torch.testing.assert_close(second.actual, first.actual, rtol=0, atol=0)
        torch.testing.assert_close(second.concepts, first.concepts, rtol=0, atol=0)
    finally:
        model.End()
        model.symbolSpace.soft_reset()
        torch._dynamo.reset()


@pytest.mark.usefixtures('property_wholes')
def test_prepared_answer_generates_more_words_than_the_captured_input(tmp_path, eager_reading):
    """A fixed generate policy expands its answer; input actions supply no teacher.

    This verifies execution and independent termination, not learned language
    quality. The native benchmark separately measures sampled output lengths.
    """
    from dataclasses import replace

    model = _native_answer_model(tmp_path, True)
    model.eval()
    try:
        with torch.no_grad():
            understanding = _capture_program_probe(model, ["1", "2"])
            held = model.resolveAnswer(
                understanding, (What.supervised(0), What.supervised(1)))
            # An independently concluded four-leaf union and one terminal.
            # Paired forms are centroids; no additive lift inverse exists.
            language = model.attention.control
            choice = list(language._generate_binary_names).index("union")
            operator = language._generate_binary_ops[choice]
            form_width = operator.meaning_layout[0]
            leaves = held.conceptual_answer.new_zeros(4, held.conceptual_answer.shape[-1])
            leaves[torch.arange(4), torch.arange(4)] = .6
            leaves[torch.arange(4), form_width + torch.arange(4)] = .5
            halves = operator.compose(leaves[::2], leaves[1::2])
            direction = operator.compose(halves[0], halves[1])
            assert bool(direction.abs().sum() > 0)
            ideas = torch.zeros_like(held.conceptual_answer)
            ideas[0, 0] = direction
            ideas[1, 0] = leaves[0]
            held = _given_idea(held, ideas)
            # The walk's choices scored by hand: the rule, then stop.
            def fixed(top, features=None):
                scores = top.new_full((top.shape[0], language._generate_choices), -1000.)
                scores[:, -1] = 0
                scores[:, choice] = 1
                return scores
            language.inverse_scores = fixed
            codes = torch.cat((leaves, halves))[None].expand(2, -1, -1)
            bank = _with_identity_bank(model, understanding, codes)
            construction = standalone_answer(model, understanding, held, bank)
            lengths = (construction.concepts.abs().amax(-1) > 0).sum(-1)
        input_lengths = model.inputSpace._word_active_mask.sum(-1).tolist()
        assert input_lengths == [1, 1]
        assert lengths.tolist() == [4, 1]
        assert int(lengths[0]) > input_lengths[0]
        assert not bool(model._output_truncated.any())
        assert construction.derivation is held
    finally:
        model.End()
        model.symbolSpace.soft_reset()
        torch._dynamo.reset()


@pytest.mark.usefixtures('property_wholes')
def test_public_boundary_prepares_target_free_metadata_before_realization(tmp_path, eager_reading):
    model = _native_answer_model(tmp_path, False)
    model.eval()
    questions = (What.supervised(0), What.supervised(1))
    try:
        with torch.no_grad():
            understanding = _capture_program_probe(model, ["1 plus 2", "3 plus 4"])
            held = model.resolveAnswer(understanding, questions)
            assert held.questions == questions
            constructed = model.reverseOutput(understanding, held)
            assert constructed.derivation is held
            with pytest.raises(TypeError, match="AnswerDerivation"):
                model.reverseOutput(understanding, questions)
    finally:
        model.End()
        model.symbolSpace.soft_reset()
        torch._dynamo.reset()


@pytest.mark.parametrize("output_loop", [False, True])
@pytest.mark.usefixtures('property_wholes')
def test_prepared_concept_handoff_cuts_answer_state_gradient(tmp_path, monkeypatch, output_loop, eager_reading):
    from dataclasses import replace
    import Models

    monkeypatch.setattr(Models, "_GRAD_ANCHORS", {})
    model = _native_answer_model(tmp_path, output_loop)
    model.eval()
    # A built model is off the tape (local learning). What the answer's
    # percepts depend on is read here on a tape of this test's.
    model.requires_grad_(True)
    if output_loop:
        _stop(model)
    try:
        with torch.no_grad():
            understanding = _capture_program_probe(model, ["1", "2"])
            resolved = model.resolveAnswer(
                understanding, (What.supervised(0), What.supervised(1)))
        # The gradient boundary consumes a given answer. An untrained input
        # derivation can erase its root, so supply a readable concluded idea.
        # The idea is held for, not against: a meaning equal on both lanes
        # puts back nothing by the signed way back.
        source = torch.full_like(resolved.conceptual_answer, .2)
        form = model._concept_owner().similarity_codebook.mereology.percept_event_width
        source[..., form + (source.shape[-1] - form) // 2:] = 0
        source.requires_grad_()
        bank = _with_identity_bank(model, understanding, source[:, :1].detach())
        held = _given_idea(resolved, source)
        construction = standalone_answer(model, understanding, held, bank)
        loss = construction.percepts.square().mean()
        gradient = torch.autograd.grad(loss, source, allow_unused=True, retain_graph=True)[0]
        assert gradient is not None, 'the default shares the answer trunk'
        parameters = tuple(p for p in model.parameters() if p.requires_grad)
        gradients = torch.autograd.grad(loss, parameters, allow_unused=True)
        assert any(g is not None and bool(g.abs().any()) for g in gradients), (
            "a given state's answer must still depend on generation's parameters")
    finally:
        model.End()
        model.symbolSpace.soft_reset()
        torch._dynamo.reset()


@pytest.mark.usefixtures('property_wholes')
def test_percept_answer_keeps_live_meaning_and_reaches_its_operator(tmp_path, monkeypatch, eager_reading):
    from dataclasses import replace

    model = _native_answer_model(tmp_path, True)
    model.eval()
    try:
        with torch.no_grad():
            understanding = _capture_program_probe(model, ["1", "2"])
            held = model.resolveAnswer(understanding, (What.supervised(0), What.supervised(1)))
            language = model.attention.control
            index = list(language._generate_binary_names).index("lower")
            operator = language._generate_binary_ops[index]
            form_width = operator.meaning_layout[0]
            marker = torch.full((2, held.conceptual_answer.shape[-1]), .5)
            # Equal evidence lanes cancel at the percept inverse. Give
            # both terminals stronger affirmative than negative evidence.
            lane = (marker.shape[-1] - form_width) // 2
            marker[:, form_width + lane:] = .375
            leaf = marker.clone()
            # Different supports make a change in meaning observable
            # after normalizing the relative weights of the two words.
            leaf[:, form_width:form_width + lane // 2] = .4375
            marker[:, :form_width] = 0
            leaf[:, :form_width] = 0
            marker[:, 0] = .6
            leaf[:, 1] = .6
            operator.meaning_kernel.bias.fill_(-1)
            parent = operator.compose(marker, leaf)
            children = operator.reverse_blocks(parent, marker, reference_right=False)
            # Distinct forms make the centroid split progress. The declared
            # marker and content, not an invented balanced split, are recovered.
            torch.testing.assert_close(children[0], marker, rtol=0, atol=0)
            torch.testing.assert_close(children[1], leaf, rtol=0, atol=0)
            bank = _with_identity_bank(model, understanding, torch.stack((marker, leaf), 1))
            threshold = ((parent-.5).norm(dim=-1).min()
                         + torch.stack([(child-.5).norm(dim=-1).max() for child in children]).max()) / 2
            assert all(bool(((child-.5).norm(dim=-1) < threshold).all()) for child in children)
            assert bool(((parent-.5).norm(dim=-1) > threshold).all())
            state = torch.zeros_like(held.conceptual_answer)
            state[:, 0] = parent
        state.requires_grad_()
        # A built model is off the tape (local learning): the operator's
        # weights are put on a tape of this test's.
        operator.requires_grad_(True)

        def one_split(top, features=None):
            # A tensor-only fixed policy exercises the real shared inverse.
            # Root expands once; its smaller children are emitted.
            scores = top.new_full((top.shape[0], language._generate_choices), -1000.)
            scores[:, -1] = 0.
            scores[:, index] = (top-.5).norm(dim=-1) - threshold
            return scores

        monkeypatch.setattr(language, "inverse_scores", one_split)
        held = _given_idea(held, state)
        construction = standalone_answer(model, understanding, held, bank)
        assert (construction.concepts.abs().amax(-1) > 0).sum(-1).tolist() == [2, 2]
        loss = construction.percepts.sum()
        parameters = tuple(operator.parameters())
        assert parameters
        gradients = torch.autograd.grad(loss, (state, *parameters), allow_unused=True, retain_graph=True)
        assert gradients[0] is not None, 'the common decoder retains the answer amplitude'
        assert any(g is not None and bool(g.abs().any()) for g in gradients[1:])
    finally:
        model.End()
        model.symbolSpace.soft_reset()
        torch._dynamo.reset()


@pytest.mark.slow
def test_what_reconstructs_then_resolves_then_realizes(tmp_path, monkeypatch):
    from test_meronomy_ladder import _build_ladder_variant
    import util

    monkeypatch.setattr(util, "TheCompileBackend", "eager")
    model = _build_ladder_variant(tmp_path, "prepared_phase_order", [
        ("<training>", "<training><teacherReconstruction>true</teacherReconstruction>"
         "<reconstructInLoop>true</reconstructInLoop>"
         "<reconstructionPlacement>compiled</reconstructionPlacement>")])
    model._tensor_peer_while_eager = True
    model._chart_compose_per_word = lambda: None
    model.eval()
    events = []
    reconstruct = model._sentence_path_cost
    resolve = model._resolve_answer
    realize = model.reverseOutput
    prepared = []

    def reconstruction(*args, **kwargs):
        cost, rebuilt, observation = reconstruct(*args, **kwargs)
        assert rebuilt is not None
        events.append("reconstruct")
        return cost, rebuilt, observation

    def prepare(understanding, questions, **kwargs):
        # The single path resolves its closed thoughts in place. _answer_batch()
        # then consumes that construction without a second resolution.
        assert events == ["reconstruct"]
        assert kwargs["selected_thoughts"] is not None
        result = resolve(understanding, questions, **kwargs)
        prepared.append(result)
        events.append("resolve")
        return result

    def generate(understanding, derivation, **kwargs):
        if events[-1] == "resolve":
            assert derivation is prepared[0]
        else:
            # The retained output is detached at the sentence boundary.
            assert derivation is model._last_answer_construction.derivation
            torch.testing.assert_close(derivation.conceptual_answer,
                                       prepared[0].conceptual_answer, rtol=0, atol=0)
        events.append("generate")
        return realize(understanding, derivation, **kwargs)

    monkeypatch.setattr(model, "_sentence_path_cost", reconstruction)
    monkeypatch.setattr(model, "_resolve_answer", prepare)
    monkeypatch.setattr(model, "reverseOutput", generate)
    try:
        # MTM nominates a form on recurrence (sigma-pi §21, rule 20).
        from nomination_fixtures import nominated_sentences; nominated_sentences(model, ["1 plus 2", "3 plus 4"])
        with torch.no_grad():
            questions = (What.supervised(0), What.supervised(1))
            model._answer_batch(questions, model.inputSpace.prepInput(["1 plus 2", "3 plus 4"]))
            construction = model._last_answer_construction
            model.reverseOutput(model._last_understanding, construction.derivation)
        assert events == ["reconstruct", "resolve", "generate", "generate"]
    finally:
        model.End()
        model.symbolSpace.soft_reset()
        torch._dynamo.reset()
