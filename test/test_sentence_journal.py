"""Numerical compose records live for one open sentence, at global trace addresses."""
from types import SimpleNamespace

import pytest
import torch

from Models import BasicModel


def test_no_numerical_frames_without_a_sentence_closing_reader(tmp_path):
    from test_reverse_traversal import _traversal_model, _run
    model = _traversal_model(tmp_path)
    try:
        # Disable the consumer during the run. _run's normal boundary
        # enables it inside the context and clears it on exit.
        with model._sentence_run():
            model._sentence_ends = False
            model._sentence_reconstruction = False
            _run(model, ['1 plus 2', '3 plus 4'])
        trace = model._reconstruction_stack()
        assert not getattr(model, '_sentence_ends', False)
        assert trace._choice_mask.any(), 'the probe must perform an operation'
        assert not trace._choice_values.any(), 'no closing consumes these frames'
        assert (trace._choice_refs == -1).all()
        assert not trace._choice_ref_relations.any()
    finally:
        model.End()
        model.symbolSpace.soft_reset()


def test_program_reads_the_journal_by_its_column_and_keeps_value_gradients():
    width = 16
    frames = torch.arange(width * 12, dtype=torch.float32).reshape(1, width, 12).requires_grad_()
    refs = torch.arange(width * 2).reshape(1, width, 2)
    relations = refs.remainder(2).bool()
    trace = SimpleNamespace(_choice_values=frames, _choice_refs=refs,
        _choice_ref_relations=relations)
    clock_reads = []
    model = SimpleNamespace(_reconstruction_stack=lambda: trace,
        inputSpace=SimpleNamespace(), symbolSpace=SimpleNamespace(ltm_store=SimpleNamespace(names_issued=torch.tensor(7))),
        languageSpace=SimpleNamespace(_compose_binary_rules=(SimpleNamespace(method_name='sum'),)),
        conceptualSpace=SimpleNamespace(stm=SimpleNamespace(
            strata=SimpleNamespace(capture=lambda *args, after: clock_reads.append(after)))))
    program = (torch.tensor([[2, 3]]),
        torch.tensor([[[0, -1, 0], [0, -1, 1], [1, 0, -1]]]),
        torch.tensor([[0, 1, 1]]), torch.tensor([[-1, -1, 12]]))
    entry, = BasicModel._program_entries(model, program, torch.zeros(1, 4, 4),
        torch.arange(4)[None], torch.arange(4)[None], torch.ones(1, 4), torch.zeros(1, 3, 4))
    torch.testing.assert_close(entry.operation_values[-1], frames[0, 12].reshape(3, 4), rtol=0, atol=0)
    assert entry.operation_refs[-1].tolist() == refs[0, 12].tolist()
    assert entry.operation_relations[-1].tolist() == relations[0, 12].tolist()
    # Numerical readings of a concluded field must retain this route. There
    # is no new detach at either the bank or the program boundary.
    entry.operation_values[-1].sum().backward()
    expected = torch.zeros_like(frames)
    expected[0, 12] = 1
    torch.testing.assert_close(frames.grad, expected, rtol=0, atol=0)
    assert clock_reads == [7]


@pytest.mark.usefixtures('serial_loop')
def test_word_and_closing_leave_inactive_rows_unchanged(tmp_path, monkeypatch):
    from test_meronomy_ladder import _build_ladder_variant
    import util
    monkeypatch.setattr(util, 'TheCompileBackend', 'none')
    model = _build_ladder_variant(tmp_path, 'row_isolation', [
        ('<architecture>', '<architecture><composeTemperature>0.2</composeTemperature>'),
        ('<occurrenceCapacity>8</occurrenceCapacity>', '<occurrenceCapacity>16</occurrenceCapacity>')])
    model._tensor_peer_while_eager = True
    model._chart_compose_per_word = lambda: None
    model._install_unit_span_fn()
    from reading_fixtures import read_in_source_order, take_offered_rules
    read_in_source_order(model, monkeypatch)
    # The loop takes the rounds (item 1.4, step 4 iii): each is supplied.
    take_offered_rules(model, monkeypatch)
    chooser = model.languageSpace._tree_layer(2).chooser
    score_unary = chooser.score_unary
    def prefer_unary(*args, **kwargs):
        stop, unary = score_unary(*args, **kwargs)
        return stop, torch.full_like(unary, 1e6)
    monkeypatch.setattr(chooser, 'score_unary', prefer_unary)
    allowed = None
    operations, stray, changed, inactive_words = [], [], [], []
    choose = model.languageSpace.choose_operation
    def observe_choice(state, gate, **kwargs):
        result = choose(state, gate, **kwargs)
        if kwargs.get('legality'):
            return result
        choice = result[0] if isinstance(result, tuple) else result
        operations.append(int(choice.applied.sum()))
        if allowed is not None:
            stray.append(int((choice.applied & ~allowed).sum()))
        return result
    monkeypatch.setattr(model.languageSpace, 'choose_operation', observe_choice)
    run = model._run_sentence_word_bricks
    def observe_words(*args, **kwargs):
        compose = args[-1]
        def observe(payload, index, live, lang, stm, *, at_close=None, **kwargs):
            nonlocal allowed
            if kwargs.get('legal'):
                # A reading of what the round could take changes nothing.
                return compose(payload, index, live, lang, stm, at_close=at_close, **kwargs)
            allowed = payload[7].reshape(-1).bool()
            inactive = ~allowed
            inactive_words.append(int(inactive.sum()))
            before = tuple(v.clone() for v in (*lang, *stm))
            result = compose(payload, index, live, lang, stm, at_close=at_close, **kwargs)
            for field, (old, new) in enumerate(zip(before, (*result[0], *result[1]))):
                if not torch.equal(old[inactive], new[inactive]):
                    changed.append((model._open_sentence_slot, int(index), field))
            return result
        return run(*args[:-1], observe, **kwargs)
    monkeypatch.setattr(model, '_run_sentence_word_bricks', observe_words)
    try:
        raw = model.inputSpace.prepInput(['2 plus 3', ''])
        with torch.no_grad():
            model(raw)
        assert sum(inactive_words) > 0
        assert sum(operations) > 0
        assert not any(stray), f'operations outside the open sentence: {stray}; changed={changed}'
        assert changed == [], f'inactive row state changed: {changed}'
    finally:
        model.End()
        model.symbolSpace.soft_reset()
        torch._dynamo.reset()


def test_deep_meaning_projection_accepts_configured_sentences():
    from Language import LanguageSpace
    words = 1200
    rows = [(0, -1, 0)]
    for word in range(1, words):
        rows.extend(((0, -1, word), (1, 0, -1)))
    entry = SimpleNamespace(actions=torch.tensor(rows), leaves=torch.ones(words, 2),
                            concept_ids=torch.arange(1, words+1))
    owner = SimpleNamespace(_compose_binary_rules=[SimpleNamespace(method_name='sum')],
                            _compose_unary_rules=[])
    registry = SimpleNamespace(form=lambda *a, **k: None)
    # A sum-only selected program makes no grammatical claim. Recovery is
    # bounded, but projecting its structure must accept the configured length.
    assert LanguageSpace.program_meaning(owner, entry, registry) is None


def test_program_keeps_the_identity_leaf_stamp_before_reference_resolution():
    from chunk_fixtures import Walk,choice
    from Memory import MediumTermMemory
    walk=Walk((SimpleNamespace(method_name='sum',head_role=0),),())
    state=walk.empty(torch.ones(1,4),3)
    state=walk.shift(state,torch.ones(1,4),word=101,index=0,order=1)
    state=walk.shift(state,torch.ones(1,4),word=102,index=1,order=2)
    state=walk.apply(state,choice(torch.ones(1,4),head=0,order=2),torch.ones(1,2,4),2)
    trace=SimpleNamespace(_choice_values=state[3],_chunk_state=state[0],
        _chunk_scope=state[1],_choice_transactions=state[2])
    observed=[]
    def resolve(owner,rows,ids,actions,*,leaf_orders,admit):
        observed.append(leaf_orders.clone())
        return ids.clone(),torch.full_like(ids,-1)
    from Layers import ConceptAllocator
    allocator = ConceptAllocator(layer_sizer=lambda order: (17, 16, None, None))
    inventory = allocator.layer(0)
    for cid in (101, 102):
        allocator.concepts[cid] = None
        inventory.assign_row(('concept', cid), base=10)
    owner = SimpleNamespace(mtm=MediumTermMemory(n_vectors=512), _concept_allocator=allocator,
                            _concept_row_of=lambda cid: inventory.row_of(('concept', cid)))
    clock_reads = []
    model=SimpleNamespace(_reconstruction_stack=lambda:trace,inputSpace=SimpleNamespace(),
        symbolSpace=SimpleNamespace(ltm_store=SimpleNamespace(names_issued=torch.tensor(7)),
                                    _word_reference_orders=torch.tensor([[0,2]])),
        languageSpace=SimpleNamespace(resolve_lexical_references=resolve,
            _compose_binary_rules=(SimpleNamespace(method_name='sum'),)),
        _concept_owner=lambda: owner,
        conceptualSpace=SimpleNamespace(stm=SimpleNamespace(
            strata=SimpleNamespace(capture=lambda *args, after: clock_reads.append(after)))))
    program=(torch.tensor([[0,1]]),torch.tensor([[[0,-1,0],[0,-1,1],[1,0,-1]]]),
             torch.tensor([[0,0,0]]),torch.tensor([[0,1,2]]))
    entry,=BasicModel._program_entries(model,program,torch.zeros(1,2,4),
        torch.tensor([[10,11]]),torch.tensor([[10,11]]),torch.ones(1,2),
        torch.zeros(1,3,4),concept_ids=torch.tensor([[101,102]]))
    assert entry.leaf_orders.tolist()==[1,2]
    assert observed[0].tolist()==[1,2]
    assert entry.identity_leaves.tolist()==[1,0]
    assert entry.identity_ids.tolist()==[512]
    assert entry.concept_ids.tolist()==[101,102]
    assert model.symbolSpace._word_reference_orders.tolist()==[[0,2]]
    assert clock_reads == [7]



@pytest.mark.usefixtures('serial_loop')
def test_identity_admission_uses_the_deposited_word_order(tmp_path, monkeypatch, eager_reading):
    from Memory import ShortTermMemory
    import ChunkJournal
    from Memory import STMChunks
    from test_compiled_word_chunk import _tiny_canonical_model
    from What import What
    model = _tiny_canonical_model(tmp_path, monkeypatch, word_buckets='8',
        concept_rows=128, input_width=16, batch_size=1, chooser_depth=1,
        training_overrides={'reconstructionPlacement': 'eager'},
        architecture_overrides={'answerSynthesis': False})
    model._tensor_peer_while_eager = True
    from reading_fixtures import read_in_source_order
    read_in_source_order(model, monkeypatch)
    model._chart_compose_per_word = lambda: None
    deposit, push = ShortTermMemory.functional_push_step_masked, ChunkJournal.push
    expected, observed = [], []
    def deposited(*args, **kwargs):
        result = deposit(*args, **kwargs)
        expected.append(STMChunks.stack_view(result)[2][:, 0].clone())
        return result
    def opening(state, scope, active, **kwargs):
        if active.any():
            torch.testing.assert_close(STMChunks.stack_view(state)[2][:,0][active], expected[-1][active], rtol=0, atol=0)
            observed.append(True)
        return push(state, scope, active, **kwargs)
    monkeypatch.setattr(ShortTermMemory, 'functional_push_step_masked', staticmethod(deposited))
    monkeypatch.setattr(ChunkJournal, 'push', opening)
    try:
        # MTM nominates a form on recurrence (sigma-pi §21, rule 20).
        from nomination_fixtures import nominated_sentences; nominated_sentences(model, ['a b'])
        raw = model.inputSpace.prepInput(['a b'])
        model.runBatch(train=False, batchSize=1, split='validation',
            batch_override=(raw, torch.empty(1, 0)), questions=(What.present(0, split='validation'),))
        assert observed
    finally:
        model.End()


def test_unresolved_typed_admission_keeps_the_scored_source_reference():
    from Language import LanguageSpace
    rule = SimpleNamespace(method_name='kind', head_role=1, determiner_mode='kind',
        reference_roles=('argin1',), reference_modes=())
    language = SimpleNamespace(_compose_binary_rules=(), _compose_unary_rules=(rule,))
    owner = SimpleNamespace(resolve_word_concept=lambda *a, **k: None,
        word_surface_for_row=lambda row: 'pending-form', word_concepts=lambda surface: (101,),
        _concept_source_order=lambda identity: 0,
        definitions=SimpleNamespace(word=lambda **kwargs: 101),
        interpret=SimpleNamespace(forward=lambda *a, **k: None))
    arguments = (owner, torch.tensor([10]), torch.tensor([101]),
                 torch.tensor([[0, -1, 0], [2, 0, 0]]))
    results = [LanguageSpace.resolve_lexical_references(language, *arguments,
        leaf_orders=torch.tensor([2]), admit=admit) for admit in (False, True)]
    assert results[0][0].tolist() == results[1][0].tolist() == [101]
    assert results[0][1].tolist() == results[1][1].tolist() == [2]


def test_ambiguous_typed_reading_is_open_in_preview_and_admission():
    from Language import LanguageSpace
    rule = SimpleNamespace(method_name='kind', head_role=1, determiner_mode='kind',
        reference_roles=('argin1',), reference_modes=())
    language = SimpleNamespace(_compose_binary_rules=(), _compose_unary_rules=(rule,))
    owner = SimpleNamespace(resolve_word_concept=lambda *a, **k: None,
        word_surface_for_row=lambda row: 'pending-form', word_concepts=lambda surface: (201, 202),
        _concept_source_order=lambda identity: 2,
        definitions=SimpleNamespace(word=lambda **kwargs: 101),
        interpret=SimpleNamespace(forward=lambda *a, **k: None))
    arguments = (owner, torch.tensor([10]), torch.tensor([101]),
                 torch.tensor([[0, -1, 0], [2, 0, 0]]))
    results = [LanguageSpace.resolve_lexical_references(language, *arguments,
        leaf_orders=torch.tensor([2]), admit=admit) for admit in (False, True)]
    assert results[0][0].tolist() == results[1][0].tolist() == [-1]
    assert results[0][1].tolist() == results[1][1].tolist() == [2]


def test_incomplete_stream_keeps_a_scoring_journal_but_cannot_admit_a_reading():
    from types import MethodType
    B, W, D = 2, 1, 4
    rows = torch.tensor([[2], [3]])
    words = torch.ones(B, W, D)
    recorded = []
    def resolve(owner, words, ids, actions, *, leaf_orders, admit):
        recorded.append((ids.tolist(), admit))
        return ids, torch.zeros_like(ids)
    inp = SimpleNamespace(_word_active_mask=torch.ones(B, W, dtype=torch.bool))
    trace = SimpleNamespace()
    program = (torch.zeros(B, W, dtype=torch.long), torch.tensor([[[0, -1, 0]]] * B),
               torch.zeros(B, W, dtype=torch.long), torch.full((B, W), -1))
    clock_reads = []
    # The capture reads the chooser's parse program (42ce85fcf3), which has
    # the positions, actions, targets and columns the derivation's had.
    host = SimpleNamespace(_open_sentence_slot=0, _tensor_pushed_ideas=words,
        _concept_owner=lambda: SimpleNamespace(mtm=SimpleNamespace(entries={})),
        inputSpace=inp, symbolSpace=SimpleNamespace(ltm_store=SimpleNamespace(names_issued=torch.tensor(7))),
        languageSpace=SimpleNamespace(resolve_lexical_references=resolve),
        _word_symbol_rows=lambda: rows, _word_symbol_concept_ids=lambda: rows,
        _answer_leaf_slab=lambda _: words, _word_lexical_forms=lambda *args: [(), ()],
        _parse_program=lambda _: program, _reconstruction_stack=lambda: trace,
        _tensor_sentence_roots_live=torch.ones(B, 1, 3 * D), _tensor_sentence_roots_depth=torch.tensor([[1], [-1]]),
        conceptualSpace=SimpleNamespace(stm=SimpleNamespace(
            strata=SimpleNamespace(capture=lambda *args, after: clock_reads.append(after)))))
    host._program_entries = MethodType(BasicModel._program_entries, host)
    _, scored = BasicModel._capture_reading_programs(host, sentence_slot=0, admit=False)
    assert all(entry is not None for entry in scored[0])
    _, committed = BasicModel._capture_reading_programs(host, sentence_slot=0, admit=True)
    assert committed[0][0] is not None and committed[0][1] is None
    assert sum(admit for _, admit in recorded) == 1
    assert clock_reads == [7, 7, 7]

    # In normal admission only the winning stream has a lexical request.
    # Its already captured parse owns the sole action index and trial tree.
    from Models import _admit_reading
    recorded.clear()
    selected = _admit_reading(host, scored[0][0])
    assert _admit_reading(host, None) is None
    assert selected.action_index is scored[0][0].action_index
    assert torch.equal(selected.reference_ids, committed[0][0].reference_ids)
    assert recorded == [([2], True)]
    assert clock_reads == [7, 7, 7]
