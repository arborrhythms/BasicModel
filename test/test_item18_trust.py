"""The signed trust's actual ingestion, serving and proof writers (§17)."""
from dataclasses import replace
import math

import pytest
import torch

# The readings of one pass of the lesson of the tests' word (about 6 s on
# CPU), and the passes read before the lesson is said to have failed.
LESSON_READINGS = 32
LESSON_PASSES = 8


def _reads_and_closes(model, word):
    """One reading of ``word`` out of training: whether the look found it
    and the sentence closed on a tree (no row is silent)."""
    from What import What
    data = model.inputSpace.data
    supervised = data.has_supervised_outputs
    try:
        with torch.no_grad(), data.runtime_batch([word]):
            data.has_supervised_outputs = False
            source = model.inputSpace.prepInput([word])
            model.runBatch(train=False, batchSize=1, split='runtime',
                           questions=(What.present(0, split='runtime'),),
                           batch_override=(source, torch.empty(1, 0, device=source.device)))
        return not bool(model._sentence_silence.any())
    finally:
        data.has_supervised_outputs = supervised
        model.End()
        model.dispatch_per_row_reset([True])


@pytest.fixture
def truth_model(eager_reading, monkeypatch, request):
    from test_ltm_consolidation import _make_model, _SERIAL_CONFIG, CONTROLLED_READING
    from taught_cut import present
    # Reserve the full lesson, including both evidence lanes, plus the probe rows.
    model = _make_model(_SERIAL_CONFIG, identified_input=False,
                        ltm_capacity=2 * LESSON_PASSES * LESSON_READINGS + 64,
                        serial_rules=getattr(request, 'param', CONTROLLED_READING))
    model._ltm_provisioned = True
    model._fixture_read_pairs = []
    store = model.symbolSpace.ltm_store
    # A model is taught before it is tested: the lesson reads the word these
    # tests use, in training, until out of training its look finds the word
    # and the sentence closes. Its episodes stay in LTM (concepts it formed
    # read them); the tests count the rows written after them.
    # The subject is trust, not the reading: the look reads in the text's
    # order and each push is supplied (the loop forces none).
    from reading_fixtures import SourceOrder, push_where_offered
    model._attention_supplied_reading = SourceOrder()
    push_where_offered(model, monkeypatch)
    optimizer = model.getOptimizer(lr=1e-3)
    for _ in range(LESSON_PASSES):
        present(model, ['hello'] * LESSON_READINGS, optimizer)
        if _reads_and_closes(model, 'hello'):
            break
    else:
        raise AssertionError(f"the lesson did not teach 'hello' in {LESSON_PASSES} passes: "
                             "out of training its look finds no word or its sentence is silent")
    model._lesson_rows = len(store)
    from reading_fixtures import wrap_ltm_method
    def recording(write, target):
        def record_read(clause, **kwargs):
            if target.__dict__.get('_clause_assertion') is not None:
                model._fixture_read_pairs.append(tuple(clause.evidence))
            return write(clause, **kwargs)
        return record_read
    wrap_ltm_method(store, 'write_clause', recording, monkeypatch)
    try:
        yield model
    finally:
        model.End()
        model.symbolSpace.soft_reset()


@pytest.mark.parametrize('model_trust', (0., .25, 1.))
@pytest.mark.parametrize('writer', ('store_truths', 'provision_ltm'))
def test_50_source_weights_the_parsed_evidence_independently_of_model_trust(truth_model, monkeypatch, model_trust, writer):
    from util import TheXMLConfig
    model = truth_model
    model.trust = model_trust
    model._concept_owner()._trust = model_trust
    store = model.symbolSpace.ltm_store
    identified_reading(model, monkeypatch, pair=(.8, .2))
    values = (.3, -.6, 1.)
    if writer == 'store_truths':
        model.store_truths([dict(content='hello', trust=value) for value in values])
    else:
        get = TheXMLConfig.get
        monkeypatch.setattr(TheXMLConfig, 'get', lambda key, *args, **kwargs:
            dict(truth=[dict(text='hello', trust=value) for value in values])
            if key == 'architecture.truthSet' else get(key, *args, **kwargs))
        assert model.provision_ltm() == len(values)
    lesson = model._lesson_rows
    # The LTM occurrence stores the signed measurement of its two weighted lanes.
    assert model._fixture_read_pairs == [(.8, .2)] * len(values)
    expected = [weight * (.8 - .2) / (1 - (.8 * weight) * (.2 * weight)) for weight in values]
    assert len(store) == lesson + len(expected)
    assert [store.row(index)['trust'] for index in range(lesson, len(store))] == pytest.approx(expected)
    assert all(bool(store.episodic_values[index].any()) for index in range(lesson, len(store)))


def identified_reading(model, monkeypatch, *, pair=(.8, 0.), exact=False):
    """Control perception at admission, leaving source authority to the real writer."""
    store = model.symbolSpace.ltm_store

    if exact:
        from Extension import ConceptSet, Node
        from EpisodicMemory import tree_entry
        owner = model._concept_owner()
        ids = store.episodic_concepts.new_tensor(owner.word_concepts('hello')[:2])
        assert len(ids) == 2
        field = ConceptSet(ids, store.episodic_values.new_tensor([[1., 0.]] * len(ids)))
        episode = tree_entry(store, (Node(field),))

    def identify(write, _target):
        def identified(clause, **kwargs):
            if exact:
                kwargs['episode'] = episode
            kwargs['evidence'] = pair
            return write(replace(clause, evidence=pair), **kwargs)
        return identified

    from reading_fixtures import wrap_ltm_method
    wrap_ltm_method(store, 'write_clause', identify, monkeypatch)
    if exact:
        return field


def test_52_resubmission_appends_without_changing_trust_or_summing_existence(truth_model, monkeypatch):
    from ExtendedRecall import matches, existence
    from Extension import Node
    model = truth_model
    store = model.symbolSpace.ltm_store
    cue = (Node(identified_reading(model, monkeypatch, exact=True)),)
    entries = [dict(content='hello', trust=.3)]
    model.store_truths(entries)
    before = store.trust[:len(store)].clone()
    lesson = model._lesson_rows
    found = matches(store, cue, start=lesson)
    first = existence(store, found)[0]
    (score, against), = found.values.tolist()
    assert score == pytest.approx(1., abs=2 ** -10) and against < score
    trust = .3 * model._fixture_read_pairs[-1][0]
    assert tuple(first) == pytest.approx((trust * score, trust * against))
    model.store_truths(entries)
    assert len(store) - lesson == 2 * (len(before) - lesson)
    torch.testing.assert_close(store.trust[:len(before)], before, rtol=0, atol=0)
    torch.testing.assert_close(existence(store, matches(store, cue, start=lesson))[0], first)
    assert all(not hasattr(store, name) for name in
        ('set_trust', 'set_evidence', 'clear_origin', 'withdraw_origin'))


@pytest.mark.parametrize('a,b', ((.8, .6), (.4, .9)))
def test_53_infer_writes_the_minimum_of_its_addressed_premises(a, b):
    from test_thought_infer import setup, operands, invoke
    from ThoughtReferences import evidence_pair
    from ThoughtStream import write
    model, registry, store, refs = setup()
    premise, rule, rule_row = operands(model, registry, store, refs,
        premise_pair=(a, 0.), rule_pair=(b, 0.))
    result = invoke(model, registry, registry.form('infer', premise, rule))
    assert result.evidence['derivation']['match_support_true'] == 1
    assert evidence_pair(result.evidence['meaning']) == pytest.approx((min(a, b), 0.))
    before = len(store)
    written = write(model, result.evidence['meaning'], row=0)
    assert written == before and len(store) == before + 1
    assert store.row(written)['trust'] == pytest.approx(min(a, b))


def test_53_a_kept_both_lane_thought_writes_two_signed_occurrences():
    from test_thought_infer import setup, idea
    from ThoughtStream import write
    model, registry, store, refs = setup()
    meaning = idea(registry, refs[0], (.7, .3))
    before = len(store)
    write(model, meaning, row=0)
    assert len(store) == before + 2
    assert store.trust[before:len(store)].tolist() == pytest.approx([.7, -.3])
    assert store.row_name(before) < store.row_name(before+1)
    assert store.referent_of(before) == store.referent_of(before+1) == refs[0]


def test_54_truth_view_reads_nonzero_trust_and_reports_without_saved_sources(truth_model, monkeypatch):
    model = truth_model
    identified_reading(model, monkeypatch)
    store, truth = model.symbolSpace.ltm_store, model.symbolSpace.truth_layer
    model.store_truths([dict(content='hello', trust=.8), dict(content='hello', trust=-.6)])
    retained = store.trust[:len(store)].clone()
    conversation = len(store)
    model.infer('hello')
    assert len(store) > conversation and not store.trust[conversation:len(store)].any()
    truth.sync_from_ltm()
    selected = store.trust[:len(store)].ne(0).nonzero().flatten().tolist()[-truth.max_truths:]
    assert truth._sources == [store.occurrence_of(row) for row in selected]
    first, second = model._fixture_read_pairs
    assert truth._trusts == pytest.approx(store.trust[selected].tolist())
    assert store.trust[conversation-2:conversation].tolist() == pytest.approx([.8 * first[0], -.6 * second[0]])
    score, contradictions = truth.consistency(return_report=True)
    assert contradictions and float(score) < 1
    assert truth.suggest_clarifications()
    assert all('origin' not in store.row(row) and 'text' not in store.row(row) for row in selected)
    torch.testing.assert_close(store.trust[:conversation], retained, rtol=0, atol=0)


def test_55_served_truths_forget_nothing_and_sleep_brings_the_store_down(truth_model, monkeypatch):
    from Forgetting import ForgettingConfig
    model = truth_model
    store = model.symbolSpace.ltm_store
    identified_reading(model, monkeypatch)
    config = ForgettingConfig.from_xml()
    count = math.ceil(config.high_water * store.capacity) - len(store)
    for _ in range(count):
        store.append_idea(torch.zeros(store.nDim), trust=0.)
    before, held = int(store.forget_passes), len(store)
    model.store_truths([dict(content='hello', trust=.3)])
    # A served write forgets nothing, whatever the pressure.
    assert int(store.forget_passes) == before and len(store) > held
    trust = store.row(len(store)-1)['trust']
    assert trust == pytest.approx(.3 * model._fixture_read_pairs[-1][0])
    model.sleep()
    assert int(store.forget_passes) == before + 1
    assert len(store) <= math.floor(config.low_water * store.capacity)
    # The oldest go first: the truth, written last, is kept.
    assert store.row(len(store)-1)['trust'] == pytest.approx(trust)


def _training_keeps_a_clause_by_remember(model, monkeypatch, row, closed):
    """The training leg of test_51. A remembered clause is kept as a tree of
    named rows (``write_wff``), its episodic entry empty: it is found by its
    point and read through its operands, not by an extension's concepts."""
    from EpisodicMemory import recall
    from Queries import ThoughtLTMCapability, QueryWorkBudget
    from RecalledTrees import CONCEPT, LEFT, OPERATOR, RIGHT
    from What import What
    from reading_fixtures import remember_at_close, take_binary_rules, wrap_ltm_method
    owner, store = model._concept_owner(), model.symbolSpace.ltm_store
    trees = []

    def observe(write, _target):
        def observed(clauses, **kwargs):
            written = write(clauses, **kwargs)
            if written is not None:
                trees.append((clauses, written['roots']))
            return written
        return observed
    wrap_ltm_method(store, 'write_wff', observe, monkeypatch)

    def train():
        with model._runtime_batch(['hello hello']):
            inputs = model.inputSpace.prepInput(list(model.environment.data.train_input))
            model.runBatch(train=True, optimizer=model.getOptimizer(lr=.001), batchSize=1,
                split='runtime', batch_override=(inputs, torch.empty(1, 0)), source_rows=[0],
                questions=(What.present(0, split='runtime'),))

    # The clause closes, and by itself a training close stores nothing.
    with monkeypatch.context() as patch:
        take_binary_rules(model, patch, operation='conjunction')
        train()
    assert not bool(model._sentence_silence.any())
    assert len(store) == row and not trees and not closed
    taken = remember_at_close(model, monkeypatch)
    take_binary_rules(model, monkeypatch, operation='conjunction')
    train()
    assert taken == [1] and not closed
    ((clause,), (index,)), = trees
    root = int(clause['root'])
    pair = tuple(clause['truth'][root].clamp(0., 1.).tolist())
    # The owner's trust in its source is 1, so the clause keeps its own evidence.
    assert pair[0] > 0 and store.row(index)['trust'] == pytest.approx(pair[0])
    # ``conjunction`` is the only binary rule on this menu: the one node over
    # two operands is the reading's.
    record = store.tree_links[index].tolist()
    assert record[OPERATOR] == int(clause['operator'][root]) >= 0
    operands = [store.index_of_row(record[place]) for place in (LEFT, RIGHT)]
    assert None not in operands and operands[0] != operands[1]
    # Each names the concept its own occurrence was read as: the word has
    # more than one, and its two occurrences can be read as different ones.
    seats = [int(clause['rows'][child]) for child in clause['children'][root].tolist()]
    assert min(seats) >= 0
    assert [int(store.tree_links[at, CONCEPT]) for at in operands] == [int(owner.concept_id_at_row(seat)) for seat in seats]
    # The clause answers its address with that certainty, the evidence
    # against it kept as the next row of the same syntax.
    reader = ThoughtLTMCapability(store=lambda: store, equal=lambda a,b: 0., tau_id=.5)
    occurrence = store.occurrence_of(index)
    found = reader.end_evidence(occurrence, max_records=8, work=QueryWorkBudget(128))
    assert (found['support_true'], found['support_false']) == (pytest.approx(pair[0]), 0.)
    assert pair[1] > 0 and store.row(index + 1)['trust'] == pytest.approx(-pair[1])
    assert store.tree_links[index + 1].tolist() == record
    # Its own point recalls it.
    frame, = recall(store, store.slots[index].clone(), max_records=1)['value']
    assert frame['index'] in (index, index + 1)


@pytest.mark.usefixtures('taught_models')
@pytest.mark.parametrize(('conversation', 'truth_model'),
    [(conversation, 'look enqueue symbolize interpret conjunction remember') for conversation in (False, True)],
    indirect=['truth_model'], ids=['False', 'True'])
def test_51_training_and_serving_keep_the_same_open_answer_and_different_authority(truth_model, monkeypatch, conversation):
    """Serving keeps each completed clause without authority. Training keeps
    a clause by ``remember`` alone (24b7ef65c8): the same reading writes
    nothing without it, and with it stores the clause at its certainty."""
    from Queries import ThoughtLTMCapability, QueryWorkBudget
    from ThoughtReferences import with_slots
    from What import What
    from reading_fixtures import take_binary_rules
    model = truth_model
    owner, store = model._concept_owner(), model.symbolSpace.ltm_store
    owner._trust = 1.
    # The lesson supplied vocabulary. Only the subsequent assertion should
    # witness this question, so isolate its evidence from the lesson's rows.
    monkeypatch.setattr(store, 'ltm_window', 1)
    # Read both occurrences whole: once the lesson's reconstruction is right,
    # training omission would hide one of the two words.
    monkeypatch.setattr(model.omission, 'target', 1)
    # The serial fixture normally excludes conjunction. Name it on the loop's
    # menu so the two occurrences are intersected on either training path.
    closed = []
    from reading_fixtures import wrap_ltm_method
    def observe(write, _target):
        def observed(clause, **kwargs):
            closed.append(clause)
            return write(clause, **kwargs)
        return observed
    wrap_ltm_method(store, 'write_clause', observe, monkeypatch)
    expected = identified_reading(model, monkeypatch, exact=True)
    row = model._lesson_rows
    if not conversation:
        _training_keeps_a_clause_by_remember(model, monkeypatch, row, closed)
        return
    take_binary_rules(model, monkeypatch, operation='conjunction')
    model.infer('hello hello')
    assert len(store) == row + 1 and len(closed) == 1
    clause = closed[0]
    root, = clause.meaning.extension
    assert root.context.name == 'conjunction' and len(root.children) == 2
    certainty = max(clause.evidence)
    assert certainty > 0
    assert store.row(row)['trust'] == 0.
    reader = ThoughtLTMCapability(store=lambda: store, equal=lambda a,b: 0., tau_id=.5)
    # Ask about the identified concepts.
    children = tuple(replace(child, field=expected) for child in root.children)
    root = replace(root, children=children, field=root.operator.compose_extend(
        *(child.field for child in children), context=root.context))
    cue = replace(clause.meaning, extension=(root,))
    complete = reader.best_match(cue, max_records=8, work=QueryWorkBudget(128))
    assert (complete['support_true'], complete['support_false']) == (0., 0.)
    from test_item18_extend import open_node
    hole = open_node(root.children[1])
    children = (root.children[0], hole)
    requested = replace(root, children=children, field=root.operator.compose_extend(
        *(child.field for child in children), context=root.context))
    question = with_slots(replace(clause.meaning, extension=(requested,)),
                          (('referent', 2),), pair=(0., 0.))
    # Recall brings the matched row into STM; System 1 produces no operand.
    # The question is on top of STM's stack, and is the query's key
    # (sigma-pi §21, rule 60); the row is pushed above it.
    assert not store.meaning_of(row).extension
    from ThoughtChunks import put
    owner.stm.clear()
    # This question specifies content alone, without a spatial or temporal cue.
    monkeypatch.setattr('EpisodicMemory.stm_address', lambda stm, row: {})
    put(owner.stm, question, row=0)
    opened = reader.recall(question, max_records=8, work=QueryWorkBudget(128))
    assert opened['value'] is None and opened['pushed'], opened
    from ThoughtChunks import read
    chunk = read(owner.stm, tuple(store.entry_time(row).tolist()), 0)
    actual = chunk.extension[0].field
    torch.testing.assert_close(actual.aligned(expected.ids), expected.values)
    assert int(actual.values.any(-1).sum()) > 1
    assert opened['witnesses'] == (store.occurrence_of(row),)
    assert dict(chunk.bindings)['_evidence_pair'] == (0., 0.)
