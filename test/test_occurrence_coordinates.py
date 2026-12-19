from basic_fixtures import feature as basic_feature
from functools import wraps

import pytest

import torch


def test_reset_clears_only_the_selected_fields_time_band(tmp_path):
    from test_grounded_xor import grounded_model
    model, _ = grounded_model(tmp_path)
    cs = model._concept_owner()
    basic_feature(cs, 0, 'ps', 7, size=1.0)
    spans = torch.tensor([[[0, 1]], [[0, 1]]])
    cs.cs_read_memberships((torch.tensor([[7], [7]]), spans, None,
                           torch.tensor([[65], [65]]), spans), spans)
    before = cs._percept_field.when_band.clone()
    cs._clear_percept_field(batch=0)
    assert cs._percept_field.when_band[0].count_nonzero() == 0
    torch.testing.assert_close(cs._percept_field.when_band[1], before[1])


@pytest.mark.usefixtures('taught_models')
@pytest.mark.usefixtures('eager_reading')
def test_native_program_captures_the_symbol_band_and_one_field_time(tmp_path, monkeypatch):
    from test_packed_reconstruction_parity import build_model
    from What import What
    model = build_model(tmp_path, word_capacity=8)
    # The forms are words, nominated by MTM before this reading.
    from nomination_fixtures import nominated_forms
    nominated_forms(model, ['the cat sat'])
    raw = model.inputSpace.prepInput(['the cat sat'])
    # A reading left with unjoined roots publishes no program.
    from reading_fixtures import capture_readings, take_binary_rules
    take_binary_rules(model, monkeypatch)
    with capture_readings(model) as readings, torch.no_grad():
        model.runBatch(train=False, split='validation', batchSize=1,
            batch_override=(raw, torch.empty(1, 0)),
            questions=(What.present(0, split='validation'),))
    program, = readings[0]
    from architecture import WHERE_WIRES
    assert program.symbol_where.shape == (*program.rows.shape, WHERE_WIRES)
    addresses = model.where_registry.decode(program.symbol_where)
    starts = model.inputSpace._ar_word_part_offsets[0,
        model.inputSpace._ar_grammar_leaf_mask[0], 0]
    expected = model.where_registry.intervals('text', starts)[..., 0]
    # The units arrive strongest first. A word carries its own start; a space
    # has no symbol to carry one.
    words = program.rows >= 0
    torch.testing.assert_close(addresses[words].sort().values, torch.tensor([0, 4, 8]))
    assert set(addresses[words].tolist()) <= set(expected.tolist())
    assert program.symbol_when.shape == (*program.rows.shape, 4)
    torch.testing.assert_close(program.symbol_when[words],
        model.when_encoding.encode(1).expand_as(program.symbol_when[words]))


def test_native_percepts_encode_input_starts_and_share_time(tmp_path):
    from test_packed_reconstruction_parity import build_model
    model = build_model(tmp_path, word_capacity=8)
    parts = model.perceptualSpace
    ids = torch.tensor([[1, 2, 3]])
    offsets = torch.tensor([[0, 8, 16]])
    model._advance_when_time()
    event = parts._radix_part_events(ids, offsets)
    bands = event[..., parts._radix_where_indices]
    torch.testing.assert_close(model.where_registry.decode(bands),
        offsets + model.where_registry.slices['text'][0])
    torch.testing.assert_close(event[..., -4:],
        model.when_encoding.encode(1).expand_as(event[..., -4:]))
    first_time = event[..., -4:].clone()
    model._advance_when_time()
    later = parts._radix_part_events(ids, offsets)
    assert torch.equal(later[..., -4:], first_time)
    torch.testing.assert_close(model.when_encoding.decode_index(later[..., -4:]),
        torch.full_like(ids, 1))


def test_percept_group_keeps_no_member_band_and_one_field_time(tmp_path):
    from test_grounded_xor import grounded_model
    model, _ = grounded_model(tmp_path)
    cs = model._concept_owner()
    basic_feature(cs, 0, 'ps', 7, size=1.0)
    spans = torch.tensor([[[0, 1]]])
    cs.cs_read_memberships((torch.tensor([[7]]), spans, None, torch.tensor([[65]]), spans), spans)
    field = cs._percept_field
    # A row keeps no where ladder of its members: the where is each
    # attended percept's, on the table's where wires.
    assert field.percept_where is None and field.when_band.shape[-1] == 4
    assert all(role == 'bp' for role, _ in field.keys)
    torch.testing.assert_close(field.when_band,
        model.when_encoding.encode(1).expand_as(field.when_band))



"""Occurrence starts and field time have different reconstruction roles."""
from types import SimpleNamespace

import pytest
import torch


def _built(tmp_path, **options):
    from test_packed_reconstruction_parity import build_model
    owner = build_model(tmp_path, word_capacity=8, **options)
    try:
        yield owner
    finally:
        owner.End()
        owner.symbolSpace.soft_reset()
        torch._dynamo.reset()


@pytest.fixture
def model(tmp_path):
    yield from _built(tmp_path)


@pytest.fixture
def reading_model(tmp_path):
    """The model with its reading's operators named
    (``test_item18_expect.LADDER_READING``): it has learned no grammar."""
    from test_item18_expect import LADDER_READING
    yield from _built(tmp_path, rules=LADDER_READING)


def test_subjective_store_rows_have_disjoint_z_addresses(model):
    registry = model.where_registry
    last = 0
    # c7eea0514e removed the conceptual, concept-row, MTM and LTM ranges;
    # the model's own on z are the part rows, the whole rows and the symbols.
    for name in ('parts', 'wholes', 'symbols'):
        lo, hi = registry.slices[name]
        assert hi > lo
        indices = torch.tensor([0, hi - lo - 1])
        start = registry.intervals(name, indices)[:, 0]
        positions = registry.place(start)
        assert not positions[:, :2].any()
        assert positions[0, 2] > last
        assert positions[1, 2] - positions[0, 2] == hi - lo - 1
        last = positions[1, 2]
    assert registry.slices['symbols'][1] - registry.slices['symbols'][0] == model._concept_owner().nVectors


def test_repeated_percept_occurrences_use_input_starts_and_one_time(model):
    parts = model.perceptualSpace
    ids = torch.tensor([[1, 1, 2]])
    starts = torch.tensor([[0, 8, 19]])
    model._advance_when_time()
    event = parts._radix_part_events(ids, starts)
    decoded = model.where_registry.decode(event[..., parts._radix_where_indices])
    torch.testing.assert_close(decoded, starts + model.where_registry.slices['text'][0])
    torch.testing.assert_close(event[..., -4:],
        model.when_encoding.encode(1).expand_as(event[..., -4:]))
    before = event[..., -4:].clone()
    model._advance_when_time()
    later = parts._radix_part_events(ids, starts)
    assert torch.equal(later[..., -4:], before)


@pytest.mark.usefixtures('taught_models')
@pytest.mark.usefixtures('eager_reading')
def test_input_symbols_keep_their_word_starts_even_when_the_word_repeats(reading_model, monkeypatch):
    from What import What
    model = reading_model
    text = 'cat cat sat'
    # The forms are words, nominated by MTM before this reading.
    from nomination_fixtures import nominated_forms
    nominated_forms(model, [text])
    # A reading left with unjoined roots publishes no program.
    from reading_fixtures import capture_readings, take_binary_rules
    take_binary_rules(model, monkeypatch)
    with capture_readings(model) as readings, torch.no_grad():
        model.runBatch(train=False, split='validation', batchSize=1,
            batch_override=(model.inputSpace.prepInput([text]), torch.empty(1, 0)),
            questions=(What.present(0, split='validation'),))
    program, = readings[0]
    # The pump takes the strongest unit first, and a space as any unit. The
    # words are the units with a concept; each keeps its own start.
    words = program.rows >= 0
    assert int(words.sum()) == 3
    starts = model.where_registry.decode(program.symbol_where[words])
    torch.testing.assert_close(starts.sort().values, torch.tensor([0, 4, 8]))
    cat = program.rows[words][starts.argsort()]
    assert cat[0] == cat[1] != cat[2]
    torch.testing.assert_close(program.symbol_when[words],
        model.when_encoding.encode(1).expand_as(program.symbol_when[words]))


@pytest.mark.usefixtures('eager_reading')
def test_input_event_position_uses_its_sentence_tick(model, monkeypatch):
    model._advance_when_time()
    model.inputSpace.data.has_supervised_outputs = False  # Input/storage probe has no answer target.
    before = model.when_time.clone()
    events = []
    native_events = model.perceptualSpace._radix_part_events
    @wraps(native_events)
    def observe(*args, **kwargs):
        value = native_events(*args, **kwargs)
        # Observe native word perception after the sentence clock advances,
        # rather than the provisional slab made before the sentence loop.
        if 0 in model._sentence_ticks and model._open_sentence_slot is None:
            events.append(value.detach().clone())
        return value
    monkeypatch.setattr(model.perceptualSpace, '_radix_part_events', observe)
    with torch.no_grad():
        model.runBatch(train=False, split='validation', batchSize=1,
            batch_override=(model.inputSpace.prepInput(['cat cat sat']), torch.empty(1, 0)))
    tick = model._sentence_ticks[0]
    assert tick == int(before) + 1
    assert model.present() >= tick  # Subsequent thoughts and output have their own ticks.
    assert events
    for value in events:
        torch.testing.assert_close(value[..., -4:],
            model.when_encoding.encode(tick).expand_as(value[..., -4:]))


def test_event_inverse_scores_content_and_position_without_repeated_time_credit():
    from Models import BasicModel
    from Layers import ModelLoss, Error
    target = torch.zeros(1, 3, 16)
    pred = torch.zeros_like(target)
    pred[..., 0] = .2
    pred[..., 8] = .3
    pred[..., -4:] = 20.
    pred.requires_grad_()
    owner = SimpleNamespace(
        inputSpace=SimpleNamespace(subspace=SimpleNamespace(nWhere=4, nWhen=4),
                                   _ar_embedded=target),
        perceptualSpace=None, loss=ModelLoss())
    owner._reverse_event_loss = BasicModel._reverse_event_loss.__get__(owner)
    errors = Error()
    loss = owner._reverse_event_loss(pred, target, score_when=False, registry=errors)
    metric = errors.breakdown()
    expected = .7 * pred[..., :8].square().mean() + .2 * pred[..., 8:12].square().mean()
    torch.testing.assert_close(loss, expected)
    loss.backward()
    assert pred.grad[..., :12].count_nonzero() > 0
    assert pred.grad[..., -4:].count_nonzero() == 0
    target[..., -4:] = -100.
    later = Error()
    again = owner._reverse_event_loss(pred, target, score_when=False, registry=later)
    metric_again = later.breakdown()
    torch.testing.assert_close(again, loss)
    assert metric_again == metric
    # A general event comparison may still score temporal differences.
    assert owner._reverse_event_loss(pred, target) > loss


def test_leaf_distillation_excludes_field_time():
    from Models import BasicModel
    from Layers import LeafDecoderHead
    root = torch.ones(1, 8, requires_grad=True) * 2
    leaves = torch.ones(1, 2, 12)
    head = LeafDecoderHead(8, 2, 12)
    owner = SimpleNamespace(_stm_single_S=root,
        _reconstruction_stack=lambda: SimpleNamespace(leaves=lambda: leaves),
        _leaf_distill_head_module=head,
        inputSpace=SimpleNamespace(subspace=SimpleNamespace(nWhen=4)))
    loss = BasicModel._leaf_distill_loss(owner)
    loss.backward()
    assert head.out.weight.grad[-4:].count_nonzero() == 0
    assert head.out.weight.grad[:-4].count_nonzero() > 0
    leaves[..., -4:] = -100.
    torch.testing.assert_close(BasicModel._leaf_distill_loss(owner), loss)


