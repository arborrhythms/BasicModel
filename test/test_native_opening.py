"""Parity at the host evidence and batched answer boundaries."""
import pytest
import torch

from InputWorkers import StructuralOpening
from test_item14_silence_cost import model, single, walked, spoken


@pytest.mark.parametrize("atoms", [(), (32, 46, 93), (97, 98, 99)])
def test_structural_cut_matches_ordered_observation(model, atoms):
    owner = model.wholeSpace
    assert owner.subspace is None
    with torch.no_grad():
        owner.atom_level.fill_(-4)
        owner.atom_level[list(atoms)] = 4
    masks = tuple(tuple(x.tolist()) for x in owner._predicate_masks())
    lanes = (('ab.c', 'é a]bb', 'abc'), ('a\0b', 'abc'))
    host = [list(row.encode("ascii", "replace").ljust(8, b"\0"))
            for lane in lanes for row in (*lane, *([""] * (3-len(lane))))]
    owner._apply_boundary_observation(owner.boundary_observation(torch.tensor(host)))
    evidence = vars(owner).pop('_boundary_evidence')
    distinct = vars(owner).pop('_boundary_distinct')
    owner._apply_boundary_observation(StructuralOpening(lanes, 3, 8, masks))
    assert owner._boundary_evidence == evidence
    assert list(owner._boundary_distinct.items()) == list(distinct.items())


@pytest.mark.parametrize('make', [single, walked])
@torch.no_grad()
def test_answer_batch_matches_independent_targets(model, make):
    class Placed(str):
        place = 2
    values = ['Felix.', 'Fylix.', '', 'é', None, Placed('Felix.'), 'Felix', 'a longer text than the page.']
    amounts = spoken('Felix.', .75).repeat(len(values), 1, 1)
    expected = torch.cat([model._output_target_cost(make(page[None]), [value])
                          for page, value in zip(amounts, values)])
    actual = model._output_target_cost(make(amounts), values)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_eligible_addresses_wait_for_successful_closes():
    from concurrent.futures import Future
    from LearningEvaluation import record_fineweb_training, training_addresses
    from test_learning_readiness import _host
    model = _host()
    sources = [[0, 1], [2, 3]]
    addresses = model.inputSpace.data.source_addresses['train']
    future = Future()
    future.set_result(training_addresses(sources, addresses))
    model._training_addresses = sources, addresses, future
    assert model.environment.fineweb_training_progress is None
    record_fineweb_training(model, split='train', source_rows=sources)
    assert model.environment.fineweb_training_progress['sentences'] == 3


@pytest.mark.parametrize("ticks,stride", [(1, 1), (5, 1), (6, 2)])
def test_opening_submitted_once_after_first_available_flush(monkeypatch, ticks, stride):
    from NativeScan import _run_steps
    from types import SimpleNamespace
    events = []
    mx = SimpleNamespace(async_eval=lambda state, valid: events.append('flush'))
    def step(index):
        return index + 1, True
    step.superstep = stride
    step.superstep_fn = lambda index: (index + stride, True)
    monkeypatch.setenv('BASICMODEL_MLX_EVAL_EVERY', '2')
    state, valid = _run_steps(mx, step, (0,), (), ticks, True,
                              prepare=lambda trace: events.append('prepare'))
    assert valid and state == (ticks,)
    assert events == (['prepare'] if ticks == 1 else ['flush', 'prepare', 'flush'])


@torch.no_grad()
def test_unpainted_noise_keeps_the_single_row_rng_cursor(model):
    from FieldReverse import byte_rows, store_forms
    from SentenceField import answer_charge, text_costs
    store = model.perceptualSpace.percept_store
    values = ['a long answer', 'F', '', 'é', 'Felix.', 'Fylix.']
    construction = single(spoken('Felix.').repeat(len(values), 1, 1))
    rows = byte_rows(store)
    prepared = rows, store_forms(store, rows.device)
    mass = .5
    with torch.random.fork_rng(devices=[]):
        expected = []
        for text in values:
            raw = torch.rand((1, max(1, len(text.encode('utf8'))), 256))
            noise = raw / raw.sum(-1, keepdim=True).clamp_min(1e-6) * mass
            expected.append(answer_charge(model, noise, text, prepared_forms=prepared))
        cursor = torch.random.get_rng_state()
    actual = text_costs(model, construction, values, [False] * len(values), prepared, rows, mass)
    assert torch.equal(cursor, torch.random.get_rng_state())
    torch.testing.assert_close(actual, torch.cat(expected), rtol=0, atol=0)


def test_lagged_form_cover_reads_only_the_precommit_snapshot():
    from FormLinks import FormLinks, OpeningIndex
    from concurrent.futures import ThreadPoolExecutor
    table = FormLinks(512, 4, threshold=2)
    word = torch.tensor([list(b'cat')])
    lengths = torch.tensor([3])
    unit = int(table.read(word, lengths)[0])
    parts = torch.arange(512)
    delimiters = torch.arange(256) == 32
    snapshot = OpeningIndex(table, parts, delimiters)
    # The owner publishes the second observation after snapshot capture.
    table.read(word, lengths)
    assert int(table.count[unit]) == 2
    masks = tuple(i == 32 for i in range(256)), tuple(i == 0 for i in range(256))
    lanes = (('cat', 'cat a'), ('a',))
    with ThreadPoolExecutor(1) as pool:
        lag = pool.submit(StructuralOpening, lanes, 2, 8, masks, None, snapshot).result()
    live = StructuralOpening(lanes, 2, 8, masks, index=OpeningIndex(table, parts, delimiters))
    assert lag.cover[0] == live.cover[0] == 12
    assert lag.cover[1][2].tolist() == [[3, 3, 1, 1], [1, 0, 0, 0]]
    assert live.cover[1][2].tolist() == [[1, 1, 1, 1], [1, 0, 0, 0]]
    assert live.cover[1][0][0, 0, 0] == unit
    assert live.cover[1][1][0, 1, 0].tolist() == [6, 9]
    assert torch.equal(lag.cover[1][0][0, 0, :3], word[0])
    assert int(table.count[unit]) == 2
