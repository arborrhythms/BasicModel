"""Black-box operator-usage CSV logging and ``visualize`` verification tests.

1. ``DebugTrace`` buffers per-timestep compose-round operator rows in memory
   and flushes them once at the inter-sentence boundary (``Attends.end()``).
2. A black-box ``visualize`` check verifies both that the external visualized
   sensory readout cleanly distinguishes two remembered forms (without peeking
   at internal concept tensors) and that the round CSV log records
   ``visualize`` actually firing during those turns.
"""
import pytest
import torch

import Assessment
import DebugTrace
from test_item14_tree_operators import attended, buffers, supplied
from test_item17_places import nominate
from test_item18_expect import lesson, read
from taught_cut import install, taught_cut
from reading_fixtures import say_nothing
from symbol_fixtures import brought_at_one


_EARLY_OPS = (
    'look done act dequeue apply conceptualize visualize parts wholes '
    'cognize nothing everything imagine remember recall noun verb'
)


def _build_model(tmp_path, monkeypatch, *, own_rows=False):
    model = install(lesson(tmp_path, monkeypatch, _EARLY_OPS), taught_cut())
    Assessment.open_assessed_operators(model.attention.control, 0.75)
    if own_rows:
        brought_at_one(model._concept_owner())
    say_nothing(model)
    return model


def test_buffered_inter_sentence_round_csv_logs_operators_per_timestep(tmp_path, monkeypatch):
    csv_path = tmp_path / 'rounds.csv'
    try:
        # Verify in-memory buffering: nothing hits disk until flush_round_csv().
        DebugTrace.configure_round_csv(csv_path)
        assert DebugTrace.round_csv_on()
        DebugTrace.buffer_round_rows([(99, 0, 0, 'look', 0, 0, -1, -1, -1, 0)])
        assert DebugTrace.read_round_csv(csv_path) == []
        DebugTrace.flush_round_csv()
        assert len(DebugTrace.read_round_csv(csv_path)) == 1

        # Close and reconfigure cleanly after model build + nomination so only
        # the two measured sentences appear in rounds.csv.
        DebugTrace.close_round_csv()
        model = _build_model(tmp_path, monkeypatch)
        try:
            nominate(model, ('alpha', 'beta'))
            DebugTrace.configure_round_csv(csv_path)
            with torch.no_grad():
                read(model, 'alpha')
                read(model, 'beta')
        finally:
            model.End()

        raw_header = csv_path.read_text(encoding='utf-8').splitlines()[0]
        assert tuple(raw_header.split(',')) == DebugTrace.ROUND_CSV_FIELDS

        rows = DebugTrace.read_round_csv(csv_path)
        assert rows
        sentences = {int(row['sentence']) for row in rows}
        assert sentences == {0, 1}

        for sent in sorted(sentences):
            sent_rows = [row for row in rows if int(row['sentence']) == sent]
            lanes = {int(row['lane']) for row in sent_rows}
            assert lanes
            for lane in lanes:
                lane_rows = [row for row in sent_rows if int(row['lane']) == lane]
                steps = [int(row['step']) for row in lane_rows]
                assert steps == sorted(steps) and len(steps) == len(set(steps))
                for row in lane_rows:
                    assert int(row['push']) in (0, 1)
                    assert int(row['motor']) in (0, 1)
                    assert int(row['done']) in (0, 1)
                    assert isinstance(int(row['rule']), int)
                    assert isinstance(int(row['tree']), int)
                    assert isinstance(int(row['reverse']), int)
                    assert row['operator']

        counts = DebugTrace.operators_used(csv_path)
        assert counts['done'] >= 2
        assert sum(counts.values()) == len(rows)
        assert DebugTrace.operators_used(csv_path, sentence=0)['done'] >= 1
        assert DebugTrace.operators_used(csv_path, sentence=1)['done'] >= 1
    finally:
        DebugTrace.close_round_csv()
        assert not DebugTrace.round_csv_on()


def test_visualize_blackbox_distinguishes_two_remembered_forms(tmp_path, monkeypatch):
    csv_path = tmp_path / 'visualize_rounds.csv'
    try:
        model = _build_model(tmp_path, monkeypatch, own_rows=True)
        try:
            nominate(model, ('alpha', 'beta'))
            DebugTrace.configure_round_csv(csv_path)
            # Present and remember two distinct forms (alpha, beta), then
            # exercise visualize through the public compose loop on each.
            readouts = []
            for word in ('alpha', 'beta'):
                with monkeypatch.context() as mp:
                    supplied(model, mp, ['remember', 'visualize'])
                    with torch.no_grad():
                        read(model, word)
                rows, activity = attended(buffers[-1])
                lit = {
                    row: float(strength)
                    for row, strength in zip(rows, activity.tolist())
                    if row >= 0 and strength > 0
                }
                assert lit, f'expected non-empty visualized readout for {word}'
                readouts.append(lit)
        finally:
            model.End()

        # Black-box discrimination: the two visualized readouts differ.
        assert set(readouts[0].keys()) != set(readouts[1].keys()) or readouts[0] != readouts[1]

        # Debug CSV proves visualize actually fired in both cue sentences.
        assert DebugTrace.operators_used(csv_path, sentence=0)['visualize'] >= 1
        assert DebugTrace.operators_used(csv_path, sentence=1)['visualize'] >= 1
        assert DebugTrace.operators_used(csv_path)['visualize'] >= 2
    finally:
        DebugTrace.close_round_csv()
