"""Both trials of a sentence train in one step; the strictly lower-loss end state survives."""
import pytest
import os
import re
import sys
import tempfile
import warnings

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("BASICMODEL_DEVICE", "cpu")

_BIN = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "bin")
_PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _BIN not in sys.path:
    sys.path.insert(0, _BIN)

import torch

_DATA = os.path.join(_PROJECT, "data")
_GRAMMAR_CONFIG = os.path.join(_DATA, "MM_xor_loopback.xml")
_DEFAULTS = os.path.join(_DATA, "model.xml")


def _build(extra=""):
    import Models, Language
    from util import init_config, init_device
    init_device("cpu")
    with open(_GRAMMAR_CONFIG) as f:
        text = f.read()
    text = re.sub(r"\s*<learning>[^<]*</learning>\s*\n", "\n", text)
    if extra:
        text = text.replace("<architecture>", f"<architecture>\n    {extra}", 1)
    tmp = tempfile.NamedTemporaryFile(
        mode="w", suffix=".xml", delete=False)
    tmp.write(text)
    tmp.close()
    try:
        init_config(path=tmp.name, defaults_path=_DEFAULTS)
        Language.TheGrammar._configured = False
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore")
            m, _ = Models.BasicModel.from_config(tmp.name)
        import Models as _M
        _M.TheData.load("xor")
        m.train()
        return m
    finally:
        try:
            os.unlink(tmp.name)
        except OSError:
            pass


def _batch(m):
    loader = m.inputSpace.data.data_loader(split="train", num_streams=4)
    inp_items, out_items = next(iter(loader))
    return (m.inputSpace.prepInput(inp_items),
            m.outputSpace.prepOutput(out_items))


@pytest.mark.usefixtures('eager_reading')
def test_complete_paths_train_in_one_step_and_commit_once(monkeypatch):
    m = _build()
    optimizer = m.getOptimizer(lr=0.0)
    batch = _batch(m)
    clock0 = m.present()
    steps0 = int(m.environment.training_step_count)
    observed = []
    commits = []
    commits_state = []
    from Memory import STMChunks
    commit = m._commit_sentence
    def capture_commit(state, *args, **kwargs):
        selected = state[0][0].detach().clone()
        result = commit(state, *args, **kwargs)
        commits.append((selected, result[0][0].detach().clone(), result[0][1].clone()))
        commits_state.append(result[0])
        return result
    monkeypatch.setattr(m, '_commit_sentence', capture_commit)
    import SentencePath
    finish = SentencePath.finish
    def capture(owner, state, *args, **kwargs):
        result = finish(owner, state, *args, **kwargs)
        alternative = kwargs.get('base') is not None
        observed.append((alternative, state[1][15].detach().clone(),
                         state[0][0].detach().clone(), float(result.parts.detach().sum())))
        return result
    monkeypatch.setattr(SentencePath, 'finish', capture)
    # The batch's one update is the local session's one publication.
    publish = optimizer.commit
    updates = []
    def update(*args, **kwargs):
        updates.append(bool(optimizer.active))
        return publish(*args, **kwargs)
    monkeypatch.setattr(optimizer, 'commit', update)
    import GraphPump
    pump_time = GraphPump.pump_time
    dated = []
    def date(model, step):
        dated.append(int(step.max()))
        return pump_time(model, step)
    monkeypatch.setattr(GraphPump, 'pump_time', date)
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore')
            m.runBatch(train=True, batchSize=4, optimizer=optimizer, batch_override=batch)
        assert [row[0] for row in observed] == [False]
        assert updates == [True]
        assert all(torch.isfinite(torch.tensor(row[3])) for row in observed)
        # The path takes one input tick, and the clock counts its pumps
        # (0a0ed5424f): each pump is dated one tick past the one before.
        # This numeric reader produces no verbal sentence and no accepted
        # thought deposit.
        assert not m.answer_synthesis
        assert m._sentence_ticks == {0: clock0 + 1}
        assert dated and sorted(set(dated)) == list(range(max(dated) + 1))
        assert m.present() - clock0 == 1 + max(dated)
        assert m.environment.training_step_count - steps0 == 1
        assert len(commits) == 1
        chosen = observed[0][2]
        selected, committed, depths = commits[0]
        torch.testing.assert_close(selected, chosen)
        # The kept close leaves the end of the vine as the tree's one node,
        # stamped with the entry just written (STMChunks.keep_close): its
        # .when band is that entry's, the rest the chosen path's.
        ws = int(m.symbolSpace.ltm_store.when_start)
        kept = torch.ones(committed.shape[-1], dtype=torch.bool)
        kept[ws:ws + 4] = False
        # The end of the vine is wherever its last node was made, not slot 0.
        tops = STMChunks.at(commits_state[0]).tolist()
        for b, (depth, top) in enumerate(zip(depths.tolist(), tops)):
            if depth:
                torch.testing.assert_close(committed[b, top][kept], chosen[b, top][kept])
        assert (m._reconstruction_stack()._choice_actions == -1).all()
        assert not m._reconstruction_stack()._choice_mask.any()
    finally:
        m.End()
        m.symbolSpace.soft_reset()


@pytest.mark.usefixtures('eager_reading')
def test_evaluation_repeats_the_same_program_in_one_read(monkeypatch):
    m = _build('<composeTemperature>2</composeTemperature>')
    batch = _batch(m)
    original = m._run_batch_once
    from functools import wraps
    calls = []
    @wraps(original)
    def once(*args, **kwargs):
        calls.append(kwargs['train'])
        return original(*args, **kwargs)
    monkeypatch.setattr(m, '_run_batch_once', once)
    def forbidden(*args, **kwargs):
        raise AssertionError('evaluation attempted an update')
    # Evaluation publishes no local proposal: neither the model's bound
    # session nor any other may commit.
    from LocalLearning import LocalLearningSession
    monkeypatch.setattr(m.getOptimizer(), 'commit', forbidden)
    monkeypatch.setattr(LocalLearningSession, 'commit', forbidden)
    # Let model time advance normally. Composition reads ages, so moving
    # the clock origin must not change this deterministic-choice probe.
    programs = []
    try:
        for _ in range(2):
            with warnings.catch_warnings():
                warnings.filterwarnings('ignore')
                m.runBatch(train=False, batchSize=4, batch_override=batch)
            programs.append(m._parse_program()[1].detach().clone())
            m.End()
            m.symbolSpace.soft_reset()
        assert calls == [False, False]
        assert torch.equal(programs[0], programs[1])
    finally:
        m.End()
        m.symbolSpace.soft_reset()
