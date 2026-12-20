"""Regression gate: sentence regions compile fullgraph=True with zero graph breaks."""
import os
import sys
from pathlib import Path

os.environ.setdefault("MODEL_DEBUG", "0")
os.environ["MODEL_COMPILE"] = "eager"
os.environ["BASICMODEL_DEVICE"] = "cpu"

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT.parent / "bin"))
sys.path.insert(0, str(_ROOT / "bin"))

import pytest
import torch
import torch._dynamo
from data import Data
from Models import BaseModel
from util import init_config, init_device
from What import What


@pytest.fixture(params=[False, True], ids=['ordinary', 'inverse'])
def xor_model(request, tmp_path):
    init_device("cpu")
    cfg = str(_ROOT / "data" / "XOR_grammar.xml")
    if not request.param:
        variant = tmp_path / 'ordinary.xml'
        variant.write_text(Path(cfg).read_text().replace(
            '<training>', '<training><inverseSigmaPi>false</inverseSigmaPi>').replace('<architecture>', '<architecture><sparseGraph>false</sparseGraph>'))
        cfg = str(variant)
    init_config(path=cfg, defaults_path=str(_ROOT / "data" / "model.xml"))
    data = Data()
    model, _ = BaseModel.from_config(cfg, data=data)
    model = model.to("cpu")
    optimizer = model.getOptimizer()
    assert hasattr(model, "_inverse_session") == request.param
    model._optimizer = optimizer
    model.train()
    return model, optimizer, data


def _step(model, optimizer, data, texts):
    with data.runtime_batch(texts):
        data.has_supervised_outputs = False
        source = model.inputSpace.prepInput(texts)
        questions = tuple(What.present(i, split="runtime") for i in range(len(texts)))
        batch = source, torch.empty(len(texts), 0, device=source.device)
        model.runBatch(
            train=True,
            optimizer=optimizer,
            batchSize=len(texts),
            split="runtime",
            questions=questions,
            batch_override=batch,
        )
    model.End()


def test_sentence_regions_compile_without_graph_breaks(monkeypatch, xor_model):
    import LookForecast
    import LookNetwork

    model, optimizer, data = xor_model
    model.enable_compiled_step()

    monkeypatch.setattr(LookNetwork.LookNetwork, "forward", torch.compile(LookNetwork.LookNetwork.forward, backend="eager", fullgraph=True))
    monkeypatch.setattr(LookNetwork.LookNetwork, "given", torch.compile(LookNetwork.LookNetwork.given, backend="eager", fullgraph=True))
    monkeypatch.setattr(LookNetwork.LookNetwork, "units", torch.compile(LookNetwork.LookNetwork.units, backend="eager", fullgraph=True))
    monkeypatch.setattr(LookForecast.OccurrenceCredit, "forecast", torch.compile(LookForecast.OccurrenceCredit.forecast, backend="eager", fullgraph=True))

    torch._dynamo.reset()
    torch._dynamo.utils.counters.clear()

    texts = ["hello world hello", "world hello world", "red blue red", "blue red blue"]
    _step(model, optimizer, data, texts)

    stats = dict(torch._dynamo.utils.counters.get("stats", {}))
    breaks = dict(torch._dynamo.utils.counters.get("graph_break", {}))
    assert stats.get("unique_graphs", 0) > 0, f"no compiled graphs captured: {stats}"
    assert stats.get("calls_captured", 0) > 0, f"no ops captured: {stats}"
    assert not breaks, f"unexpected Dynamo graph breaks: {breaks}"


def test_whole_sentence_forward_fullgraph_no_breaks(monkeypatch, xor_model):
    model, optimizer, data = xor_model
    # A work budget of one round exercises the entire forward() sentence
    # graph in ~75s, while the default 32 rounds unrolled take ~38m.
    model.attention_budget = 1
    monkeypatch.setattr(type(model), "forward", torch.compile(type(model).forward, backend="eager", fullgraph=True))

    torch._dynamo.reset()
    torch._dynamo.utils.counters.clear()

    texts = ["hello world hello", "world hello world", "red blue red", "blue red blue"]
    _step(model, optimizer, data, texts)

    stats = dict(torch._dynamo.utils.counters.get("stats", {}))
    breaks = dict(torch._dynamo.utils.counters.get("graph_break", {}))
    assert stats.get("unique_graphs", 0) == 1, f"expected 1 graph for whole sentence, got: {stats}"
    assert not breaks, f"unexpected Dynamo graph breaks: {breaks}"


@pytest.mark.slow
def test_whole_sentence_forward_fullgraph_over_several_looks(monkeypatch, xor_model):
    """The loop of looks the default configuration runs, compiled whole: the
    gate above reads one look, so a break from the second look on passes it.
    A budget of two looks keeps the unrolled graph small."""
    model, optimizer, data = xor_model
    model.attention_budget = 2
    monkeypatch.setattr(type(model), "forward", torch.compile(type(model).forward, backend="eager", fullgraph=True))

    torch._dynamo.reset()
    torch._dynamo.utils.counters.clear()

    texts = ["hello world hello", "world hello world", "red blue red", "blue red blue"]
    _step(model, optimizer, data, texts)

    stats = dict(torch._dynamo.utils.counters.get("stats", {}))
    breaks = dict(torch._dynamo.utils.counters.get("graph_break", {}))
    assert stats.get("unique_graphs", 0) == 1, f"expected 1 graph for whole sentence, got: {stats}"
    assert not breaks, f"unexpected Dynamo graph breaks: {breaks}"
