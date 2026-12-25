"""Stale benchmark calibration must never partially overwrite a live model."""
from pathlib import Path

import pytest
import torch

from bench_sentence_speed import _cut_cache_path, _load_cut_cache


def test_empty_cache_argument_disables_cache():
    assert _cut_cache_path("") is None
    assert _cut_cache_path("cut.pt") == Path("cut.pt")


@pytest.mark.parametrize("defect", ["shape", "missing", "extra"])
def test_incompatible_cache_does_not_partially_load(tmp_path, defect):
    whole = torch.nn.Linear(3, 2)
    before = {key: value.clone() for key, value in whole.state_dict().items()}
    state = {key: torch.ones_like(value) for key, value in before.items()}
    if defect == "shape":
        state["bias"] = torch.ones(3)
    elif defect == "missing":
        del state["bias"]
    else:
        state["member_cut"] = torch.ones(1)
    path = tmp_path / "cut.pt"
    torch.save(state, path)
    assert not _load_cut_cache(whole, path)
    for key, value in whole.state_dict().items():
        torch.testing.assert_close(value, before[key], rtol=0, atol=0)


def test_compatible_cache_loads(tmp_path):
    whole = torch.nn.Linear(3, 2)
    path = tmp_path / "cut.pt"
    assert not _load_cut_cache(whole, path)
    state = {key: torch.ones_like(value) for key, value in whole.state_dict().items()}
    torch.save(state, path)
    assert _load_cut_cache(whole, path)
    for key, value in whole.state_dict().items():
        torch.testing.assert_close(value, state[key], rtol=0, atol=0)
