"""A worker must never deserialize a cut made with different lesson inputs."""
import shutil
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest
import torch

from taught_cut import _cache_key, _cached_cut


@pytest.mark.parametrize('changed', ['bin/Spaces.py', 'data/BasicModel.xml', 'data/model.xsd',
                                     'data/complete.grammar', 'data/lessons/age-chart.json',
                                     'test/reading_fixtures.py', 'test/taught_cut.py'])
def test_changed_input_refuses_old_cut_before_deserialization(tmp_path, changed, monkeypatch):
    path = tmp_path / changed
    path.parent.mkdir(parents=True)
    path.write_bytes(b'old')
    cache = tmp_path / 'cache'
    old = _cache_key(tmp_path)
    _cached_cut(cache, old, lambda: {'atom_level': torch.tensor([1.])})
    path.write_bytes(b'new')
    new = _cache_key(tmp_path)
    assert old != new
    shutil.copyfile(cache / (old + '.pt'), cache / (new + '.pt'))
    with monkeypatch.context() as patch:
        patch.setattr(torch, 'load', lambda *a, **kw: pytest.fail('deserialized a stale file'))
        cut = _cached_cut(cache, new, lambda: {'atom_level': torch.tensor([2.])})
    loaded = _cached_cut(cache, new, lambda: pytest.fail('rebuilt the matching file'))
    assert loaded['atom_level'].item() == cut['atom_level'].item() == 2.


def test_concurrent_misses_publish_one_cut(tmp_path):
    start = Barrier(2)
    calls = []
    def build():
        calls.append(1)
        return {'atom_level': torch.rand(1), 'members': torch.ones(1, 256, dtype=torch.bool)}
    def fetch(_):
        start.wait()
        return _cached_cut(tmp_path, 'key', build)
    with ThreadPoolExecutor(2) as workers:
        first, second = workers.map(fetch, range(2))
    assert len(calls) == 1
    for name in first:
        torch.testing.assert_close(first[name], second[name], atol=0, rtol=0)
