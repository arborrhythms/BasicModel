"""Item 1.4: the loop of looks is one step at a time (plan §9.10).
``Looks.run`` is ``begin``, then ``step`` once per look until it returns
False, then ``end``; driving those by hand reads as ``run`` does."""
import torch


def counted(monkeypatch):
    """Each path's ``step`` results, in order, keyed by the path."""
    from SentenceLooks import Looks
    steps, step = {}, Looks.step

    def counting(self, arrive, stack=None):
        result = step(self, arrive, stack)
        steps.setdefault(id(self), (self, []))[1].append(result)
        return result

    monkeypatch.setattr(Looks, 'step', counting)
    return steps


def decisions(monkeypatch):
    """Each path's decided ``index`` per look, in the order paths ran."""
    from SentenceLooks import Looks
    paths, run = [], Looks.run

    def looked(self, arrive, stack=None):
        result = run(self, arrive, stack)
        paths.append([decision['index'].tolist() for decision in self.decisions])
        return result

    monkeypatch.setattr(Looks, 'run', looked)
    return paths


def by_hand(self, arrive, stack=None):
    """``run`` written out with ``begin`` / ``step`` / ``end``."""
    self.begin(stack)
    while self.step(arrive, stack):
        pass
    return self.end()


def test_a_run_makes_its_looks_through_step(tmp_path, monkeypatch):
    from test_item18_expect import lesson, read
    model = lesson(tmp_path, monkeypatch)
    try:
        assert model.hardwire_reading
        steps = counted(monkeypatch)
        read(model, 'alpha gamma')
        assert steps
        for path, results in steps.values():
            print('steps', results, 'decisions', len(path.decisions))
            assert results.count(True) == len(path.decisions)
            assert results[-1] is False
            assert all(results[:-1])
        assert any(len(path.decisions) >= 2 for path, _ in steps.values())
    finally:
        model.End()


def test_b_begin_step_end_by_hand_decide_as_run_does(tmp_path, monkeypatch):
    from test_item18_expect import lesson, read
    from SentenceLooks import Looks
    taken = {}
    for way in ('run', 'by_hand'):
        with monkeypatch.context() as patch:
            torch.manual_seed(0)
            (tmp_path / way).mkdir()
            model = lesson(tmp_path / way, patch)
            try:
                if way == 'by_hand':
                    # Beneath the recorder, so it still sees each path.
                    patch.setattr(Looks, 'run', by_hand)
                paths = decisions(patch)
                torch.manual_seed(0)
                read(model, 'alpha gamma')
                taken[way] = paths
            finally:
                model.End()
    print(taken)
    assert taken['run'] and any(taken['run'])
    assert taken['run'] == taken['by_hand']
