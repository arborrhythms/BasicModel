"""A canonical sentence reads and composes both words through its closing choice."""
import torch


def test_native_sentence_carries_grammar_through_done(tmp_path, monkeypatch, taught_models):
    import util
    from SentenceLooks import Looks
    from reading_fixtures import SourceOrder
    from test_item18_expect import lesson, read

    model = lesson(tmp_path, monkeypatch)
    model._attention_supplied_reading = SourceOrder()
    model.eval()
    native_loop = torch.while_loop
    original = Looks.run
    paths, trips = [], []

    def capture(path, arrive, stack=None):
        # Only this sentence loop selects the native higher-order operator.
        with monkeypatch.context() as patch:
            patch.setattr(util, 'TheCompileBackend', 'eager')
            def watch(condition, body, initial):
                result = native_loop(condition, body, initial)
                if body.__qualname__.startswith('Looks._run_compose_loop.'):
                    trips.append(int(result[0]) - int(initial[0]))
                return result
            patch.setattr(torch, 'while_loop', watch)
            with torch.enable_grad():
                result = original(path, arrive, stack)
                # This choice followed the first shift. Its policy must still
                # receive credit after the remaining looks and the close.
                first = path.rounds[1]['scores'].sum()
                parameters = tuple(path.walk.chooser.chooser.parameters())
                grads = torch.autograd.grad(first, parameters, allow_unused=True)
                assert any(g is not None and g.isfinite().all() and g.abs().sum() > 0 for g in grads)
        paths.append(path)
        return result

    monkeypatch.setattr(Looks, 'run', capture)
    try:
        assert model.wholeSpace.unit_spans_of_bytes(b'cat dog') == [(0, 3), (3, 4), (4, 7)]
        with torch.no_grad():
            read(model, 'cat dog')
        path, = paths
        assert trips == [path._field_count]
        assert path._compose_rounds.closed.all()
        assert path.rounds[-1]['action'].eq(1).all()
        assert path.source_orders() == ([0, 2],)
        assert path._field_count == int(path.walk.history.turn)
        assert path._round_count == path._field_count + 1
    finally:
        model.End()
