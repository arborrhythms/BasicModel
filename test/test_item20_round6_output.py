"""Direct output-chain, checkpoint and side/owner certificates for round 6."""
from types import MethodType
import pytest
import torch

from test_output_synthesis import loop_model, _loop_understanding, _loop_answer


def test_output_calls_the_common_decoder_and_reports_retired_checkpoint_keys(loop_model, monkeypatch):
    model = loop_model
    # MTM nominates a form on recurrence (sigma-pi §21, rule 20).
    from nomination_fixtures import nominated_sentences; nominated_sentences(model, ['alpha beta', 'beta alpha'])
    understanding = _loop_understanding(model)
    calls = []
    native = model.reverse
    def reverse(carrier, *, field):
        result = native(carrier, field=field)
        calls.append((field, result))
        return result
    monkeypatch.setattr(model, 'reverse', reverse)
    answer = _loop_answer(model, understanding)
    # A sentence's accumulated motor strokes are realized in a single
    # invocation of the same decoder used by the reconstruction path.
    assert len(calls) == 1
    field, spoken = calls[0]
    from Understanding import MotorCortex
    assert isinstance(field, MotorCortex)
    if understanding.motor_cortex is None:
        assert not field.motor_activity.numel()
    else:
        assert field is understanding.motor_cortex
    torch.testing.assert_close(answer.surface, spoken.materialize(), rtol=0, atol=0)
    torch.testing.assert_close(answer.percepts, spoken._reconstruction_percepts, rtol=0, atol=0)
    assert answer.trace[-1]['operation'] == 'output:single'
    assert not hasattr(model, '_answer_surface_from_percepts')
    assert all(not hasattr(space, 'synthesis_layer') for space in (model.conceptualSpace, model.perceptualSpace))
    state = model.state_dict()
    retired = ('conceptualSpace.synthesis_layer.raw_L', 'perceptualSpace.synthesis_layer.d')
    for name in retired:
        state[name] = torch.ones(1)
    with pytest.warns(UserWarning, match='retired answer synthesis checkpoint keys') as reports:
        model._materialize_answer_path_from_checkpoint(state)
    assert set(model._retired_answer_checkpoint_keys) == set(retired)
    assert all(name in str(reports[0].message) and name not in state for name in retired)
    model.load_state_dict(state, strict=True)
