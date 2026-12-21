"""Round B: the shared bounded stack, before its language consumers."""
from pathlib import Path
import pytest
import torch

pytestmark = pytest.mark.assessment_rung(1)


def test_80_numeric_certificate_keeps_its_bar_with_the_stack_built():
    from numeric_xor import certificate
    model, prediction, error = certificate()
    stack = model._concept_owner().intuit_map
    assert stack is not None and stack.pairs == 1
    # The numeric field is observed without the retired intuition forecast.
    assert model._concept_owner()._observed_knowing[:4].shape == (4, model._concept_owner().nVectors, 2)
    assert error < 1e-6
    model.End()
