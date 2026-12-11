"""Observe the range of the compose chooser's logits; no sampling or extra training.

Each call of the operation layer records the logits it returned under the
active epoch of ``result['chooser_logit_ranges']``.
"""
from contextlib import contextmanager
from unittest.mock import patch
from chooser_logit_observer import record_logits


@contextmanager
def observe_score_function(result):
    from Language import OperationSelectionLayer
    forward = OperationSelectionLayer.forward
    ranges = result.setdefault('chooser_logit_ranges', {})

    def operation(module, x, **kwargs):
        value = forward(module, x, **kwargs)
        record_logits(ranges, str(result.get('_active_epoch', 0)), value[2]['logits'])
        return value

    with patch.object(OperationSelectionLayer, 'forward', operation):
        yield
