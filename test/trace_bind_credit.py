"""CPU-only tap for stage5_round_trace.py. Run with its normal arguments.

Record each realized bind target and signed residual in cost units. This
observer reads detached witnesses outside compilation and supplies no labels.
"""
import json
import runpy
import sys
from pathlib import Path


def install(sink):
    from AttentionNetwork import OperatorCritic
    from AttentionRF import Cortex
    original = OperatorCritic.corrections

    def corrections(self, state, action, target, active, **kw):
        changes = original(self, state, action, target, active, **kw)
        if 'bind' not in self.names:
            return changes
        bind = self.names.index('bind')
        selected = active & (action == bind)
        if selected.any():
            direct = kw.get('input_role', 'fit') == 'fit'
            x = state[kw['lanes']] if 'lanes' in kw else state
            x = x[selected]
            if self.phase_width:
                root, pending, pair = x[:, -3:].bool().unbind(-1)
                closed = root & ~pending & ~pair
            else:
                frontier = x[:, Cortex.frontier]
                closed = (frontier[:, 1] > 0) & (frontier.sum(-1) == 1)
            receipt = kw.get('receipt')
            price = self(x)[:, bind] if receipt is None else receipt[-1][selected]
            for end, y, q in zip(closed.tolist(), target[selected].tolist(), price.tolist()):
                sink.write(json.dumps(dict(direct=direct, closed=end, target=y, price=q*self.shares,
                                           error=max(-1., min(y, 1.))-q*self.shares)) + '\n')
            sink.flush()
        return changes
    OperatorCritic.corrections = corrections


if __name__ == '__main__':
    trace = sys.argv[sys.argv.index('--trace') + 1]
    with open(trace + '.credit', 'x') as sink:
        install(sink)
        runpy.run_path('test/stage5_round_trace.py', run_name='__main__')
