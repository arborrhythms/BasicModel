"""CPU-only tap for stage5_round_trace.py. Run with its normal arguments.

Writes ``<trace>.done``: for every decision the operator critic is taught,
its action, whether the reading stood at a closed root, the input role and
the realized target in cost units (and the price, where the critic has no
receipt). It reads detached values and supplies no labels.
"""
import json
import runpy
import sys
def install(sink):
    from AttentionNetwork import OperatorCritic
    from AttentionRF import Cortex
    original = OperatorCritic.corrections
    def corrections(self, state, action, target, active, **kw):
        changes = original(self, state, action, target, active, **kw)
        if 'bind' not in self.names or not bool(active.any()):
            return changes
        x = state[kw['lanes']] if 'lanes' in kw else state
        if self.phase_width:
            root, pending, pair = x[:, -3:].bool().unbind(-1)
            closed = root & ~pending & ~pair
        else:
            frontier = x[:, Cortex.frontier]
            closed = (frontier[:, 1] > 0) & (frontier.sum(-1) == 1)
        receipt = kw.get('receipt')
        prices = self(x) if receipt is None else None
        for i in active.nonzero().flatten().tolist():
            a = int(action[i])
            sink.write(json.dumps(dict(name=self.names[a] if 0 <= a < len(self.names) else a, closed=bool(closed[i]),
                role=kw.get('input_role', 'fit'), target=round(float(target[i]), 5),
                price=None if prices is None else round(float(prices[i, a]) * self.shares, 5))) + '\n')
        return changes
    OperatorCritic.corrections = corrections
if __name__ == '__main__':
    trace = sys.argv[sys.argv.index('--trace') + 1]
    with open(trace + '.done', 'x') as sink:
        install(sink)
        runpy.run_path('test/stage5_round_trace.py', run_name='__main__')
