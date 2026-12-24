"""Matched Bellman residuals on actual student states from the pilot's first paired batch."""
import torch

from GrammarLessons import (bracket_witnesses, constituent_examples, student_costs,
                           student_target_actions)
from identity_experiment import save


def residual(layer, state, costs):
    """The lesson's residual at one state, and whether its bracket can run."""
    actions, targets = bracket_witnesses(costs, student_target_actions(layer, state))
    return float(.5 * (targets - costs[actions]).square().mean()), bool((targets == 0).any())


class PilotProbe:
    def __init__(self, model, output):
        self.model, self.output = model, output
        self.states = []
        self.before_values = {'wait': [], 'fold': []}
        self.collecting = True

    def capture(self, language, programs, lessons):
        if not self.collecting:
            return
        for program, lesson in zip(programs, lessons):
            for state in constituent_examples(language, program, lesson['tree']):
                self.states.append(dict(state, text=lesson['text']))
                target = state['target']
                self.before_values['wait' if target == -1 else 'fold'].append(
                    residual(language._tree_layer(2), state, state['observed_costs'])[0])

    @staticmethod
    def summary(values):
        return dict(**{name: dict(count=len(rows),
            residual=sum(rows)/len(rows) if rows else None) for name, rows in values.items()})

    def finish(self):
        if not self.states:
            raise RuntimeError('pilot received no student states')
        layer = self.model.attention.control._tree_layer(2)
        values = {'wait': [], 'fold': []}
        diagnostics = []
        with torch.no_grad(), torch.random.fork_rng():
            for state in self.states:
                target = state['target']
                value, reachable = residual(layer, state, student_costs(layer, state))
                values['wait' if target == -1 else 'fold'].append(value)
                diagnostics.append(dict(text=state['text'], slot=state['slot'], spans=state['spans'],
                    target=target, target_actions=student_target_actions(layer, state), selected_kind=state['kind'],
                    before=residual(layer, state, state['observed_costs'])[0],
                    after=value, unreachable=not reachable))
        before = self.summary(self.before_values)
        after = self.summary(values)
        passed = all(before[name]['count'] and before[name]['residual']-after[name]['residual'] > 1e-5
                     for name in ('wait', 'fold'))
        result = dict(before=before, after=after, passed=bool(passed),
            gate='both mean residuals on first-batch student states decrease by more than 1e-5',
            texts=list(dict.fromkeys(state['text'] for state in self.states)))
        save(self.output/'student-states.json', diagnostics)
        save(self.output/'pilot.json', result)
        return result
