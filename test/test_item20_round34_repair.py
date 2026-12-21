"""Structural graph-lifetime and optional-owner certificates for the repair."""
from dataclasses import fields, is_dataclass
import inspect
from types import SimpleNamespace
import torch
from test_item20_round34_projection import record


def tensors(value, path, seen):
    if id(value) in seen:
        return
    seen.add(id(value))
    if torch.is_tensor(value):
        if value.grad_fn is not None:
            yield path, value
    elif isinstance(value, dict):
        for key, item in value.items():
            yield from tensors(item, path + '.' + str(key), seen)
    elif isinstance(value, (tuple, list)):
        for index, item in enumerate(value):
            yield from tensors(item, path + '.' + str(index), seen)
    elif is_dataclass(value) and not isinstance(value, type):
        for field in fields(value):
            yield from tensors(getattr(value, field.name), path + '.' + field.name, seen)


def carried(model, sub, sym):
    seen = set()
    for name, module in model.named_modules():
        for attr, value in vars(module).items():
            if attr not in ('_parameters', '_modules'):
                yield from tensors(value, name + '.' + attr, seen)
    yield from tensors(sub, 'threaded.sub', seen)
    yield from tensors(sym, 'threaded.sym', seen)


def nodes(values):
    found, pending = set(), [v.grad_fn for v in values if v.grad_fn is not None]
    while pending:
        node = pending.pop()
        if node in found:
            continue
        found.add(node)
        pending.extend(parent for parent, _ in node.next_functions if parent is not None)
    return found


def test_sentence_boundary_cuts_prior_writes_and_retains_perception(tmp_path, monkeypatch, eager_reading):
    from test_compiled_word_chunk import _tiny_canonical_model
    from reading_fixtures import force_absolute_reading
    from What import What
    import SentenceTraining
    # The certificate needs the first sentence's choices to hold a graph for
    # the boundary to cut, and order zero's Sigma to take the second
    # sentence's gradient. Under Sigma/Pi predictors, Viterbi credit or local
    # inverse Sigma/Pi learning (each a default) the journaled choice
    # values hold no graph, and under the last order zero is no optimizer's;
    # so the case reads with all three off, its full autograd configuration.
    model = _tiny_canonical_model(tmp_path, monkeypatch, word_buckets='8',
        concept_rows=256, part_rows=128,
        architecture_overrides={'sigmaPiPredictors': False, 'viterbiCredit': False, 'sparseGraph': False},
        training_overrides={'inverseSigmaPi': False})
    model._tensor_peer_while_eager = True
    model.reconstruction_placement = 'eager'
    model._chart_compose_per_word = lambda: None
    force_absolute_reading(model)
    # Since the loop of looks attention's walk decides which words each
    # sentence reads; the second sentence must read one for its cost to
    # reach the batch perception, so the words are read in source order.
    from reading_fixtures import read_in_source_order
    read_in_source_order(model, monkeypatch)
    model.inputSpace.data.has_supervised_outputs = False
    from nomination_fixtures import nominated_forms
    nominated_forms(model, ['a b', 'c d'])
    optimizer = model.getOptimizer(lr=.0001)
    original_begin, original_step = SentenceTraining.begin_sentence, model._sentence_train_step
    entry_nodes, sentence_nodes, first_choices, scans, steps = set(), set(), [], [], []

    import SentenceField
    invert = SentenceField.reconstruction
    opening_evidence = []
    def observe_open(owner, field):
        # The reconstruction goes down from the field's values after priming
        # (ConceptualField.primed); its evidence is gathered from them.
        opening_evidence.append(field.primed)
        return invert(owner, field)
    monkeypatch.setattr(SentenceField, 'reconstruction', observe_open)

    def begin(owner):
        frame = inspect.currentframe().f_back
        sub, sym = frame.f_locals['sub'], frame.f_locals['sym']
        values = list(carried(owner, sub, sym))
        if not steps:
            entry_nodes.update(nodes([v for _, v in values]))
        else:
            leaking = [name for name, value in values if nodes([value]) & sentence_nodes]
            scans.append(dict(tensors=len(values), leaks=leaking))
            record('boundary-scan', scans)
            assert not leaking, leaking
        return original_begin(owner)

    def step(loss):
        costs = model._single_sentence_objectives
        trace = model._reconstruction_stack()
        if not steps:
            # An explicit answer-side term makes graph retention structural,
            # independent of the untrained walk's sampled surface/advantage.
            costs['output'] = costs.get('output', 0) + trace._choice_values.square().sum()
            first_choices.extend(value for value in (trace._choice_values,
                trace._choice_action_records, trace._choice_log_probabilities) if value.requires_grad)
            frame = inspect.currentframe().f_back
            values = list(carried(model, frame.f_locals['sub'], frame.f_locals['sym']))
            sentence_nodes.update(n for n in nodes([v for _, v in values]) - entry_nodes
                                  if type(n).__name__ != 'AccumulateGrad')
        else:
            cost = sum(costs.values())
            old = torch.autograd.grad(cost, first_choices, allow_unused=True, retain_graph=True)
            assert all(value is None for value in old)
            evidence_grad, sigma_grad = torch.autograd.grad(cost,
                (opening_evidence[-1], model._concept_owner().order_zero.candidate_weight),
                allow_unused=True, retain_graph=True)
            assert all(g is not None and torch.isfinite(g).all() and g.any() for g in (evidence_grad, sigma_grad))
        result = original_step(loss)
        steps.append(1)
        return result

    monkeypatch.setattr(SentenceTraining, 'begin_sentence', begin)
    monkeypatch.setattr(model, '_sentence_train_step', step)
    try:
        for idx, sent in enumerate(('a b', 'c d')):
            raw = model.inputSpace.prepInput([sent])
            model.runBatch(train=True, optimizer=optimizer, batchSize=1,
                batch_override=(raw, torch.empty(1, 0)), questions=(What.present(0),))
            if idx == 0:
                model.flush_word_buffers()
                model.dispatch_sentence_soft_reset([False])
                model.dispatch_per_row_reset([False])
                model.dispatch_soft_reset()
                model.post_tick_compact()
        assert len(steps) == 2 and len(scans) == 1
        record('sentence-boundary', dict(optimizer_steps=2, first_sentence_A=True,
            scans=scans, old_choice_gradients='all None', batch_perception_reachable=True,
            retained_traversals=['R','A'], seeded=False))
    finally:
        model.End()
