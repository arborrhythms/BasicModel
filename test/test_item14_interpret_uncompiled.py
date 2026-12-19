"""``interpret`` is left uncompiled until ``done`` (Alec, 2026-12-06: the
words "are words still: an interpret node sits above each, uncompiled";
"the WFF is not compiled/reduce until the end"). A round that takes it makes
its node above the node the ``enqueue`` left and computes nothing: the node
holds what is under it. The tree is computed once, when the rounds end."""
import pytest
import torch

from Memory import STMChunks as C


@pytest.mark.usefixtures('serial_loop')
def test_interpret_makes_its_node_in_the_loop_and_is_computed_at_done(tmp_path, monkeypatch):
    from SentenceAttends import Attends
    from reading_fixtures import take_named_rules
    from taught_cut import install, taught_cut
    from test_item18_expect import lesson, read
    cut = taught_cut()
    model = install(lesson(tmp_path, monkeypatch, 'look enqueue symbolize interpret'), cut)
    # Interpretation is a round's choice here, not forced at admission.
    model._concept_owner().interpret.mandatory = False
    try:
        # Each word is known before the sentence is read.
        from test_item17_places import nominate
        nominate(model, ('alpha', 'gamma', 'beta', 'alpha gamma beta'))
        take_named_rules(model, monkeypatch, ('symbolize', 'interpret'))
        language = model.languageSpace
        local = [rule.method_name for rule in language._compose_unary_rules].index('interpret')
        one = torch.zeros(1, dtype=torch.long)
        concept = int(language.operator_concept(one + 2, one + local)[0])
        assert concept >= 0
        import TreeEvaluation
        events, trees, at_done = [], [], []
        evaluate, choose_round, end = TreeEvaluation.evaluate, Attends._choose_round, Attends.end

        def evaluated(language, tree, **kwargs):
            events.append('evaluate')
            values, computed = evaluate(language, tree, **kwargs)
            at_done.append((tree, computed))
            return values, computed

        def recorded(self, state, rounds, inputs, held_stack, *args, **kwargs):
            events.append('round')
            trees.append(held_stack)
            return choose_round(self, state, rounds, inputs, held_stack, *args, **kwargs)

        # A tree of more than one root is computed at done by the batched
        # executor (RootExecution.RootExecutor, since 6061b04398): a node
        # is computed where a tick advanced it.
        from RootExecution import RootExecutor
        execute = RootExecutor.__call__

        def executed(self, field, tree, *args, **kwargs):
            events.append('evaluate')
            run = execute(self, field, tree, *args, **kwargs)
            advanced = torch.stack([tick.advanced for tick in run.history]).any(0)
            at_done.append((run.tree, advanced & (run.tree[C.OPERATOR] >= 0)))
            return run

        monkeypatch.setattr(TreeEvaluation, 'evaluate', evaluated)
        monkeypatch.setattr(RootExecutor, '__call__', executed)
        monkeypatch.setattr(Attends, '_choose_round', recorded)
        with torch.no_grad():
            read(model, 'alpha gamma beta')
        last = len(events) - 1 - events[::-1].index('round')
        assert 'evaluate' not in events[:last], 'the tree was computed inside the loop'
        assert 'evaluate' in events[last:], 'the tree was not computed at done'
        # Its nodes were made in the loop, each above the symbolize over a
        # leaf, holding what is under it; at done each is computed.
        tree, computed = at_done[-1]
        nodes = (C.held(tree)[0] & (tree[C.OPERATOR][0] == concept)).nonzero().flatten().tolist()
        assert len(nodes) == 3
        for node in nodes:
            left, right = tree[C.CHILDREN][0, node].tolist()
            assert left >= 0 and right < 0
            assert torch.equal(tree[C.BUFFER][0, node], tree[C.BUFFER][0, left])
            assert bool(computed[0, node])
    finally:
        model.End()
