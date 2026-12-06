"""``interpret`` is left uncompiled until ``done`` (Alec, 2026-12-06: the
words "are words still: an interpret node sits above each, uncompiled";
"the WFF is not compiled/reduce until the end"). A round that takes it makes
its node above the node the ``push`` left and computes nothing: the node
holds what is under it. The tree is computed once, when the rounds end."""
import torch

from Memory import STMChunks as C


def test_interpret_makes_its_node_in_the_loop_and_is_computed_at_done(tmp_path, monkeypatch):
    from Interpret import InterpretLayer
    from SentenceLooks import Looks
    from reading_fixtures import take_offered_rules
    from taught_cut import install, taught_cut
    from test_item18_expect import lesson, read
    cut = taught_cut()
    model = install(lesson(tmp_path, monkeypatch, 'attend push symbolize interpret'), cut)
    try:
        take_offered_rules(model, monkeypatch)
        language = model.languageSpace
        local = [rule.method_name for rule in language._compose_unary_rules].index('interpret')
        one = torch.zeros(1, dtype=torch.long)
        concept = int(language.operator_concept(one + 2, one + local)[0])
        assert concept >= 0
        events, trees = [], []
        forward, choose_round, end = InterpretLayer.forward, Looks._choose_round, Looks.end

        def computed(self, *args, **kwargs):
            events.append('interpret')
            return forward(self, *args, **kwargs)

        def recorded(self, state, rounds, inputs, held_stack, *args, **kwargs):
            events.append('round')
            trees.append(held_stack)
            return choose_round(self, state, rounds, inputs, held_stack, *args, **kwargs)

        def ended(self):
            result = end(self)
            trees.append(self._stack())
            return result
        monkeypatch.setattr(InterpretLayer, 'forward', computed)
        monkeypatch.setattr(Looks, '_choose_round', recorded)
        monkeypatch.setattr(Looks, 'end', ended)
        with torch.no_grad():
            read(model, 'alpha gamma beta')
        last = len(events) - 1 - events[::-1].index('round')
        assert 'interpret' not in events[:last], 'interpret was computed inside the loop'
        assert 'interpret' in events[last:], 'the tree was not computed at done'
        # Its nodes were made in the loop, each above a leaf, holding what
        # is under it.
        tree = trees[-2]
        nodes = (C.held(tree)[0] & (tree[C.OPERATOR][0] == concept)).nonzero().flatten().tolist()
        assert len(nodes) == 3
        for node in nodes:
            left, right = tree[C.CHILDREN][0, node].tolist()
            assert left >= 0 and right < 0
            assert torch.equal(tree[C.BUFFER][0, node], tree[C.BUFFER][0, left])
    finally:
        model.End()
