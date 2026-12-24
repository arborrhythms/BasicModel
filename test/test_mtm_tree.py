"""A lane's MTM links attach to the graph for one pump tick."""
import torch
from CognitiveState import CognitiveState
from ConceptGeometry import Geometry
from MTMSuperposition import MTMIdentitySuperposition


def linked():
    sup = MTMIdentitySuperposition(batch_size=2, max_chains=3, max_participants=3)
    sup.chain_active[0, :2] = True
    sup.part_valid[0, :2] = True
    sup.part_concept_row[0, :2] = torch.tensor([[5, 0, -1], [0, 2, 99]])
    sup.part_mass[0, :2] = torch.tensor([[1., .5, 1.], [1., 1., 1.]])
    sup.chain_bind_seat[0, 1] = 0
    return sup


def test_cross_order_return_precedes_choice_and_does_not_cascade():
    sup = linked()
    cog = CognitiveState.from_open(torch.zeros(2, 6, 2), bind_slots=1)
    cog.symbols[:, 5, 0] = 1.
    cog.bind_slice[:, 0, 1] = .75
    expected = sup.coactivate_at_summit(cog)
    tree = sup.attach(cog)
    out = tree.ascend(cog)
    assert torch.equal(out.symbols, expected.symbols)
    assert out.symbols[0, 0].tolist() == [.5, .75]
    assert out.symbols[0, 2].tolist() == [0., .75]
    assert torch.equal(out.symbols[1], cog.symbols[1])
    assert not cog.symbols[:, 0].any()


def test_downward_request_uses_tick_entry_links_and_one_expansion():
    from GraphPump import summon
    sup = linked()
    geom = Geometry(torch.tensor([0, 2, 5, 5]), torch.tensor([True, True, True, False]),
                    torch.tensor([0, 4, 1, 4, 4, 2]))
    field = torch.rand(6, 2, 2)
    tree = sup.attach(CognitiveState.from_open(field.transpose(0, 1)))
    sup.part_mass.zero_()
    sup.part_concept_row.zero_()
    request = torch.zeros(2, 4, 2)
    request[:, 2, 1] = 1.
    request[:, 3, 0] = 1.  # padding
    live = torch.ones(2, dtype=torch.bool)
    def step(request, live):
        return summon(field, request, geom, live, tree=tree)
    run = torch.compile(step, backend='eager', fullgraph=True)
    result, named = run(request, live)
    expected, _ = summon(field, request, geom, live)
    expected[0, 0, 0, 1] = .5
    assert named.all() and torch.equal(result, expected)
    assert not result[2].any()  # no same-tick second hop
    assert torch.equal(run(request, ~live)[0].squeeze(2), field)
    assert torch.equal(run(request * 0, live)[0].squeeze(2), field)


def test_live_tree_shares_one_attachment_without_another_pump(tmp_path, monkeypatch):
    from Assessment import begin_echo_lesson
    from test_item18_expect import lesson
    from test_item17_places import nominate
    from MTMSuperposition import MTMTree
    import GraphPump
    monkeypatch.setenv('BASICMODEL_MTM_TREE', '1')
    model = lesson(tmp_path, monkeypatch, 'look enqueue act done',
                   architecture_overrides={'fourCortices': 'true'})
    try:
        begin_echo_lesson(model, include_act=True)
        model.eval()
        nominate(model, ('alpha',))
        events = []
        def watch(owner, name):
            original = getattr(owner, name)
            def traced(*args, **kwargs):
                events.append((name, args[0] if owner is MTMTree else None))
                return original(*args, **kwargs)
            monkeypatch.setattr(owner, name, traced)
        watch(GraphPump, 'cognize')
        watch(MTMTree, 'ascend')
        watch(model, 'Summit')
        watch(MTMTree, 'descend')
        watch(GraphPump, 'imagine')
        watch(model.mtm, 'summit_coactivate')
        model.understand(model.inputSpace.prepInput(['alpha']))
        assert len(events) >= 10
        assert [name for name, _ in events] == [
            'cognize', 'ascend', 'Summit', 'descend', 'imagine'] * (len(events) // 5)
        for at in range(0, len(events), 5):
            assert events[at+1][1] is events[at+3][1]
    finally:
        model.End()
