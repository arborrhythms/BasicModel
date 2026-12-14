"""Reference resolution is a write operation, including checkpoint restoration."""
from types import SimpleNamespace
import torch
from ReferentCodes import ReferentCodes


def test_long_chain_retraction_cycle_and_retargeting(monkeypatch):
    import ReferentCodes as module
    ties = ReferentCodes({cid: (cid + 1, 300) for cid in range(1, 25)})
    ties[40] = (('sym', 9), 23)
    names = torch.tensor([40, 1, 20, 25, 1000])
    with monkeypatch.context() as guard:
        def forbid(*args):
            raise AssertionError('a query tried to interpret a link')
        guard.setattr(module, '_target', forbid)
        assert ties.resolve(names).tolist() == [25, 25, 25, 25, 1000]
    ties[25] = (15, 300)
    assert ties.resolve(names).tolist() == [-1, -1, -1, -1, 1000]
    del ties[15]
    assert ties.resolve(names).tolist() == [15, 15, 15, 15, 1000]
    ties.update({15: (16, 300), 24: (24, 300)})
    assert ties.resolve(names).tolist() == [24, 24, 24, 24, 1000]
    ties.clear()
    assert torch.equal(ties.resolve(names), names)


def test_resolved_references_share_both_lanes_without_walking(monkeypatch):
    from Extension import ConceptSet, _referent_profile, restrict
    from FieldProjection import inventory
    from symbol_fixtures import readable
    from test_cs_sparse_weights import _cs, _mint_row

    cs = _cs(nS=64, order=2)
    readable(cs, *[_mint_row(cs, 0, cid) for cid in range(101, 114)])
    ties = cs._concept_allocator.identity
    ties.update({cid: (cid + 1, 300) for cid in range(101, 112)})
    def forbid(*args):
        raise AssertionError('read a symbol link at query time')
    monkeypatch.setattr(cs, 'symbol_identity', forbid)
    aliases = ConceptSet(torch.tensor([101, 109]), torch.tensor([[.75, .25], [.5, .5]]))
    profile = _referent_profile(cs, aliases, inventory(cs))
    terminal = torch.tensor([112])
    assert profile.aligned(terminal).tolist() == [[.75, .5]]
    def judgment():
        source = ConceptSet(torch.tensor([101]), torch.tensor([[1., 0.]]))
        target = ConceptSet(terminal, torch.tensor([[1., 0.]]))
        return restrict(cs, source, target, 'referentialIdentity').values
    assert judgment().tolist() == [[1., 0.], [1., 0.]]
    ties[108] = (113, 300)
    assert judgment().tolist() == [[0., 1.], [0., 1.]]
    ties[108] = (101, 300)
    assert not judgment().any()
    ties[108] = (9999, 300)
    assert not judgment().any()


def test_checkpoint_rebuilds_terminal_codes(tmp_path):
    from test_structural_checkpoint import _two_orders, _model_with
    source = _two_orders()
    names = [source.new_concept() for _ in range(4)]
    a, b, c, d = names
    source.identity.update({a: (b, d), b: (c, d)})
    def model(alloc):
        return _model_with(SimpleNamespace(_concept_allocator=alloc), SimpleNamespace())
    path = tmp_path / 'terminal.ckpt'
    model(source).save_weights(path)
    target = _two_orders()
    target.identity[a] = (d, b)
    assert target.identity.resolve(torch.tensor([a])).item() == d
    assert model(target).load_weights(path)
    assert target.identity.resolve(torch.tensor(names)).tolist() == [c, c, c, d]
