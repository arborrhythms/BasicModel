import torch
from Memory import STMChunks as C, OCCURRENCE, RELATION, SYMBOL
from STMParse import copy_pairs


def test_close_reads_physical_children_and_vine():
    s = list(C.empty(1, 3, 4))
    s[C.DEPTH][:] = 1
    s[C.VINE][0, 0] = 2
    s[C.HEADS][0, :3] = torch.tensor([[OCCURRENCE, 0], [OCCURRENCE, 1], [RELATION, 1]])
    s[C.OPERATOR][0, 2] = 42
    s[C.CHILDREN][0, 2] = torch.tensor([1, 0])
    def close(tree):
        return C.pairs(tree, 2), C.parse_roots(tree)
    pairs, roots = torch.compile(close, backend='eager', fullgraph=True)(tuple(s))
    assert pairs[0].tolist() == [[[OCCURRENCE, 1], [OCCURRENCE, 0]],
                                 [[SYMBOL, 42], [RELATION, 0]]]
    assert roots[0, 0].tolist() == [RELATION, 1]
    assert copy_pairs(pairs, roots, torch.arange(2), [8, 9], torch.tensor([1]))[0][0] == (
        (OCCURRENCE, 9), (OCCURRENCE, 8))


def test_scope_is_node_local():
    s = list(C.empty(1, 3, 4))
    s[C.DEPTH][:] = 2
    s[C.VINE][0, :2] = torch.tensor([4, 1])
    s[C.SCOPE][0, 0, 13] = 91
    scope = C.scope(s)
    scope[0, 0, :2] = torch.tensor([1023, 17])
    scope[0, 1, 13] = 27
    s = C.with_scope(s, scope)
    assert s[C.SCOPE][0, 1, :2].tolist() == [1023, 17]
    assert s[C.SCOPE][0, 4, 13] == 27
    assert s[C.SCOPE][0, 0, 13] == 91


def test_attention_owns_one_copy_and_mtm_settles_at_break():
    from test_item11_joint_candidates import student
    model = student()
    try:
        mtm = model.attention.mtm
        assert mtm is model.mtm is model._concept_owner().mtm
        assert model.attention.stm is model.stm
        assert model.stm._live_clause_state is model.stm._live_chunk_scope
        paths = [k for k, v in model.named_modules(remove_duplicate=False)
                 if v is mtm or v is model.stm]
        assert paths == ['attention.stm', 'attention.mtm']
        durable = model.ltm
        before = len(durable)
        with mtm.resident_ideas(model):
            working = mtm.ideas(model)
            assert working is model.symbolSpace.ltm_store and working is not durable
            point = torch.randn(working.nDim)
            working.append_idea(point, trust=1.)
            assert len(mtm.ideas(model)) == before + 1
            assert len(durable) == before
        assert mtm.ideas(model) is durable and len(durable) == before + 1
    finally:
        model.End()


def test_bind_uses_reserved_slot_and_survives_leaf_retirement():
    import ChunkJournal as j
    fresh = torch.tensor([[False, True]])
    source = j.open_bindings(fresh)
    scope = torch.zeros(1, 14, dtype=torch.long)
    scope[0, j.SOURCE] = -7
    scope[0, j.WORD] = 83
    source = j.bind_source(source, fresh, torch.tensor(2), torch.tensor([17]), scope)
    scope.zero_()
    points = torch.randn(1, 2, 4)
    lang = [None] * 22
    lang[1] = torch.zeros(1, 5, dtype=torch.long)
    lang[19:22] = points, source, torch.tensor([[0, 1]])
    frame, records, _ = j.close_bindings(lang, points)[19:22]
    assert source.shape == (1, 2, 14)
    assert records[0, 2, :3].tolist() == [83, 83, 17]
    assert records[0, 2, 12 + j.SOURCE - 2] == -7
    assert records[0, 2, 36] == 3
    assert torch.equal(frame[0, 2, :4], points[0, 1])
    assert frame[0, 1].count_nonzero() == 0


def test_parallel_unary_dependency_precedes_binary_at_close():
    pairs = torch.tensor([[[RELATION, 2], [OCCURRENCE, 1]],
                          [[SYMBOL, 8], [RELATION, 0]],
                          [[SYMBOL, 9], [OCCURRENCE, 0]]])
    result, head = copy_pairs(pairs, torch.tensor([[RELATION, 1]]), torch.arange(2),
                              [11, 12], torch.tensor([1]))
    assert result == [((SYMBOL, 9), (OCCURRENCE, 11)),
                      ((RELATION, 0), (OCCURRENCE, 12)),
                      ((SYMBOL, 8), (RELATION, 1))]
    assert head == (RELATION, 2)


def test_memory_only_migration_keeps_post_attention_layer_indices():
    from checkpoint_migrations import migrate_attention_checkpoint, OPTIMIZER_PARAM_NAMES_KEY
    layer = 'symbolSpace.subspace.layers.1.weight'
    saved = {'state_dict': {'stm.a': 1, 'mtm.b': 2, layer: 3},
             OPTIMIZER_PARAM_NAMES_KEY: [layer, 'mtm.b']}
    migrated = migrate_attention_checkpoint(saved, None)
    assert migrated['state_dict'] == {'attention.stm.a': 1, 'attention.mtm.b': 2, layer: 3}
    assert migrated[OPTIMIZER_PARAM_NAMES_KEY] == [layer, 'attention.mtm.b']
    assert migrate_attention_checkpoint(migrated, None) == migrated
