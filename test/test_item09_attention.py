"""Attention ownership, native grammar identities and the pre-split checkpoint."""
import torch

from checkpoint_migrations import OPTIMIZER_PARAM_NAMES_KEY, migrate_attention_checkpoint


def test_attention_is_the_only_registered_router_and_network_owner():
    from test_item11_joint_candidates import student
    from Attention import Attention
    from LocalLearning import LocalLearningSession
    m = student()
    try:
        a = m.attention
        assert isinstance(a, Attention)
        assert a.router.operation_layer is m._stm_reducer()
        assert not hasattr(m, 'attention_network')
        assert not hasattr(m, 'languageSpace')
        assert not hasattr(m.symbolSpace, 'languageLayer')
        assert not hasattr(m.symbolSpace, 'languageSpace')
        assert m.symbolSpace.syntacticLayer is a.syntax['SS']
        assert not any('syntacticLayer' in k for k in m.state_dict())
        assert not hasattr(LocalLearningSession, 'terminal_targets')
        names = [name for name, module in m.named_modules(remove_duplicate=False)
                 if module is a.router or module is a.network]
        assert names == ['attention.router', 'attention.network']
        assert not any('generate_embedding' in k or 'feature_projection' in k
                       for k in a.router.state_dict())
        speech = a.control.parts_of_speech
        alloc = speech.owner._concept_allocator
        assert speech.arguments and speech.operations
        for name, identity in speech.concepts.items():
            assert alloc.formal_arguments[name] == identity
            assert alloc.order_of(identity) == 1
        for name in speech.operations:
            identity = speech.seats[name].concept
            assert alloc.operator_concepts[name] == identity
            assert alloc.order_of(identity) == 2
    finally:
        m.End()


def test_pre_attention_checkpoint_preserves_the_live_rows_and_optimizer_names():
    from test_item11_joint_candidates import student
    m = student()
    try:
        current = m.state_dict()
        old = {}
        prefixes = [('attention.syntax.CS.', 'conceptualSpaces.2.syntacticLayer.'),
                    ('attention.syntax.SS.', 'symbolSpace.subspace.syntacticLayer.'),
                    ('attention.network.', 'attention_network.'),
                    ('attention.control.', 'symbolSpace.languageSpace.'),
                    ('attention.router.', 'symbolSpace.subspace.languageLayer.'),
                    ('symbolSpace.subspace.layers.0.', 'symbolSpace.subspace.layers.1.'),
                    ('symbolSpace.subspace.layers.1.', 'symbolSpace.subspace.layers.2.')]
        for key, value in current.items():
            key = next((dst + key[len(src):] for src, dst in prefixes if key.startswith(src)), key)
            old[key] = value
        base = 'symbolSpace.subspace.languageLayer.operation_layer.chooser.'
        chooser = m._stm_reducer().chooser
        keep = list(chooser.legacy_inverse)
        count = m.attention.control._generate_choices
        menu = old[base + 'menu_embedding']
        head = old[base + 'menu_head'].clone()
        old[base + 'menu_embedding'] = menu[:len(menu)-len(keep)].clone()
        legacy = menu.new_empty(count, menu.size(1)).normal_()
        suffix = head.new_empty(count, head.size(1)).normal_()
        old[base + 'generate_embedding'] = legacy
        old[base + 'feature_projection.weight'] = torch.randn(3, 8)
        old[base + 'menu_head'] = torch.cat((head[:len(head)-len(keep)], suffix))
        for key, value in list(old.items()):
            if key.startswith(base):
                old[key.replace('languageLayer', 'layers.0')] = value
        name = base + 'tool_embedding'
        saved = {'state_dict': old, OPTIMIZER_PARAM_NAMES_KEY: [{'name': name}]}
        result = migrate_attention_checkpoint(saved, m)
        assert saved[OPTIMIZER_PARAM_NAMES_KEY][0]['name'] == name
        assert result[OPTIMIZER_PARAM_NAMES_KEY][0]['name'] == 'attention.router.operation_layer.chooser.tool_embedding'
        assert set(result['state_dict']) == set(current)
        m.load_state_dict(old, strict=True)
        assert torch.equal(chooser.menu_embedding, torch.cat((old[base+'menu_embedding'], legacy[keep])))
        assert torch.equal(chooser.menu_head, torch.cat((head[:len(head)-len(keep)], suffix[keep])))
        m.load_state_dict(m.state_dict(), strict=True)
    finally:
        m.End()


def test_coactivation_fullgraph_handles_overlaps_empty_lanes_and_bind_seats():
    from CognitiveState import CognitiveState
    from MTMSuperposition import MTMIdentitySuperposition
    sup = MTMIdentitySuperposition(batch_size=2, max_chains=3, max_participants=3)
    field = torch.zeros(2, 6, 2)
    field[0, 0, 0] = 1.
    field[0, 3, 1] = .75
    cog = CognitiveState.from_open(field, bind_slots=2)
    step = torch.compile(sup.coactivate_at_summit, backend='eager', fullgraph=True)
    assert torch.equal(step(cog).symbols, cog.symbols)
    sup.chain_active[0, :2] = True
    sup.part_valid[0, :2] = True
    sup.part_concept_row[0, :2] = torch.tensor([[0, 2, -1], [2, 3, 99]])
    sup.part_mass[0, :2] = 1.
    sup.chain_bind_seat[0, 1] = 1
    cog.bind_slice[0, 1, 1] = 1.
    out = step(cog)
    assert out.symbols[0, 2].tolist() == [1., 1.]
    assert out.symbols[0, 3].tolist() == [0., 1.]
    assert torch.equal(out.symbols[1], cog.symbols[1])
    assert not cog.symbols[0, 2].any()


def test_model_does_not_read_its_compatibility_properties():
    """Keep aliases available to external callers during curriculum migration."""
    import ast
    from pathlib import Path
    import Models
    tree = ast.parse(Path(Models.__file__).read_text())
    retired = {'languageSpace', 'attention_network'}
    reads = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr in retired:
            reads.append(node.lineno)
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id in ('getattr', 'hasattr') and len(node.args) >= 2
                and isinstance(node.args[1], ast.Constant) and node.args[1].value in retired):
            reads.append(node.lineno)
    assert not reads


def test_migrated_bin_modules_do_not_read_compatibility_aliases():
    """Phase 3 ratchet for the 12 modules migrated onto attention.control/network,
    plus GraphPump, GraphTree and SentenceAttends (zero languageSpace reads)."""
    import ast
    from pathlib import Path
    bin_dir = Path(__file__).resolve().parents[1] / 'bin'
    migrated = (
        'Assessment.py', 'Comprehension.py', 'Extension.py', 'FragmentRead.py',
        'Generative.py', 'HeldConcepts.py', 'MLXTraining.py', 'ModelAttention.py',
        'Output.py', 'OutputOccurrences.py', 'PumpExport.py', 'ReadingMemory.py',
    )
    no_language_space = ('GraphPump.py', 'GraphTree.py', 'SentenceAttends.py')
    retired = {'languageSpace', 'attention_network'}
    hits = []
    for name in migrated:
        tree = ast.parse((bin_dir / name).read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr in retired:
                hits.append((name, node.lineno, node.attr))
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                    and node.func.id in ('getattr', 'hasattr') and len(node.args) >= 2
                    and isinstance(node.args[1], ast.Constant) and node.args[1].value in retired):
                hits.append((name, node.lineno, node.args[1].value))
    for name in no_language_space:
        tree = ast.parse((bin_dir / name).read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr == 'languageSpace':
                hits.append((name, node.lineno, node.attr))
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                    and node.func.id in ('getattr', 'hasattr') and len(node.args) >= 2
                    and isinstance(node.args[1], ast.Constant) and node.args[1].value == 'languageSpace'):
                hits.append((name, node.lineno, node.args[1].value))
    assert not hits, f'compatibility alias reads remain: {hits}'
