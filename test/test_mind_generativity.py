"""Measured generativity; failure rates are evidence, not hidden assertions."""
import json

import torch

from Memory import LTM0
from Meaning import ConceptualMeaning
from MemoryIndex import unfold_idea
from test_prepared_answer_boundary import _native_answer_model


def test_current_grammar_recovery_by_depth_training_and_chain_length(tmp_path):
    """Keep old ideas fixed while the current shared generate choice learns.

    The local session teaches it (choice_target, as a generation lesson does):
    a leaf's idea stops at its code, a composed one splits by the operator that
    made it. The operator's own inverse is tied to its forward weights, so its
    round trip is exact at every update and leaves it no error to learn from.

    No original tree is supplied to the unfold. The observations include null
    results; this is not a claim of learned generativity or held-out utility.
    """
    torch.manual_seed(946)
    model = _native_answer_model(tmp_path, True)
    language = model.attention.control
    try:
        op_index = list(language._generate_binary_names).index('change')
        op = language._generate_binary_ops[op_index]
        # Unallocated rows no longer invent distinct word codes. Populate
        # the five leaves with actual forms through the existing admission.
        from test_definition_rows import admit
        admitted=[admit(model,form) for form in ('a','b','c','d','e')]
        from Queries import _basis
        basis = _basis(model._concept_owner()).detach().clone()
        from Queries import _existing_row
        rows=torch.tensor([_existing_row(model._concept_owner(),('sym',item[1])) for item in admitted])
        model._concept_owner().prime_seen(rows)
        leaves = basis[rows]
        basis=leaves
        assert len(leaves) == 5 and bool((torch.pdist(leaves) > 0).all())
        records = []
        for length in (1, 2, 3, 5):
            value = leaves[length - 1:length]
            operations = (('code', length - 1),)
            for code in reversed(range(length - 1)):
                value = op.compose(leaves[code:code + 1], value)
                operations = (('binary', op_index), ('code', code), *operations)
            store = LTM0(leaves.shape[-1], capacity=1)
            row = store.append_meaning(ConceptualMeaning.from_description(value[0]))
            records.append((length, store, row, operations))
        from LocalLearning import choice_target
        chooser = language._tree_layer(2).chooser
        optimizer = model.getOptimizer(lr=.001)
        held = {name: p.detach().clone() for name, p in chooser.named_parameters()}
        costs = []
        reports = []
        for update in range(9):
            if update in (0, 1, 8):
                for length, store, row, expected in records:
                    recovered = unfold_idea(language, basis, store.slots[row, 0], 32,
                        activation=model._concept_owner().priming_weights)
                    exact_codes = recovered['codes'] == tuple(range(length))
                    reports.append(dict(depth=length - 1, chain_length=length, updates=update,
                        code_recovery=float(exact_codes and recovered['complete']),
                        derivation_recovery=float(recovered['complete'] and recovered['operations'] == expected),
                        completed=recovered['complete'], work=recovered['spent']))
            if update == 8:
                break
            optimizer.clear()
            left, right = leaves[:-1], leaves[1:]
            parent = op.compose(left, right)
            # The meaning action reverses with its context; free stored
            # reads above still receive only the candidate bank.
            children = op.reverse_blocks(parent, right)
            round_trip = sum(float((child - target).square().mean())
                             for child, target in zip(children, (left, right)))
            assert round_trip < 1e-10
            values = torch.cat((leaves, parent))
            # The last generate action stops at the code (GrammarLessons).
            stop = len(language._generate_binary_ops) + len(language._generate_unary_ops)
            target = torch.tensor([stop] * len(leaves) + [op_index] * len(parent))
            _, logits = language.choose_generate(language.inverse_scores(values), return_logits=True)
            costs.append(float(torch.nn.functional.cross_entropy(logits, target)))
            residual = torch.nn.functional.one_hot(target, logits.shape[1]).to(logits) - logits.softmax(-1)
            choice_target(chooser, values, language.inverse_rows(), residual, optimizer.q, generation=True)
            assert any(bool(change.any()) for group in optimizer.changes.values() for change in group.values())
            optimizer.commit()
        print('costs', costs)
        # Every update's proposals moved the shared choice, and it costs less.
        assert any(not torch.equal(held[name], p) for name, p in chooser.named_parameters())
        assert costs[-1] < costs[0]
        print('[mind-generativity] ' + json.dumps(reports, sort_keys=True))
        assert len(reports) == 12 and all(row['work'] <= 32 for row in reports)
        assert all(0 <= row['derivation_recovery'] <= row['code_recovery'] <= 1 for row in reports)
        # Composed ideas stay off-codebook. Quantization is idempotent on a code.
        for code, leaf in enumerate(leaves):
            assert int((basis - leaf).square().sum(-1).argmin()) == code
        composed = op.compose(leaves[0:1], leaves[1:2]).detach()
        assert not bool(torch.isclose(basis, composed, atol=1e-6).all(-1).any())
    finally:
        model.End()
        model.symbolSpace.soft_reset()
        torch._dynamo.reset()
