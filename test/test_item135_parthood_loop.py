"""Parthood infrastructure and unscripted chooser measurement on pure ``bbe8d6bca9``
(item 1.35; Alec, 2026-12-08).

Certifies two things with zero custom ``bin/`` comparison heads or operator-aware
``imagine`` hacks:
1. ``imagine``, ``conceptualize``, ``cognize``, and ``think`` project STM contents
   and composed ``BUFFER`` points (from ``Ops.intersection`` / ``Ops.union``)
   without inspecting which operator produced them.
2. When the compose chooser is left unscripted (no ``replay_action``) on parthood
   questions trained via ``pretrain_to_age.teach`` and scored via
   ``Assessment.assess_math_examples`` / ``Output.intensity``, measure which
   operators the chooser actually picks and whether it learns parthood without
   ``isPart()``.
"""
from collections import Counter
from types import SimpleNamespace

import torch

from Memory import STMChunks as C
import parthood_fixtures as P


def _looks_pipeline(model):
    from SentenceAttends import AttendBuffer, LookInputs, Attends
    looks = P.looks_of(model)
    looks._visualize_entry = lambda readings: Attends._visualize_entry(looks, readings)
    looks._field_step = lambda name, sel, stm, inp, buf: Attends._field_step(looks, name, sel, stm, inp, buf)
    return looks, AttendBuffer, LookInputs


def test_imagine_conceptualize_cognize_and_think_project_without_operator_knowledge(tmp_path, monkeypatch):
    """On pure ``bbe8d6bca9``, ``imagine`` projects STM leaves to the attended
    buffer, ``conceptualize`` + ``cognize`` lift presences through ``order_zero``
    and order-1 ``wholes``/``parts``, and ``think`` projects composed
    ``BUFFER`` points onto occupied concept seats without inspecting STM
    operators."""
    from Layers import Ops
    from BasicPercepts import attended_capacity
    from symbol_fixtures import only_stated, weigh
    from taught_cut import install, taught_cut
    from test_cs_sparse_weights import _mint_row
    from test_item17_places import nominate
    from test_item18_expect import lesson

    rules = 'look done enqueue act dequeue apply conceptualize visualize parts wholes cognize intersection union part'
    model = install(lesson(tmp_path, monkeypatch, rules), taught_cut())
    try:
        nominate(model, ('alpha', 'beta'))
        r_alpha, r_beta = P.word_rows(model)
        owner = model._concept_owner()
        oz_count = owner.order_zero.nOutput
        looks, AttendBuffer, LookInputs = _looks_pipeline(model)
        width = int(model.conceptualSpace.stm._init_concept_dim)
        cap = attended_capacity()

        def visualize_concept_field(row_id):
            lit, strength = looks._visualize_entry(P.entry([row_id], cap))
            current = torch.zeros(1, int(owner.nVectors), 2)
            inputs = LookInputs.of(None, None, None, current, None, None, None, None)
            buf = AttendBuffer(torch.tensor([-1]), lit, strength, None)
            inputs, buf = looks._field_step('conceptualize', torch.tensor([True]), None, inputs, buf)
            return lit, strength, inputs

        lit_a, str_a, inp_a = visualize_concept_field(r_alpha)
        _, _, inp_b = visualize_concept_field(r_beta)
        act_a = inp_a.current[0, :oz_count, 0].detach()
        act_b = inp_b.current[0, :oz_count, 0].detach()
        c_alpha = owner.concept_of_basic_percept(r_alpha)
        c_beta = owner.concept_of_basic_percept(r_beta)
        assert c_alpha is not None and c_beta is not None and c_alpha != c_beta
        assert float(act_a[c_alpha]) > 0.0 and float(act_b[c_beta]) > 0.0

        # Add an order-1 concept over {c_alpha, c_beta}; cognize() lifts and projects it.
        both_row = _mint_row(owner, 1, 9201)
        weigh(owner, owner.add_concept_edge(both_row, c_alpha), 1.0)
        weigh(owner, owner.add_concept_edge(both_row, c_beta), 1.0)
        only_stated(owner._concept_allocator.layer(0), both_row)

        joint_entry = P.entry([r_alpha, r_beta], cap)
        lit_ab, str_ab = looks._visualize_entry(joint_entry)
        inputs_ab = LookInputs.of(None, None, None, torch.zeros(1, int(owner.nVectors), 2), None, None, None, None)
        buf_ab = AttendBuffer(torch.tensor([-1]), lit_ab, str_ab, None)
        inputs_ab, buf_ab = looks._field_step('conceptualize', torch.tensor([True]), None, inputs_ab, buf_ab)
        inputs_ab, _ = looks._field_step('cognize', torch.tensor([True]), None, inputs_ab, buf_ab)
        assert float(inputs_ab.current[0, both_row, 0].detach()) > 0.0

        # think() projects an un-named STM root's BUFFER vector (e.g. Ops.intersection / Ops.union
        # of two concept vectors) onto concept seats without inspecting OPERATOR.
        vec_a = owner.similarity_codebook.lookup_rows([c_alpha])
        vec_b = owner.similarity_codebook.lookup_rows([c_beta])
        vec_union = Ops.union(vec_a, vec_b)
        stm = C.empty(1, 8, width, percepts=cap)
        stm, _ = C.deposit(stm, vec_union, torch.tensor([True]), order=0)
        inputs_apply = LookInputs.of(None, None, None, torch.zeros(1, int(owner.nVectors), 2), None, None, None, None)
        inputs_apply, _ = looks._field_step('apply', torch.tensor([True]), stm, inputs_apply, buf_ab)
        assert torch.isfinite(inputs_apply.current).all()
        assert float(inputs_apply.current[0, :oz_count].detach().abs().max()) > 0.0
    finally:
        model.End()


def test_unscripted_chooser_attempts_parthood_questions(tmp_path, monkeypatch):
    """Run the real compose chooser (no ``replay_action``) on balanced parthood
    questions trained via ``pretrain_to_age.teach`` and scored via
    ``Assessment.assess_math_examples`` / ``Output.intensity``. Records and prints
    chosen operators, ``Output.intensity`` predictions, and accuracy."""
    from dataclasses import dataclass, replace
    from Assessment import assess_math_examples
    from pretrain_to_age import teach
    from taught_cut import install, taught_cut
    from test_item17_places import nominate
    from test_item18_expect import lesson

    @dataclass(frozen=True)
    class _Case:
        task: str
        text: str
        answer: object
        prompt: str | None = None
        context: tuple = ()

    rules = 'look done enqueue act dequeue apply conceptualize visualize parts wholes cognize intersection union part'
    model = install(lesson(tmp_path, monkeypatch, rules), taught_cut())
    try:
        words = ('ab', 'cd', 'ef', 'gh')
        nominate(model, words)

        chooser = model._stm_reducer()
        choose_look = chooser.choose_look
        bin_names = [r.method_name for r in model.attention.control._compose_binary_rules]
        un_names = [r.method_name for r in model.attention.control._compose_unary_rules]
        tree_names = model.attention.control.TREE_OPERATORS
        op_counts = Counter()

        def spy_choose(key, can_look, **options):
            res = choose_look(key, can_look, **options)
            act_id = int(res['action'][0])
            if act_id == 0:
                op_counts['look'] += 1
            elif act_id == 1:
                op_counts['done'] += 1
            elif bool(res['push'][0]):
                op_counts['enqueue'] += 1
            elif int(res['tree'][0]) >= 0:
                op_counts[f"tree:{tree_names[int(res['tree'][0])]}"] += 1
            elif int(res['rule'][0]) >= 0:
                r = int(res['rule'][0])
                name = bin_names[r] if r < chooser.r_reduce else un_names[r - chooser.r_reduce]
                op_counts[f"rule:{name}"] += 1
            else:
                op_counts[f"other:{act_id}"] += 1
            return res

        monkeypatch.setattr(chooser, 'choose_look', spy_choose)

        # Balanced parthood pairs: true when word1 == word2, false when distinct.
        # Hold out ('cd', 'cd') and ('gh', 'cd') from training.
        held_out_pairs = {('cd', 'cd'), ('gh', 'cd')}
        all_cases = [_Case(task='parthood', text=f'{a} {b}', answer=float(a == b)) for a in words for b in words]
        positives = [c for c in all_cases if c.answer > 0.5 and tuple(c.text.split()) not in held_out_pairs]
        negatives = [c for c in all_cases if c.answer < 0.5 and tuple(c.text.split()) not in held_out_pairs][:len(positives)]
        train_cases = positives + negatives
        test_cases = [c for c in all_cases if tuple(c.text.split()) in held_out_pairs]

        before_train = assess_math_examples(model, train_cases)
        before_test = assess_math_examples(model, test_cases)

        before_ops = dict(op_counts)
        op_counts.clear()
        optimizer = model.getOptimizer(lr=0.003)
        supervised = [replace(c, answer=torch.tensor([[c.answer]])) for c in train_cases]
        for _ in range(4):
            teach(model, supervised, optimizer)

        practice_ops = dict(op_counts)
        op_counts.clear()
        after_train = assess_math_examples(model, train_cases)
        after_test = assess_math_examples(model, test_cases)

        def _metrics(records):
            vals = [r.get('returned') for r in records]
            finite_vals = [v for v in vals if v is not None]
            thresh_acc = sum(
                1 for r in records
                if r.get('returned') is not None and ((r['returned'] > 0.5) == (r['expected'] > 0.5))
            ) / max(1, len(records))
            exact_acc = sum(1 for r in records if r['correct']) / max(1, len(records))
            return dict(n=len(records), returned=finite_vals, thresh_acc=thresh_acc, exact_acc=exact_acc)

        summary = dict(
            before_train=_metrics(before_train),
            before_test=_metrics(before_test),
            before_ops=before_ops, practice_ops=practice_ops,
            after_train=_metrics(after_train),
            after_test=_metrics(after_test),
            eval_ops=dict(op_counts),
        )
        print('UNSCRIPTED_CHOOSER_PARTHOOD:', summary)
        assert summary['after_train']['n'] == len(train_cases)
        for split in ('before_train', 'before_test', 'after_train', 'after_test'):
            values = summary[split]['returned']
            assert len(values) == summary[split]['n']
            assert all(isinstance(v, float) and torch.isfinite(torch.tensor(v)) for v in values)
    finally:
        model.End()


def test_dark_word_imagine_lights_all_words_across_fresh_builds(tmp_path, monkeypatch):
    """Across fresh model builds with the ``2.0 ** -44`` norm sub-floor, every
    nominated word in ``parthood_fixtures.WORDS`` lights above 0.5 under
    ``imagine`` with zero dark words."""
    for idx in range(3):
        sub = tmp_path / f'build_{idx}'
        sub.mkdir()
        model, lit_rows, dark = P.world_model(sub, monkeypatch)
        try:
            assert not dark, f"unexpected dark words in build {idx}: {dark}"
            assert len(lit_rows) == len(P.WORDS)
        finally:
            model.End()
