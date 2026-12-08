"""Stage 1 tests: learned chooser legality, loop context, and safe illegal no-ops."""
import sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "bin") not in sys.path:
    sys.path.insert(0, str(ROOT / "bin"))


def _tiny_chooser(d_model=16):
    from Language import OperationSelectionLayer
    op_bin = torch.nn.Linear(2 * d_model, d_model, bias=False)
    op_un = torch.nn.Linear(d_model, d_model, bias=False)
    chooser = OperationSelectionLayer(d_model=d_model, ops=(op_bin,), unary_ops=(op_un,))
    # Menu layout: rules (0, 1), attend (2), done (3), enqueue (4), tree (5..8)
    n_tree = 4
    offset = chooser.chooser.n_copy
    tool_count = len(chooser.chooser.tool_embedding)
    # Use distinct rows so each menu column is scorable cleanly.
    chooser.chooser.extend(1 + n_tree, 0)
    look_rows = chooser._look_operator_rows + offset
    rows = [offset, offset + 1, int(look_rows[0]), int(look_rows[1]), tool_count, *(tool_count + 1 + i for i in range(n_tree))]
    chooser.configure_menu(
        rows=rows,
        look_columns=[2, 3],
        rule_columns=[0, 1],
        push_column=4,
        tree_columns=list(range(5, 5 + n_tree)),
    )
    return chooser


def test_learned_legality_allows_unmasked_ops_and_checkpoint_compat():
    from Attention import ComposeRounds
    chooser = _tiny_chooser(16)
    assert tuple(chooser.loop_context_proj.weight.shape) == (16, chooser.LOOP_CONTEXT_DIM)
    assert torch.equal(chooser.loop_context_proj.weight, torch.zeros_like(chooser.loop_context_proj.weight))

    # Strict load without loop_context_proj.weight succeeds.
    legacy = {k: v.clone() for k, v in chooser.state_dict().items() if k != "loop_context_proj.weight"}
    chooser.load_state_dict(legacy, strict=True)

    B = 2
    key = torch.zeros(B, 16)
    can_attend = torch.tensor([False, False])
    open_rows = torch.tensor([True, False])
    push_open = torch.tensor([False, False])
    tree_open = torch.zeros(B, 4, dtype=torch.bool)
    rules = torch.ones(B, 2, dtype=torch.bool)
    ctx = torch.tensor([
        [0., 0., 1., 0.125, 0., 1., 0.],
        [0., 0., 0., 0., 0., 0., 0.],
    ])

    rounds = ComposeRounds.empty(key, 4, 9)
    # Force row 0 to pick illegal 'attend' (0); row 1 is closed (open_rows=False -> forced done=1).
    replay = torch.tensor([0, 0])
    after, choice, rows, rule, push, tree = rounds.choose(
        chooser, key, can_attend,
        open_rows=open_rows, push_open=push_open, tree_open=tree_open,
        rules=rules, loop_context=ctx, learned_legality=True, replay_action=replay,
    )
    assert torch.isfinite(choice["logits"][0]).all()
    assert bool(choice["logits"][1, 1] > float("-inf")) and bool(torch.isinf(choice["logits"][1, 0]))
    assert not bool(rows.any())
    assert not bool(push.any())
    assert (rule == -1).all()
    assert (tree == -1).all()
    assert choice["failed"].tolist() == [True, False]
    assert after.closed.tolist() == [False, True]
    assert int(after.history.action[0, 0]) == 0
    assert int(after.history.action[0, 1]) == 1


def test_loop_context_receives_grad_and_reduces_illegal_prob():
    chooser = _tiny_chooser(16)
    opt = torch.optim.Adam(chooser.parameters(), lr=0.1)

    key = torch.zeros(2, 16)
    ctx = torch.tensor([
        [1., 0., 1., 0.0, 0., 0., 0.],   # attend is legal
        [0., 0., 1., 0.25, 1., 1., 0.],  # attend is illegal; done is right
    ])
    can_attend = torch.tensor([True, False])
    open_rows = torch.tensor([True, True])

    with torch.no_grad():
        init_probs = chooser.choose_look(
            key, can_attend, loop_context=ctx, learned_legality=True, open_rows=open_rows,
        )["logits"].softmax(-1)
    init_illegal = float(init_probs[1, 0])

    for _ in range(40):
        opt.zero_grad()
        out = chooser.choose_look(
            key, can_attend, loop_context=ctx, learned_legality=True, open_rows=open_rows,
        )
        probs = out["logits"].softmax(-1)
        # Encourage attend when words_left (row 0), penalize illegal attend when ~words_left (row 1)
        loss = -probs[0, 0].log() + 4.0 * probs[1, 0] - probs[1, 1].log()
        loss.backward()
        if chooser.loop_context_proj.weight.grad is not None:
            grad_norm = float(chooser.loop_context_proj.weight.grad.abs().sum())
        else:
            grad_norm = 0.0
        opt.step()

    assert grad_norm > 0.0
    with torch.no_grad():
        final_probs = chooser.choose_look(
            key, can_attend, loop_context=ctx, learned_legality=True, open_rows=open_rows,
        )["logits"].softmax(-1)
    assert float(final_probs[1, 0]) < init_illegal * 0.25
    assert float(final_probs[0, 0]) > float(final_probs[1, 0])


def test_forward_only_rule_stops_safely_when_inapplicable():
    from Language import OperationSelectionLayer

    class _BinOp(torch.nn.Module):
        def __init__(self, d):
            super().__init__()
            self.proj = torch.nn.Linear(2 * d, d, bias=False)

        def forward(self, left, right):
            return self.proj(torch.cat((left, right), dim=-1))

    chooser = OperationSelectionLayer(d_model=8, ops=(_BinOp(8),), unary_ops=(torch.nn.Linear(8, 8, bias=False),))
    x = torch.randn(1, 2, 8)
    depth = torch.tensor([1])
    _, _, routing = chooser(
        x,
        depth=depth,
        slots=torch.tensor([1]),
        active=torch.tensor([True]),
        only_rule=(torch.tensor([1]), torch.tensor([0])),
        closing=True,
    )
    assert bool(routing["stopped"].all())
    assert int(routing["kind"][0]) == 0
    assert torch.isfinite(routing["probability"]).all()


def test_an_illegal_operator_is_charged_whatever_minimal_wff_is(tmp_path):
    import xml.etree.ElementTree as ET
    import Language
    import util

    model_xml = ROOT / "data" / "model.xml"
    model_xsd = ROOT / "data" / "model.xsd"
    xml_text = model_xml.read_text(encoding="utf-8")
    xsd_text = model_xsd.read_text(encoding="utf-8")
    assert "<learnedLegality>true</learnedLegality>" in xml_text
    assert 'name="learnedLegality"' in xsd_text

    def configured(minimal, cost):
        root = ET.fromstring(xml_text)
        arch = root.find("architecture")
        arch.find("minimalWFF").text = minimal
        arch.find("operatorCost").text = cost
        path = tmp_path / f"model-{minimal}-{cost}.xml"
        ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)
        util.init_config(path=str(path), defaults_path=str(model_xml))

    # The default has minimalWFF 0: no answer pays for its length, and an
    # illegal operator pays a quarter of the declared cost.
    util.init_config(path=str(model_xml), defaults_path=str(model_xml))
    try:
        declared = Language.configured_operator_cost()
        assert declared > 0 and Language.configured_minimal_wff() == 0.0
        assert float(Language.answer_length_cost(torch.tensor([64.]), 64)[0]) == 0.0
        assert Language.illegal_operator_cost() == 0.25 * declared
        for minimal, full in (("0", 0.0), ("8", 2.0)):
            configured(minimal, "2")
            assert float(Language.answer_length_cost(torch.tensor([64.]), 64)[0]) == full
            assert Language.illegal_operator_cost() == 0.5
    finally:
        util.init_config(path=str(model_xml), defaults_path=str(model_xml))
