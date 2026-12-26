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
    # Menu layout: rules (0, 1), look (2), done (3), enqueue (4), tree (5..8)
    n_tree = 4
    offset = chooser.chooser.n_copy
    tool_count = len(chooser.chooser.tool_embedding)
    # Use distinct rows so each menu column is scorable cleanly.
    chooser.chooser.extend(1 + n_tree)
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


def test_learned_legality_allows_unmasked_ops():
    from Attention import ComposeRounds
    chooser = _tiny_chooser(16)

    B = 2
    key = torch.zeros(B, int(chooser._menu_rows.shape[0]))
    can_look = torch.tensor([False, False])
    open_rows = torch.tensor([True, False])
    push_open = torch.tensor([False, False])
    tree_open = torch.zeros(B, 4, dtype=torch.bool)
    rules = torch.ones(B, 2, dtype=torch.bool)

    rounds = ComposeRounds.empty(key, 4, 9)
    # Force row 0 to pick illegal 'look' (0); row 1 is closed (open_rows=False -> forced done=1).
    replay = torch.tensor([0, 0])
    after, choice, rows, rule, push, tree = rounds.choose(
        chooser, key, can_look,
        open_rows=open_rows, push_open=push_open, tree_open=tree_open,
        rules=rules, learned_legality=True, replay_action=replay,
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


def test_the_words_left_row_teaches_attention_what_cannot_run():
    """Under learned legality nothing masks a look with no word left.
    Attention reads the words-left row of proprioception, and the credit
    of its choices teaches it there: the chance of the look that cannot
    run falls."""
    from AttentionNetwork import AttentionNetwork
    from CognitiveState import CognitiveState
    from Proprioception import rows, seated, width
    from LookNetwork import SharedEncoding
    chooser = _tiny_chooser(16)
    operators = int(chooser._menu_rows.shape[0])
    shared = SharedEncoding(4)
    attention = AttentionNetwork(shared, chooser, width=16)
    opt = torch.optim.Adam(attention.parameters(), lr=0.125)

    record = torch.zeros(2, width(operators))
    record[0, rows(operators)['words_left']] = 1.          # row 0 has a word left; row 1 has none
    state = CognitiveState.from_open(torch.zeros(2, 4, 2)).with_proprioception(seated(record))
    can_look = torch.tensor([True, False])
    open_rows = torch.tensor([True, True])

    def chances():
        scores = attention(state, None).scores
        return chooser.choose_look(scores, can_look, learned_legality=True, open_rows=open_rows)["logits"].softmax(-1)

    with torch.no_grad():
        init_illegal = float(chances()[1, 0])
    reached = 0.

    def step():
        nonlocal reached
        opt.zero_grad()
        probs = chances()
        # Encourage look when words are left (row 0), penalize the look
        # that cannot run (row 1), where done is right.
        loss = -probs[0, 0].log() + 4.0 * probs[1, 0] - probs[1, 1].log()
        loss.backward()
        # The proprioceptive record's own weights: dense, proprio_proj; under
        # Sigma/Pi the encoder's input stage, whose other inputs (the fields)
        # are zero here and pass nothing.
        entry = (attention.encoder.stages[0].parameters() if attention.use_sigma_pi
                 else (attention.proprio_proj.weight,))
        reached = max(reached, sum(float(p.grad.abs().sum()) for p in entry if p.grad is not None))
        opt.step()
        return loss.detach()

    from training_fixtures import train_to_plateau
    train_to_plateau(step, attention)
    assert reached > 0.0
    with torch.no_grad():
        final_probs = chances()
    assert not torch.equal(final_probs[0], final_probs[1])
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
