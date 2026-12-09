"""Configurable chooser capacity without changing the default learned basin.

These are architecture/mechanism tests, not evidence of learned multistep
reasoning. Most exercise tiny standalone heads; checkpoint materialization
uses the real BasicModel methods without constructing a data pipeline.
"""

import os
import sys
import copy
import xml.etree.ElementTree as ET
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("BASICMODEL_DEVICE", "cpu")
os.environ.setdefault("MODEL_COMPILE", "eager")

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT / "bin") not in sys.path:
    sys.path.insert(0, str(_ROOT / "bin"))

import pytest
import torch
from torch import nn

import Language
from Language import MLPTransformChooser, make_transform_chooser
from Meaning import ConceptualMeaning

def _meaning():
    return ConceptualMeaning(torch.ones(3, 8), torch.ones(3, dtype=torch.bool))

from util import XMLConfig


def _linears(module):
    return [layer for layer in module.mlp if isinstance(layer, nn.Linear)]


# The rows of the one menu (item 1.4): the operators the tool table has no
# row for, the generate walk's choices, and the reader of a generate choice's
# features. They are empty or zero until the language space names its
# operators (MLPTransformChooser.extend) and draw nothing at construction.
# With them, the chooser's read of the tree in prefix order (TreeRead), sized
# when the grammar's seats are named and zero until taught.
MENU_STATE = ('menu_embedding', 'generate_embedding', 'menu_head', 'seat_match', 'flag_weight', 'prefix_projection',
              'feature_projection.weight')


def _assert_same_state(actual, expected):
    actual, expected = actual.state_dict(), expected.state_dict()
    assert [key for key in actual if key not in MENU_STATE] == list(expected)
    assert [key for key in actual if key in MENU_STATE] == list(MENU_STATE)
    for key in expected:
        assert torch.equal(actual[key], expected[key]), key
    for key in MENU_STATE:
        assert not actual[key].numel() or not actual[key].any(), key


@pytest.mark.parametrize("d_model", [4, 12])
def test_default_grammar_head_preserves_legacy_weights_rng_and_outputs(d_model):
    """Pin the pre-capacity-knob construction, not another new constructor."""
    torch.manual_seed(127)
    legacy = nn.Module()
    legacy.tool_embedding = nn.Parameter(torch.randn(3, 8) * 0.02)
    hidden = max(8, d_model)
    legacy.mlp = nn.Sequential(
        nn.Linear(2 * d_model + 16, hidden), nn.GELU(), nn.Linear(hidden, 1))
    with torch.random.fork_rng(devices=[]):
        legacy.what_projection = nn.Linear(41, 3, bias=False)
    nn.init.zeros_(legacy.what_projection.weight)
    # The reader of the budget's code starts at zero and draws nothing.
    legacy.budget_projection = nn.Module()
    legacy.budget_projection.weight = nn.Parameter(torch.zeros(hidden, 4))
    expected_rng = torch.random.get_rng_state().clone()

    torch.manual_seed(127)
    chooser = MLPTransformChooser(d_model=d_model, n_copy=1, n_op=2)
    _assert_same_state(chooser, legacy)
    assert torch.equal(torch.random.get_rng_state(), expected_rng)

    x = torch.randn(2, 3, d_model)
    candidates = torch.randn(2, 3, 2, d_model)
    copy_score, op_score = chooser.score_unary(x, candidates)
    positions = chooser._pos_emb(3, x.device, x.dtype)
    for count, values, tools, actual in (
        (1, x.unsqueeze(2), legacy.tool_embedding[:1], copy_score),
        (2, candidates, legacy.tool_embedding[1:], op_score),
    ):
        features = torch.cat([
            x.unsqueeze(2).expand(2, 3, count, d_model),
            values,
            tools.view(1, 1, count, 8).expand(2, 3, count, 8),
            positions.view(1, 3, 1, 8).expand(2, 3, count, 8),
        ], dim=-1)
        assert torch.equal(actual, legacy.mlp(features).squeeze(-1))


@pytest.mark.parametrize("depth", [1, 3])
def test_custom_grammar_capacity_shapes_and_all_hidden_gradients(depth):
    torch.manual_seed(207)
    chooser = MLPTransformChooser(
        d_model=4, n_copy=1, n_op=2, hidden=13, depth=depth)
    layers = _linears(chooser)
    assert len(layers) == depth + 1
    assert [(layer.in_features, layer.out_features) for layer in layers] == (
        [(24, 13)] + [(13, 13)] * (depth - 1) + [(13, 1)])
    assert sum(isinstance(layer, nn.GELU) for layer in chooser.mlp) == depth

    x = torch.randn(2, 4, 4, requires_grad=True)
    context = torch.randn(2, 41, requires_grad=True)
    budget = Language.budget_code(Language.budget_encoding(), torch.tensor([3, 1]), 2, device='cpu', dtype=torch.float32)
    unary = chooser.score_unary(
        x, torch.randn(2, 4, 2, 4), what_ctx=context, budget=budget)
    binary = chooser.score_binary(
        x, torch.randn(2, 3, 2, 4), what_ctx=context, budget=budget)
    assert [tuple(score.shape) for score in unary + binary] == [
        (2, 4, 1), (2, 4, 2), (2, 4, 1), (2, 3, 2)]
    sum(score.square().mean() + score.mean() for score in unary + binary).backward()
    for name, parameter in chooser.named_parameters():
        if name in MENU_STATE:
            # Read by the menu's and the generate walk's scores only.
            assert parameter.grad is None, name
            continue
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name
        assert parameter.grad.abs().sum() > 0, name
    for value in (x,):
        assert value.grad is not None and value.grad.abs().sum() > 0


@pytest.mark.parametrize("parameter,value", [
    ("hidden", 0), ("hidden", -1), ("depth", 0), ("depth", -1),
    ("hidden", True), ("hidden", 1.5), ("depth", True), ("depth", 1.5),
])
def test_direct_heads_reject_nonpositive_capacity(parameter, value):
    with pytest.raises(ValueError):
        MLPTransformChooser(d_model=4, n_copy=1, n_op=2, **{parameter: value})


@pytest.mark.parametrize("hidden,depth,expected_hidden", [(0, 1, 8), (19, 3, 19)])
def test_xml_grammar_factory_wires_width_depth(monkeypatch, tmp_path,
                                              hidden, depth, expected_hidden):
    config_path = tmp_path / "chooser.xml"
    config_path.write_text(
        "<model><architecture>"
        f"<transformChooserHidden>{hidden}</transformChooserHidden>"
        f"<transformChooserDepth>{depth}</transformChooserDepth>"
        "</architecture></model>")
    config = XMLConfig(path=str(config_path), defaults_path=str(_ROOT / "data/model.xml"))
    monkeypatch.setattr(Language, "TheXMLConfig", config)
    chooser = make_transform_chooser(d_model=4, n_copy=1, n_op=2)
    layers = _linears(chooser)
    assert len(layers) == depth + 1
    assert layers[0].out_features == expected_hidden
    assert layers[-1].in_features == expected_hidden


def test_canonical_xml_defaults_pin_existing_architectures():
    config = XMLConfig(defaults_path=str(_ROOT / "data/model.xml"))
    for name, expected in {
        "transformChooserHidden": 0, "transformChooserDepth": 1,
        "whatThinkingHidden": 16, "whatThinkingDepth": 1,
        "attentionBudget": 64,
    }.items():
        assert config.get(f"architecture.{name}") == expected
    assert config.training("selectedThoughtPolicyWeight",default=None) is None


@pytest.mark.parametrize("path,bad_value", [
    ("architecture/transformChooserHidden", -1),
    ("architecture/transformChooserDepth", 0),
    ("architecture/whatThinkingHidden", 0),
    ("architecture/whatThinkingDepth", 0),
    ("architecture/attentionBudget", -1),
])
def test_xml_schema_rejects_invalid_capacity(tmp_path, path, bad_value):
    xsd_path = str(_ROOT / "data/model.xsd")
    good_result = XMLConfig._run_schema_validation(xsd_path, str(_ROOT / "data/model.xml"))
    if good_result is None:
        pytest.skip("No XML schema validation backend is available")
    assert good_result == ""
    document = ET.parse(_ROOT / "data/model.xml")
    element = document.find(path)
    assert element is not None
    element.text = str(bad_value)
    path = tmp_path / "invalid_capacity.xml"
    document.write(path)
    result = XMLConfig._run_schema_validation(xsd_path, str(path))
    assert result is not None and result != ""


def test_real_model_xml_wires_both_chooser_architectures(monkeypatch, tmp_path):
    """One small construction checks the config-to-model path, with no training."""
    import Models
    from data import TheData
    from util import TheXMLConfig, init_device

    # Config loading mutates the shared object; give this test disposable data.
    for name in ("_data", "_sources", "_requirements"):
        monkeypatch.setattr(TheXMLConfig, name, copy.deepcopy(getattr(TheXMLConfig, name)))
    document = ET.parse(_ROOT / "data/MM_text.xml")
    architecture = document.find("architecture")
    for name, value in {
        "transformChooserHidden": 19,
        "transformChooserDepth": 2, "whatThinkingHidden": 23,
        "whatThinkingDepth": 3,
    }.items():
        element = architecture.find(name)
        if element is None:
            element = ET.SubElement(architecture, name)
        element.text = str(value)
    path = tmp_path / "chooser_model.xml"
    document.write(path)
    init_device("cpu")
    Language.TheGrammar._configured = False
    TheData.load("xor")
    model, _ = Models.BaseModel.from_config(str(path), data=TheData)
    assert model.transform_chooser_hidden == 19
    assert model.transform_chooser_depth == 2
    assert model.what_thinking_hidden == 23
    assert model.what_thinking_depth == 3
    grammar_heads = [module for module in model.modules()
                     if isinstance(module, MLPTransformChooser)]
    assert grammar_heads
    for chooser in grammar_heads:
        assert chooser.hidden == 19 and chooser.depth == 2
    step = model._selected_thought_chooser(_meaning())
    assert step.chooser.hidden == 19 and step.chooser.depth == 2
    assert not hasattr(model,'selected_thought_choosers')


def _model_shell(**capacity):
    from Models import BasicModel

    model = BasicModel()
    model.register_parameter("device_anchor", nn.Parameter(torch.ones(1)))
    for name, value in capacity.items():
        setattr(model, name, value)
    return model


def test_thought_uses_existing_grammar_capacity():
    from test_normal_thought_controller import _catalog_world
    model,registry,_,a,b=_catalog_world()
    chooser=model._selected_thought_chooser(registry.form('part',a,b))
    assert chooser is model.shared_grammar
    assert not hasattr(model,'selected_thought_choosers')


def test_legacy_step_checkpoint_is_discarded_without_replacing_grammar():
    from test_normal_thought_controller import _catalog_world
    model,registry,_,a,b=_catalog_world()
    original=model._selected_thought_chooser(registry.form('part',a,b))
    state={key:value.detach().clone() for key,value in model.state_dict().items()}
    key='selected_thought_choosers.8.mlp.0.weight'
    state[key]=torch.ones(17,29)
    model._materialize_answer_path_from_checkpoint(state)
    assert key not in state and key in model._pending_thought_policy_reset
    model.load_state_dict(state,strict=True)
    assert model._selected_thought_chooser(registry.form('part',a,b)) is original


def test_score_menu_factored_associative_tree_read_grads_and_compile():
    from TreeRead import FLAGS

    torch.manual_seed(17)
    B, D, H, R, S, N = 2, 12, 8, 5, 4, 3
    layer = Language.OperationSelectionLayer(
        d_model=D,
        ops=[nn.Linear(D, D) for _ in range(2)],
        unary_ops=[nn.Linear(D, D)],
    )
    # Build with compact hidden width (H < D) so symbol_out is also exercised.
    layer.chooser = MLPTransformChooser(d_model=D, n_copy=1, n_op=3, hidden=H, depth=1)
    layer.symbol_projection = nn.Linear(2 * D, H, bias=False)
    layer.symbol_out = nn.Linear(H, D, bias=False)
    layer.loop_context_proj = nn.Linear(layer.LOOP_CONTEXT_DIM, H, bias=False)
    layer.attention_proj = nn.Linear(6, H, bias=False)
    layer.chooser.extend(menu=3, generate=2)
    layer.chooser.extend_seats(S)
    layer.configure_menu(torch.arange(R), look_columns=torch.arange(2))
    layer.register_buffer('_menu_seats', torch.randn(R, S), persistent=False)

    with torch.no_grad():
        layer.chooser.prefix_projection.normal_(0.0, 0.25)
        layer.chooser.menu_head.normal_(0.0, 0.1)
        layer.chooser.flag_weight.normal_(0.0, 0.1)
        layer.loop_context_proj.weight.normal_(0.0, 0.1)
        layer.attention_proj.weight.normal_(0.0, 0.1)

    prefix_rows = {
        'is': torch.rand(B, N, S),
        'flags': torch.rand(B, N, FLAGS),
        'valid': torch.tensor([[True, True, False], [True, True, True]]),
    }
    codes = torch.randn(B, 2, D)
    lanes = torch.randn(B, 2, 2)
    tree_base = torch.randn(B, D)
    sym = layer.symbol_projection(torch.einsum('bkl,bkd->bld', lanes, codes).flatten(1))
    read = tree_base + layer.symbol_out(sym)
    hb = layer.loop_context_proj(torch.randn(B, layer.LOOP_CONTEXT_DIM)) + layer.attention_proj(torch.randn(B, 6))

    # Associative prefix-tree contribution must equal explicit linear(read_prefix, mlp[-1].weight).
    without = layer.chooser.score_menu(read, layer._menu_rows, hidden_bias=hb)
    with_assoc = layer.chooser.score_menu(
        read, layer._menu_rows, hidden_bias=hb,
        prefix_rows=prefix_rows, prefix_queries=layer._menu_seats,
    )
    extra = layer.chooser.read_prefix(prefix_rows, layer._menu_seats)
    explicit = without + torch.nn.functional.linear(extra, layer.chooser.mlp[-1].weight).squeeze(-1)
    torch.testing.assert_close(with_assoc, explicit, atol=1e-6, rtol=1e-6)

    # Verify fullgraph compile of score_menu.
    if hasattr(torch, 'compile'):
        def _fn(r, mrows, bias, is_t, fl_t, val_t, q_t):
            return layer.chooser.score_menu(
                r, mrows, hidden_bias=bias,
                prefix_rows={'is': is_t, 'flags': fl_t, 'valid': val_t},
                prefix_queries=q_t,
            )
        comp = torch.compile(_fn, backend='eager', fullgraph=True)
        out_comp = comp(read, layer._menu_rows, hb, prefix_rows['is'], prefix_rows['flags'],
                        prefix_rows['valid'], layer._menu_seats)
        torch.testing.assert_close(out_comp, with_assoc, atol=1e-6, rtol=1e-6)

    # Every chooser & projection parameter receives non-zero gradient.
    layer.zero_grad(set_to_none=True)
    with_assoc.sum().backward()
    for pname, param in (
        ('mlp[0].weight', layer.chooser.mlp[0].weight),
        ('mlp[-1].weight', layer.chooser.mlp[-1].weight),
        ('tool_embedding', layer.chooser.tool_embedding),
        ('menu_embedding', layer.chooser.menu_embedding),
        ('menu_head', layer.chooser.menu_head),
        ('prefix_projection', layer.chooser.prefix_projection),
        ('seat_match', layer.chooser.seat_match),
        ('flag_weight', layer.chooser.flag_weight),
        ('symbol_projection', layer.symbol_projection.weight),
        ('symbol_out', layer.symbol_out.weight),
        ('attention_proj', layer.attention_proj.weight),
        ('loop_context_proj', layer.loop_context_proj.weight),
    ):
        assert param.grad is not None and float(param.grad.abs().sum()) > 0, f'missing grad on {pname}'


def test_basic_model_xml_compact_chooser_budget():
    from Models import BaseModel
    from data import Data

    model, _ = BaseModel.from_config(str(_ROOT / 'data/BasicModel.xml'), data=Data())
    try:
        assert model.transform_chooser_hidden == 256
        op = model._stm_reducer()
        op_params = sum(p.numel() for p in op.parameters())
        assert op_params < 5_500_000, f'expected compact operation_layer < 5.5M params, got {op_params:,}'
        attention_params = (
            sum(p.numel() for p in model.request_read.parameters())
            + sum(p.numel() for p in model.answer_attention.parameters())
        )
        owner = model._concept_owner()
        ce_params = sum(p.numel() for p in owner.concept_expectation.parameters())
        pe_params = sum(p.numel() for p in model.percept_expectation.parameters())
        se_params = sum(p.numel() for p in model.symbolSpace.expectation.parameters())
        assert op_params > attention_params > max(ce_params, pe_params, se_params)
    finally:
        model.End()
        model.symbolSpace.soft_reset()


def test_only_rule_single_candidate_skips_mlp_and_preserves_outputs(monkeypatch):
    class _Add(nn.Module):
        def forward(self, a, b):
            return a + b

    class _Neg(nn.Module):
        def forward(self, a):
            return -a

    grammar = Language.Grammar()
    grammar.configure({'Symbolic': {'compose': {'rule': ['F = add(F, F)', 'F = neg(F)']}}})
    monkeypatch.setattr(Language, 'TheGrammar', grammar)
    layer = Language.OperationSelectionLayer(d_model=4, ops=[_Add()], unary_ops=[_Neg()])
    x = torch.randn(3, 2, 4)
    depth = torch.tensor([2, 2, 1])
    kind = torch.tensor([1, 2, 2])
    local = torch.tensor([0, 0, 0])

    # Baseline full scoring (force fallback via compiler.is_compiling=False? wait: run via score_binary/score_unary spy check).
    # Capture reference with a dummy binding-free reference_data check, or compare by monkeypatching score_binary/unary after ref.
    orig_bin, orig_un = layer.chooser.score_binary, layer.chooser.score_unary
    calls = [0]

    def _spy_bin(*a, **kw):
        calls[0] += 1
        return orig_bin(*a, **kw)

    def _spy_un(*a, **kw):
        calls[0] += 1
        return orig_un(*a, **kw)

    # First run fast path cleanly (spied to confirm 0 MLP calls).
    monkeypatch.setattr(layer.chooser, 'score_binary', _spy_bin)
    monkeypatch.setattr(layer.chooser, 'score_unary', _spy_un)
    with torch.no_grad():
        _, _, fast = layer(x, depth=depth, only_rule=(kind, local))
    assert calls[0] == 0

    # Compare against mixed-batch path where row 2 triggers full score_binary/score_unary,
    # then match row 0 and row 1 outputs directly.
    with torch.no_grad():
        mixed_kind = torch.tensor([1, 2, 0])
        _, _, ref = layer(x, depth=depth, only_rule=(mixed_kind, local))
    assert calls[0] == 2
    for key in ('action', 'kind', 'op', 'valid', 'rule_legal', 'probabilities'):
        torch.testing.assert_close(fast[key][:2], ref[key][:2])
