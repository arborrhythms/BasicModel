from types import SimpleNamespace
import weakref

import pytest
import torch

import Expectation
import GenerateOccupation
import Models
import util
from Spaces import Codebook


class _FakeSpace:
    def __init__(self, similarity_codebook, model):
        self.similarity_codebook = similarity_codebook
        self._model = model


def _aligned_model(n, *, cs_cb, order_slices=None, regions_only=False):
    util.init_config(
        path=str(Models.Path(__file__).resolve().parents[1] / "data" / "MM_text_fixture.xml")
        if hasattr(Models, "Path")
        else str(__import__("pathlib").Path(__file__).resolve().parents[1] / "data" / "MM_text_fixture.xml"),
        defaults_path=str(__import__("pathlib").Path(__file__).resolve().parents[1] / "data" / "model.xml"),
    )
    cs = SimpleNamespace(
        similarity_codebook=cs_cb,
        order_slice=(lambda o: order_slices[o]) if order_slices is not None else None,
    )
    model = Models.BaseModel()
    model.name = "BucketTest"
    model.concept_binding = "aligned"
    model.word_brackets = True
    model.nConceptCodes = n
    model.concept_layers = len(order_slices) if order_slices is not None else 5
    model._compiled_sentence_regions_only = regions_only
    model.conceptualSpaces = [cs]
    model.conceptualSpace = cs
    return model


def _forecast_language(live_rows, capacity, *, width=8, regions_only=False):
    from Layers import SymbolExpectation
    keys = torch.randn(live_rows, width)
    orders = torch.randint(0, 3, (live_rows,))
    addresses = torch.arange(100, 100 + live_rows)

    predictor = Expectation.ActivationPredictor(width, hidden=8)
    expectation_owner = SimpleNamespace(
        expectation_enabled=True,
        _bank_keys=keys,
        _bank_orders=orders,
        _bank_addresses=addresses,
        _bank_order_count=3,
        _inter_predictor=predictor,
    )
    expectation_owner._prediction_inputs = SymbolExpectation._prediction_inputs.__get__(expectation_owner)

    cs_cb = SimpleNamespace(W=torch.zeros(capacity, width))
    arg_rows = addresses[:2].clone()

    class _Speech:
        def __init__(self, space):
            self._space = weakref.ref(space)
            self.arguments = ("a", "b")
            self._argument_rows = arg_rows
            self.owner = None

        def expected_arguments(self, read, like):
            ids = read.identities
            if ids.ndim == 1:
                ids = ids[None].expand(read.expected.shape[0], -1)
            matches = self._argument_rows[None, :, None].to(ids) == ids[:, None, :]
            return (read.expected[..., 0][:, None] * matches).sum(-1).detach().to(like)

    model = SimpleNamespace(
        symbolSpace=SimpleNamespace(expectation=expectation_owner),
        _compiled_sentence_regions_only=regions_only,
    )
    space = _FakeSpace(cs_cb, model)
    speech = _Speech(space)
    speech.owner = SimpleNamespace(_model=model)
    language = SimpleNamespace(parts_of_speech=speech)
    language._keep_space = space
    return language, model, expectation_owner


def test_generate_occupation_bank_buckets_by_compile_mode(monkeypatch):
    language, model, _ = _forecast_language(live_rows=106, capacity=1000)

    monkeypatch.setattr(util, "TheCompileBackend", "none")
    bank_eager = GenerateOccupation.bank(language)
    assert [t.shape[0] for t in bank_eager] == [256, 256, 256]

    language_grow, _, _ = _forecast_language(live_rows=300, capacity=1000)
    assert [t.shape[0] for t in GenerateOccupation.bank(language_grow)] == [512, 512, 512]

    monkeypatch.setattr(util, "TheCompileBackend", "inductor")
    model._compiled_sentence_regions_only = True
    bank_regions = GenerateOccupation.bank(language)
    assert [t.shape[0] for t in bank_regions] == [256, 256, 256]

    model._compiled_sentence_regions_only = False
    bank_full = GenerateOccupation.bank(language)
    assert [t.shape[0] for t in bank_full] == [1000, 1000, 1000]


def test_generate_occupation_forecast_matches_full_capacity_bank(monkeypatch):
    language, model, _ = _forecast_language(live_rows=110, capacity=1024, width=8)
    emitted = torch.randn(2, 4, 8)
    count = torch.tensor([2, 3])
    orders = torch.tensor([[0, 1, 0, 0], [2, 0, 1, 0]])

    monkeypatch.setattr(util, "TheCompileBackend", "none")
    bucket_bank = GenerateOccupation.bank(language)
    assert bucket_bank[0].shape[0] == 256
    out_bucket = GenerateOccupation.forecast(language, emitted, count, orders=orders, bank=bucket_bank)

    monkeypatch.setattr(util, "TheCompileBackend", "inductor")
    model._compiled_sentence_regions_only = False
    full_bank = GenerateOccupation.bank(language)
    assert full_bank[0].shape[0] == 1024
    out_full = GenerateOccupation.forecast(language, emitted, count, orders=orders, bank=full_bank)

    torch.testing.assert_close(out_bucket, out_full)


def test_match_symbols_chunked_matches_unchunked(monkeypatch):
    B, K, V, D = 2, 700, 5, 16
    keys = torch.randn(B, K, D)
    values = torch.randn(B, V, D)
    # Plant exact hits across chunk boundaries (chunk size 256).
    values[0, 1] = keys[0, 260]
    values[1, 3] = keys[1, 520]
    key_valid = torch.ones(B, K, dtype=torch.bool)
    key_valid[0, 10:20] = False
    key_orders = torch.tensor([0, 0, 1, 2] * (K // 4))
    value_orders = torch.tensor([[0, 1, 2, -1, 0], [1, 2, 0, 2, 1]])
    bank_ids = torch.arange(K)
    bank_ids[5:8] = -1
    identities = torch.tensor([[-1, 300, -1, 6, 650], [270, -1, 520, -1, 12]])

    ref_idx, ref_match = Expectation.match_symbols(
        keys, values, identities=identities, bank_ids=bank_ids,
        key_valid=key_valid, key_orders=key_orders, value_orders=value_orders,
    )
    same_orders = torch.zeros(K, dtype=torch.long)
    ref_none_idx, ref_none_match = Expectation.match_symbols(
        keys, values, key_valid=key_valid, key_orders=same_orders, value_orders=None,
    )
    ref_mix_idx, ref_mix_match = Expectation.match_symbols(
        keys, values, key_valid=key_valid, key_orders=key_orders, value_orders=None,
    )

    monkeypatch.setattr(Expectation, "_MATCH_CDIST_MAX_ELEMS", 1)
    monkeypatch.setattr(Expectation, "_MATCH_DIRECT_MAX_ELEMS", 1)
    chk_idx, chk_match = Expectation.match_symbols(
        keys, values, identities=identities, bank_ids=bank_ids,
        key_valid=key_valid, key_orders=key_orders, value_orders=value_orders,
    )
    chk_none_idx, chk_none_match = Expectation.match_symbols(
        keys, values, key_valid=key_valid, key_orders=same_orders, value_orders=None,
    )
    chk_mix_idx, chk_mix_match = Expectation.match_symbols(
        keys, values, key_valid=key_valid, key_orders=key_orders, value_orders=None,
    )

    assert torch.equal(chk_idx, ref_idx)
    assert torch.equal(chk_match, ref_match)
    assert torch.equal(chk_none_idx, ref_none_idx)
    assert torch.equal(chk_none_match, ref_none_match)
    assert not ref_mix_match.any() and not chk_mix_match.any()


def test_ensure_aligned_active_rows_grows_within_order_block():
    order_slices = (
        (0, 65549),
        (65549, 98385),
        (98385, 114794),
        (114794, 122986),
        (122986, 127082),
    )
    capacity = 127082
    cb = Codebook()
    cb.create(1, capacity, 4, customVQ=True, monotonic=True)
    cb.vq.set_active_rows(32768)
    model = _aligned_model(capacity, cs_cb=cb, order_slices=order_slices)
    model._active_inventory_rows = 32768

    # First Order-1 row grows within [65549, 98385) instead of jumping to 127082.
    assert model._ensure_aligned_active_rows(65558) == 65549 + 256
    assert cb.active_row_count() == 65549 + 256

    # Further Order-1 growth doubles offset within Order 1 block and clamps to block end.
    assert model._ensure_aligned_active_rows(65549 + 257) == 65549 + 512
    assert model._ensure_aligned_active_rows(98385) == 98385

    # Higher order grows inside its own block.
    assert model._ensure_aligned_active_rows(98386) == 98385 + 256


@pytest.mark.parametrize("count", [47, 1031])
def test_shared_symbol_bank_matches_materialized_reads_and_gradients(count):
    width = 16
    predictor = Expectation.ActivationPredictor(width, hidden=8)
    context = torch.rand(3, 2, width * 2)
    activation = torch.rand(3, count, 2)
    orders = torch.arange(count) % 2
    keys = torch.rand(1, count, width).expand(3, -1, -1)
    observed = keys[:, :5].clone()
    observed[:, 1] = -1

    def run(bank):
        result = predictor(bank, context, activation, orders)
        gradients = torch.autograd.grad(result.sum(), tuple(predictor.parameters()))
        return result, gradients, Expectation.match_symbols(bank, observed)

    torch.testing.assert_close(run(keys), run(keys.contiguous()))
