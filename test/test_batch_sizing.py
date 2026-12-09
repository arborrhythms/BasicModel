"""Tests for model-parameter and BF16-aware auto batch sizing in bin/BatchSizing.py."""

import copy
from pathlib import Path

import pytest

from BatchSizing import (
    estimate_auto_batch_size,
    estimate_footprint_bytes,
    resolve_amp_mode,
    resolve_auto_batch_size,
)
from Models import BaseModel
import util


ROOT = Path(__file__).resolve().parents[1]


def test_resolve_amp_mode_precedence(monkeypatch):
    monkeypatch.delenv("MODEL_AMP", raising=False)
    assert resolve_amp_mode({}) == "bf16"
    monkeypatch.setattr(util, "MODEL_AMP", "off")

    cfg_off = {"architecture": {"amp": "off"}}
    cfg_bf16 = {"architecture": {"amp": "bf16"}}

    # Default / XML fallback
    assert resolve_amp_mode(cfg_off) == "off"
    assert resolve_amp_mode(cfg_bf16) == "bf16"

    # util.MODEL_AMP overrides XML
    monkeypatch.setattr(util, "MODEL_AMP", "bf16")
    assert resolve_amp_mode(cfg_off) == "bf16"

    # Env MODEL_AMP overrides util.MODEL_AMP and XML
    monkeypatch.setenv("MODEL_AMP", "fp16")
    assert resolve_amp_mode(cfg_bf16) == "fp16"

    # Explicit amp_mode argument overrides everything
    assert resolve_amp_mode(cfg_bf16, amp_mode="off") == "off"
    assert resolve_amp_mode(cfg_off, amp_mode="bf16") == "bf16"

    with pytest.raises(ValueError, match="Unknown AMP mode"):
        resolve_amp_mode(cfg_off, amp_mode="fp8")


def test_footprint_scales_with_xml_model_parameters(monkeypatch):
    monkeypatch.delenv("MODEL_AMP", raising=False)
    monkeypatch.setattr(util, "MODEL_AMP", "off")

    small_cfg = BaseModel.load_config(str(ROOT / "data" / "Basic.xml"))
    large_cfg = BaseModel.load_config(str(ROOT / "data" / "BasicModel.xml"))

    small_fixed, small_row = estimate_footprint_bytes(small_cfg, amp_mode="off")
    large_fixed, large_row = estimate_footprint_bytes(large_cfg, amp_mode="off")

    assert small_fixed < 512 * (1024 ** 2)
    assert large_fixed > 2 * (1024 ** 3)
    assert small_fixed < large_fixed
    assert small_row < large_row

    mem = 16 * (1024 ** 3)
    assert estimate_auto_batch_size(small_cfg, memory_bytes=mem, amp_mode="off") > (
        estimate_auto_batch_size(large_cfg, memory_bytes=mem, amp_mode="off")
    )

    # Parameter sensitivity checks on copied configs
    half_w = copy.deepcopy(large_cfg)
    half_w["architecture"]["occurrenceCapacity"] = int(large_cfg["architecture"]["occurrenceCapacity"]) // 2
    _, row_half_w = estimate_footprint_bytes(half_w, amp_mode="off")
    assert row_half_w < large_row

    more_explore = copy.deepcopy(large_cfg)
    more_explore["architecture"]["explorePaths"] = int(large_cfg["architecture"].get("explorePaths", 1)) + 2
    _, row_explore = estimate_footprint_bytes(more_explore, amp_mode="off")
    assert row_explore > large_row

    bigger_stm = copy.deepcopy(large_cfg)
    bigger_stm["ConceptualSpace"]["stmCapacity"] = (
        int(large_cfg["ConceptualSpace"]["stmCapacity"]) * 2
    )
    _, row_stm = estimate_footprint_bytes(bigger_stm, amp_mode="off")
    assert row_stm > large_row

    bigger_cs = copy.deepcopy(large_cfg)
    bigger_cs["ConceptualSpace"]["nVectors"] = (
        int(large_cfg["ConceptualSpace"]["nVectors"]) * 2
    )
    fixed_bigger_cs, _ = estimate_footprint_bytes(bigger_cs, amp_mode="off")
    assert fixed_bigger_cs > large_fixed

    bigger_ltm = copy.deepcopy(large_cfg)
    bigger_ltm["SymbolSpace"]["ltmCapacity"] = (
        int(large_cfg["SymbolSpace"]["ltmCapacity"]) * 2
    )
    fixed_bigger_ltm, _ = estimate_footprint_bytes(bigger_ltm, amp_mode="off")
    assert fixed_bigger_ltm > large_fixed


def test_bf16_increases_auto_batch_size(monkeypatch):
    monkeypatch.delenv("MODEL_AMP", raising=False)
    monkeypatch.setattr(util, "MODEL_AMP", "off")

    cfg = BaseModel.load_config(str(ROOT / "data" / "BasicModel.xml"))
    cfg_auto_zero = copy.deepcopy(cfg)
    cfg_auto_zero["architecture"]["training"]["batchSize"] = 0

    fixed_fp32, row_fp32 = estimate_footprint_bytes(cfg_auto_zero, amp_mode="off")
    fixed_bf16, row_bf16 = estimate_footprint_bytes(cfg_auto_zero, amp_mode="bf16")
    assert fixed_bf16 == fixed_fp32  # optimizer & master weights remain fp32
    assert row_bf16 < row_fp32

    mem_32g = 32 * (1024 ** 3)
    mem_64g = 64 * (1024 ** 3)
    for mem in (mem_32g, mem_64g):
        bs_fp32 = resolve_auto_batch_size(cfg_auto_zero, memory_bytes=mem, amp_mode="off")
        bs_bf16 = resolve_auto_batch_size(cfg_auto_zero, memory_bytes=mem, amp_mode="bf16")
        assert bs_bf16 > bs_fp32

    # Env MODEL_AMP=bf16 and XML <amp>bf16</amp> produce identical bf16 sizing
    monkeypatch.setenv("MODEL_AMP", "bf16")
    fixed_env, row_env = estimate_footprint_bytes(cfg_auto_zero)
    bs_env = resolve_auto_batch_size(cfg_auto_zero, memory_bytes=mem_64g)
    assert (fixed_env, row_env) == (fixed_bf16, row_bf16)
    assert bs_env == resolve_auto_batch_size(cfg_auto_zero, memory_bytes=mem_64g, amp_mode="bf16")

    monkeypatch.delenv("MODEL_AMP", raising=False)
    cfg_xml_bf16 = copy.deepcopy(cfg_auto_zero)
    cfg_xml_bf16["architecture"]["amp"] = "bf16"
    assert estimate_footprint_bytes(cfg_xml_bf16) == (fixed_bf16, row_bf16)
    assert resolve_auto_batch_size(cfg_xml_bf16, memory_bytes=mem_64g) == bs_env

    # Explicit positive batchSize always passes through unchanged
    cfg_explicit = copy.deepcopy(cfg_xml_bf16)
    cfg_explicit["architecture"]["training"]["batchSize"] = 12
    assert resolve_auto_batch_size(cfg_explicit, memory_bytes=mem_32g) == 12
