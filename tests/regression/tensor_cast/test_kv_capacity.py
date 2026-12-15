# -------------------------------------------------------------------------
# This file is part of the MindStudio project.
# Copyright (c) 2026 Huawei Technologies Co.,Ltd.
#
# MindStudio is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#
#          http://license.coscl.org.cn/MulanPSL2
#
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
# -------------------------------------------------------------------------

"""Unit tests for the per-layer paged-KV capacity policy.

Covers ``tensor_cast/core/kv_capacity.py`` (policy resolution, window capacity
math) and its only allocation site, ``_get_kv_cache_info``: sliding-window layers
get a window-bounded block count while full-attention layers -- and every model
without a policy -- stay byte-identical to the historical global allocation.
"""

import importlib
import json
import math
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from tensor_cast.core.input_generator import (
    _resolve_kv_capacity_lengths,
    get_kv_cache_info,
)
from tensor_cast.core.kv_capacity import (
    POLICY_FULL,
    POLICY_HYBRID_WINDOW,
    capacity_num_blocks,
    kv_capacity_seq_len,
    layer_attention_type,
    resolve_kv_capacity_policy,
    sliding_window_tokens,
)
from tensor_cast.model_config import ParallelConfig
from tests.helpers.model_assets import vendored_model_config_path

BLOCK_SIZE = 128
BATCH_SIZE = 8
SEQ_LEN = 131072
TAIL_TOKENS = 4  # MTP n=3 verification window: 1 + n tokens written per step
WINDOW = 512
HEAD_DIM = 64
KV_HEADS = 4
LAYER_TYPES = ("sliding_attention", "full_attention", "sliding_attention", "full_attention")
FAKE_MODEL_TYPE = "fake_hybrid_decoder"


def _make_hybrid_model(policy=None, layer_types=LAYER_TYPES, window=WINDOW):
    """Minimal hybrid-attention model double for ``_get_kv_cache_info``.

    ``mla_config`` is None so the standard (non-MLA) GQA branch allocates.
    """
    model = SimpleNamespace(
        num_hidden_layers=len(layer_types),
        head_dim=HEAD_DIM,
        text_config=SimpleNamespace(
            model_type=FAKE_MODEL_TYPE,
            num_key_value_heads=KV_HEADS,
            num_attention_heads=KV_HEADS,
            layer_types=list(layer_types),
            sliding_window=window,
        ),
        model_config=SimpleNamespace(
            mla_config=None,
            dtype=torch.bfloat16,
            hf_config=SimpleNamespace(model_type=FAKE_MODEL_TYPE),
            parallel_config=ParallelConfig(world_size=1, tensor_parallel_size=1),
            mtp_config=None,
        ),
    )
    if policy is not None:
        model.kv_capacity_policy = policy
    return model


def _expected_blocks(capacity_tokens, batch_size=BATCH_SIZE, block_size=BLOCK_SIZE):
    return math.ceil(capacity_tokens * batch_size / block_size)


def _global_blocks(seq_len=SEQ_LEN, tail_tokens=TAIL_TOKENS):
    return _expected_blocks(seq_len + tail_tokens)


def _kv_info(model, num_blocks, seq_len=SEQ_LEN, tail_tokens=TAIL_TOKENS, batch_size=BATCH_SIZE):
    with patch("tensor_cast.core.input_generator.get_attention_quant_config", return_value=None):
        return get_kv_cache_info(
            model,
            num_blocks=num_blocks,
            block_size=BLOCK_SIZE,
            batch_size=batch_size,
            total_kv_tokens=(seq_len + tail_tokens) * batch_size,
            request_seq_lens=[seq_len] * batch_size,
            draft_tail_tokens=tail_tokens,
        )


def _layer_bytes(num_blocks):
    return 2 * num_blocks * BLOCK_SIZE * KV_HEADS * HEAD_DIM * 2


def _total_bytes(caches):
    return sum(cache.numel() * cache.element_size() for cache in caches.values())


class TestCapacityPolicyResolution:
    """Policy precedence: model attribute -> registered profile -> ``full``."""

    def test_undeclared_policy_is_full(self):
        assert resolve_kv_capacity_policy(_make_hybrid_model()) == POLICY_FULL

    def test_model_attribute_wins(self):
        model = _make_hybrid_model(policy=POLICY_HYBRID_WINDOW)
        assert resolve_kv_capacity_policy(model) == POLICY_HYBRID_WINDOW

    def test_profile_field_is_used_when_model_has_no_attribute(self):
        model = _make_hybrid_model()
        profile = SimpleNamespace(kv_capacity_policy=POLICY_HYBRID_WINDOW)
        with patch("tensor_cast.transformers.custom_model_registry.get_model_profile", return_value=profile):
            assert resolve_kv_capacity_policy(model) == POLICY_HYBRID_WINDOW
        # No registered profile: falls back to the historical policy.
        with patch("tensor_cast.transformers.custom_model_registry.get_model_profile", return_value=None):
            assert resolve_kv_capacity_policy(model) == POLICY_FULL

    def test_unknown_policy_value_is_rejected(self):
        model = _make_hybrid_model(policy="hybrid")
        with pytest.raises(ValueError, match="unsupported kv_capacity_policy"):
            resolve_kv_capacity_policy(model)

    def test_magicmock_attributes_are_not_read_as_a_policy(self):
        """Existing fixtures pass ``MagicMock`` models; every attribute is a Mock."""

        assert resolve_kv_capacity_policy(MagicMock()) == POLICY_FULL


class TestCapacityWindowMath:
    """``kv_capacity_seq_len`` per layer type."""

    def test_full_policy_charges_the_whole_history(self):
        model = _make_hybrid_model()
        assert kv_capacity_seq_len(model, 0, SEQ_LEN, TAIL_TOKENS) == SEQ_LEN + TAIL_TOKENS
        assert kv_capacity_seq_len(model, 1, SEQ_LEN, TAIL_TOKENS) == SEQ_LEN + TAIL_TOKENS

    def test_hybrid_window_charges_window_plus_writes(self):
        model = _make_hybrid_model(policy=POLICY_HYBRID_WINDOW)
        # Sliding layers keep the window plus this step's writes...
        assert kv_capacity_seq_len(model, 0, SEQ_LEN, TAIL_TOKENS) == WINDOW + TAIL_TOKENS
        # ...full-attention (DSA) layers keep growing with the context.
        assert kv_capacity_seq_len(model, 1, SEQ_LEN, TAIL_TOKENS) == SEQ_LEN + TAIL_TOKENS

    def test_short_context_is_not_narrowed(self):
        model = _make_hybrid_model(policy=POLICY_HYBRID_WINDOW)
        assert kv_capacity_seq_len(model, 0, 256, TAIL_TOKENS) == 256 + TAIL_TOKENS

    def test_window_missing_keeps_full_history(self):
        model = _make_hybrid_model(policy=POLICY_HYBRID_WINDOW, window=None)
        assert sliding_window_tokens(model) is None
        assert kv_capacity_seq_len(model, 0, SEQ_LEN, TAIL_TOKENS) == SEQ_LEN + TAIL_TOKENS

    def test_mtp_tail_layers_follow_mtp_layer_types(self):
        """``layer_types`` covers the main stack; MTP layers declare separately."""

        model = _make_hybrid_model(policy=POLICY_HYBRID_WINDOW, layer_types=("full_attention",))
        model.num_hidden_layers = 2
        model.text_config.num_hidden_layers = 1
        model.text_config.mtp_layer_types = ["sliding_attention"]
        assert layer_attention_type(model, 1) == "sliding_attention"
        assert kv_capacity_seq_len(model, 1, SEQ_LEN, TAIL_TOKENS) == WINDOW + TAIL_TOKENS

    def test_sliding_capacity_matches_vllm_admission_pages(self):
        """vLLM caps a sliding group at 5 pages of 128 tokens at ``window=512``."""

        assert capacity_num_blocks(WINDOW + TAIL_TOKENS, 1, BLOCK_SIZE) == 5
        assert capacity_num_blocks(WINDOW, 1, 64) == 8


class TestCapacityLengths:
    """``_resolve_kv_capacity_lengths`` mirrors the caller's token budget."""

    def test_request_lengths_win(self):
        assert _resolve_kv_capacity_lengths(None, [100, 2199], TAIL_TOKENS, 2) == (2199, TAIL_TOKENS)

    def test_total_tokens_fallback(self):
        total = (SEQ_LEN + TAIL_TOKENS) * BATCH_SIZE
        assert _resolve_kv_capacity_lengths(total, None, TAIL_TOKENS, BATCH_SIZE) == (SEQ_LEN, TAIL_TOKENS)

    def test_without_any_budget_the_policy_is_inert(self):
        assert _resolve_kv_capacity_lengths(None, None, TAIL_TOKENS, BATCH_SIZE) == (None, TAIL_TOKENS)


class TestLayeredAllocation:
    """``_get_kv_cache_info`` narrowing, per-token amortisation, zero impact."""

    def test_full_policy_matches_historical_global_allocation(self):
        num_blocks = _global_blocks()
        caches, per_token = _kv_info(_make_hybrid_model(), num_blocks)

        # Every layer keeps the single global block count.
        assert [int(cache.shape[1]) for cache in caches.values()] == [num_blocks] * len(LAYER_TYPES)
        # ...and the historical layout-only per-token cost.
        assert per_token == pytest.approx(len(LAYER_TYPES) * 2 * KV_HEADS * HEAD_DIM * 2)

    def test_hybrid_window_narrows_only_sliding_layers(self):
        num_blocks = _global_blocks()
        sliding_blocks = _expected_blocks(WINDOW + TAIL_TOKENS)
        caches, _per_token = _kv_info(_make_hybrid_model(policy=POLICY_HYBRID_WINDOW), num_blocks)

        by_role = {idx: int(cache.shape[1]) for idx, cache in caches.items()}
        for idx, layer_type in enumerate(LAYER_TYPES):
            expected = sliding_blocks if layer_type == "sliding_attention" else num_blocks
            assert by_role[idx] == expected, f"layer {idx} ({layer_type})"

    def test_narrowed_layers_amortise_over_the_full_history_budget(self):
        """Per-token cost is the pooled cost, not the windowed layout cost.

        Serving warmup derives ``num_blocks = all_mem / per_token / block``; if a
        windowed layer still reported its layout-only cost the pool would be
        under-estimated by the full/window ratio again.
        """

        num_blocks = _global_blocks()
        sliding_blocks = _expected_blocks(WINDOW + TAIL_TOKENS)
        _caches, per_token = _kv_info(_make_hybrid_model(policy=POLICY_HYBRID_WINDOW), num_blocks)

        full_layers = sum(1 for layer_type in LAYER_TYPES if layer_type == "full_attention")
        sliding_layers = len(LAYER_TYPES) - full_layers
        token_budget = num_blocks * BLOCK_SIZE
        expected = full_layers * _layer_bytes(num_blocks) / token_budget
        expected += sliding_layers * _layer_bytes(sliding_blocks) / token_budget
        assert per_token == pytest.approx(expected)

        layout_only = len(LAYER_TYPES) * 2 * KV_HEADS * HEAD_DIM * 2
        assert per_token < layout_only
        assert layout_only / per_token == pytest.approx(1.98, rel=0.05)

    def test_allocation_totals_shrink_by_the_window_ratio(self):
        num_blocks = _global_blocks()
        sliding_blocks = _expected_blocks(WINDOW + TAIL_TOKENS)
        before, _ = _kv_info(_make_hybrid_model(), num_blocks)
        after, _ = _kv_info(_make_hybrid_model(policy=POLICY_HYBRID_WINDOW), num_blocks)

        full_layers = sum(1 for layer_type in LAYER_TYPES if layer_type == "full_attention")
        expected_bytes = full_layers * _layer_bytes(num_blocks) + (len(LAYER_TYPES) - full_layers) * _layer_bytes(
            sliding_blocks
        )
        assert _total_bytes(after) == expected_bytes
        assert _total_bytes(before) > _total_bytes(after)

    def test_window_not_saturated_keeps_global_block_count(self):
        seq_len = 256
        num_blocks = _global_blocks(seq_len=seq_len)
        caches, _per_token = _kv_info(
            _make_hybrid_model(policy=POLICY_HYBRID_WINDOW),
            num_blocks,
            seq_len=seq_len,
        )
        assert [int(cache.shape[1]) for cache in caches.values()] == [num_blocks] * len(LAYER_TYPES)

    def test_missing_token_budget_keeps_global_block_count(self):
        """Fixtures and non-paged callers pass no budget: the hook must be inert."""

        model = _make_hybrid_model(policy=POLICY_HYBRID_WINDOW)
        with patch("tensor_cast.core.input_generator.get_attention_quant_config", return_value=None):
            caches, per_token = get_kv_cache_info(model, num_blocks=16, block_size=BLOCK_SIZE)
        assert [int(cache.shape[1]) for cache in caches.values()] == [16] * len(LAYER_TYPES)
        assert per_token == pytest.approx(len(LAYER_TYPES) * 2 * KV_HEADS * HEAD_DIM * 2)


class TestStep5Wiring:
    """Step5-Preview is the first model opting in; verify against its real config."""

    @staticmethod
    def _vendored_text_config():
        config_file = Path(vendored_model_config_path("stepfun-ai/Step-5-Preview")) / "config.json"
        with config_file.open(encoding="utf-8") as handle:
            return json.load(handle)["text_config"]

    def test_vendored_config_declares_the_hybrid_layer_stack(self):
        text_config = self._vendored_text_config()
        layer_types = text_config["layer_types"]

        assert len(layer_types) == 95  # 92 main-stack layers + 3 appended MTP layers
        assert sum(1 for layer_type in layer_types if layer_type == "full_attention") == 23
        assert all(index % 4 == 3 for index, layer_type in enumerate(layer_types) if layer_type == "full_attention")

        model = SimpleNamespace(
            text_config=SimpleNamespace(
                model_type="step5",
                num_hidden_layers=text_config["num_hidden_layers"],
                layer_types=layer_types,
                sliding_window=text_config["sliding_window"],
            ),
        )
        model.kv_capacity_policy = POLICY_HYBRID_WINDOW

        assert sliding_window_tokens(model) == 512
        sliding_indices = [idx for idx, layer_type in enumerate(layer_types) if layer_type == "sliding_attention"]
        assert len(sliding_indices) == 72
        assert all(layer_attention_type(model, idx) == "sliding_attention" for idx in sliding_indices)
        # MTP layers 92..94 are sliding, so they get the windowed capacity too.
        assert kv_capacity_seq_len(model, 92, 131072, TAIL_TOKENS) == 512 + TAIL_TOKENS
        assert kv_capacity_seq_len(model, 91, 131072, TAIL_TOKENS) == 131072 + TAIL_TOKENS

    def test_step5_profile_opts_into_hybrid_window(self):
        # Importing the adapter registers the profile (it is also what enables
        # AutoConfig/AutoModel for Step5, so the real run always has it).
        importlib.import_module("tensor_cast.transformers.builtin_model.step5")
        from tensor_cast.transformers.custom_model_registry import get_model_profile

        for model_type in ("step5", "step5_vl"):
            profile = get_model_profile(model_type)
            assert profile is not None, f"{model_type} profile should be registered"
            assert profile.kv_capacity_policy == POLICY_HYBRID_WINDOW

    def test_step5_profile_narrows_a_full_stack_allocation(self):
        """End-to-end numbers for the 128k x 8-request case from the design doc."""

        text_config = self._vendored_text_config()
        model = _make_hybrid_model(
            layer_types=text_config["layer_types"],
            window=text_config["sliding_window"],
        )
        model.head_dim = 192
        # One KV head per rank is what TP4 leaves of the four attention groups.
        model.text_config.num_key_value_heads = 1
        model.text_config.model_type = "step5"
        model.model_config.hf_config = SimpleNamespace(model_type="step5")

        num_blocks = _global_blocks()
        # The registered Step5 profile (not a model attribute) drives the policy.
        importlib.import_module("tensor_cast.transformers.builtin_model.step5")
        assert resolve_kv_capacity_policy(model) == POLICY_HYBRID_WINDOW
        after, _ = _kv_info(model, num_blocks)
        # Baseline: the same stack forced back to the historical allocation.
        model.kv_capacity_policy = POLICY_FULL
        before, _ = _kv_info(model, num_blocks)

        sliding_blocks = _expected_blocks(WINDOW + TAIL_TOKENS)
        assert sum(1 for cache in after.values() if int(cache.shape[1]) == sliding_blocks) == 72
        assert sum(1 for cache in after.values() if int(cache.shape[1]) == num_blocks) == 23

        # 96 KiB per page: [2, blocks, 128, 1, 192] in BF16.
        assert _total_bytes(before) / 1e9 == pytest.approx(76.5, rel=0.02)
        assert _total_bytes(after) / 1e9 == pytest.approx(18.8, rel=0.02)
        assert _total_bytes(before) / _total_bytes(after) == pytest.approx(4.1, rel=0.05)
