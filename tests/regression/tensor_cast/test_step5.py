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


"""Step5 geometry, numerical contracts and end-to-end simulation regression."""

import json
import types
from pathlib import Path

import pytest
import torch

from tensor_cast.adapter.doctor import run_simulation_verification
from tensor_cast.core.user_config import UserInputConfig
from tensor_cast.core.quantization.datatypes import QuantizeLinearAction
from tensor_cast.device import DeviceProfile
from tensor_cast.performance_model import _estimate_default
from tensor_cast.performance_model.op_invoke_info import OpInvokeInfo
from tensor_cast.performance_model.builtin_model.step5 import INDEXER_STATE_KERNELS
from tensor_cast.performance_model.builtin_model.step5 import capped_causal_pairs
from tensor_cast.performance_model.builtin_model.step5 import SLIDING_KV_REUSE
from tensor_cast.performance_model.builtin_model.step5 import SPARSE_KV_REUSE
from tensor_cast.performance_model.builtin_model.step5 import shared_kv_pairs
from tensor_cast.performance_model.builtin_model.step5 import visible_region_sum
from tensor_cast.transformers.builtin_model.step5 import (
    Step5Config,
    Step5VLConfig,
    Step5DecoderLayer,
    Step5ExpertMLP,
    _step5_sequence_parallel_enabled,
    route_step5_gate,
)
from tensor_cast.transformers.custom_model_registry import get_model_profile
from tests.helpers.model_assets import vendored_model_config_path


FIXTURE = Path(vendored_model_config_path("stepfun-ai/Step-5-Preview")) / "config.json"


def tiny_config():
    config = json.loads(FIXTURE.read_text(encoding="utf-8"))
    text = config["text_config"]
    text.update(
        hidden_size=32,
        intermediate_size=64,
        vocab_size=128,
        num_hidden_layers=4,
        num_nextn_predict_layers=0,
        num_attention_heads=4,
        num_sliding_attention_heads=4,
        num_attention_groups=2,
        head_dim=16,
        moe_num_experts=4,
        moe_top_k=2,
        num_experts_per_tok=2,
        moe_intermediate_size=16,
        share_expert_dim=16,
        moe_layer_list=[3],
        moe_layers_enum="3",
        max_position_embeddings=1024,
        rope_scaling=None,
        attention_other_setting=None,
    )
    for key in ("layer_types", "rope_theta", "partial_rotary_factors", "swiglu_limits", "swiglu_limits_shared"):
        text[key] = text[key][:4]
    text["partial_rotary_factors"] = [1.0, 1.0, 1.0, 0.5]
    text["sparse_config"].update(
        proxy_dim=16, sparse_indexer_rope_dim=8, sparse_indexer_num_heads=4, num_provider_groups=2, topk=2
    )
    config["vision_config"].update(width=32, heads=4, layers=2, image_size=56, mlp_ratio=2.0)
    config["image_token_id"] = 127
    return config


def test_official_geometry_and_dense_boundaries():
    cfg = Step5VLConfig(**json.loads(FIXTURE.read_text(encoding="utf-8")))
    text = cfg.text_config
    assert text.model_type == "step5"
    assert text.num_hidden_layers == 92
    assert text.layer_types.count("full_attention") == 23
    assert text.layer_types.count("sliding_attention") == 69
    assert text.mlp_layer_types.count("sparse") == 88
    assert text.mlp_layer_types[:3] == ["dense"] * 3
    assert text.mlp_layer_types[-1] == "dense"
    assert (text.n_routed_experts, text.num_experts_per_tok, text.num_key_value_heads) == (352, 8, 4)
    assert text.sparse_config["topk"] * text.sparse_config["region_block_size"] == 4096
    assert cfg.vision_config.num_hidden_layers == 47
    assert get_model_profile("step5_vl").language_model_only_extra_paths == ("multi_modal_projector",)


def test_config_round_trip_preserves_sparse_and_moe_structure():
    cfg = Step5VLConfig(**tiny_config())
    restored = Step5VLConfig.from_dict(cfg.to_dict())
    assert restored.text_config.sparse_config == cfg.text_config.sparse_config
    assert restored.text_config.mlp_layer_types == ["dense", "dense", "dense", "sparse"]


@pytest.mark.parametrize("seq,query,cap", [(8, 8, 512), (1025, 1, 512), (40, 17, 16), (16, 8, 16)])
def test_causal_pair_count_against_explicit_mask(seq, query, cap):
    expected = sum(min(position + 1, cap) for position in range(seq - query, seq))
    assert capped_causal_pairs(seq, query, cap) == expected


@pytest.mark.parametrize("length", [1, 7, 8, 9, 16, 33])
def test_region_prefix_cost_counts_partial_regions(length):
    assert visible_region_sum(length, 8) == sum((p + 7) // 8 for p in range(1, length + 1))


def test_summary_cache_includes_pending_region_and_lengths():
    from tensor_cast.layers.step5 import Step5Attention

    cfg = Step5VLConfig(**tiny_config()).text_config
    with torch.device("meta"):
        attention = Step5Attention(cfg, 3)
    cache, num_blocks, block_size = attention.allocate_indexer_cache(4, 128, 2, 400)
    assert cache.dtype == torch.uint8
    assert cache.device.type == "meta"
    assert cache.numel() == (512 // 8) * 16 + 2 * (4 * 8 * 16 + 4)
    # The normalized span drives per-token accounting for arbitrary cache layouts.
    assert (num_blocks, block_size) == (4, 128)


def test_index_rope_has_independent_frequency_basis():
    from tensor_cast.layers.step5 import Step5Attention
    from transformers.models.step3p7.modeling_step3p7 import Step3p7RotaryEmbedding

    cfg = Step5VLConfig(**tiny_config()).text_config
    cfg.rope_parameters["full_attention"]["partial_rotary_factor"] = 1.0
    attention = Step5Attention(cfg, 3)
    x = torch.empty(1, 1, 32)
    positions = torch.tensor([[7]])
    main_cos, _ = Step3p7RotaryEmbedding(cfg)(x, positions, "full_attention")
    index_cos, _ = attention.index_rotary_emb(x, positions, "full_attention")
    assert index_cos.shape[-1] == 8
    assert not torch.allclose(index_cos, main_cos[..., :8])


def test_expert_clamps_after_silu_and_accumulates_in_fp32():
    from transformers.models.step3p7.modeling_step3p7 import Step3p7Experts

    cfg = Step5Config(**{k: v for k, v in tiny_config()["text_config"].items() if k != "model_type"})
    packed = Step3p7Experts(cfg, swiglu_limit=0.5)
    torch.manual_seed(5)
    with torch.no_grad():
        packed.gate_up_proj.normal_()
        packed.down_proj.normal_()
    expert = Step5ExpertMLP(packed, 0)
    x = torch.randn(2, 32)
    gate, up = torch.nn.functional.linear(x, packed.gate_up_proj[0]).chunk(2, -1)
    expected = torch.nn.functional.linear(
        torch.nn.functional.silu(gate).clamp(max=0.5) * up.clamp(-0.5, 0.5), packed.down_proj[0]
    )
    torch.testing.assert_close(expert(x), expected)


def test_pipeline_stage_without_embedding_restores_activation_dtype(monkeypatch):
    """Non-first PP stages own no embedding but must still restore the activation dtype.

    ``apply_stage_boundaries`` swaps ``embed_tokens`` for a ``PPMissingLayer`` after the
    stage model is built, so reading ``embed_tokens.weight.dtype`` here crashed every
    Step5 pipeline run with ``'PPMissingLayer' object has no attribute 'weight'``.
    """
    from transformers.models.step3p7.modeling_step3p7 import Step3p7TextModel
    from tensor_cast.pipeline_parallel import PPMissingLayer
    from tensor_cast.transformers.builtin_model.step5 import Step5TextModel

    cfg = Step5Config(**{k: v for k, v in tiny_config()["text_config"].items() if k != "model_type"})
    original_default_dtype = torch.get_default_dtype()
    try:
        # The model builder builds every parameter inside ``set_default_dtype()``.
        torch.set_default_dtype(torch.bfloat16)
        model = Step5TextModel(cfg)
        model.embed_tokens = PPMissingLayer()
        monkeypatch.setattr(
            Step3p7TextModel,
            "forward",
            lambda self, *args, **kwargs: (torch.zeros(1, 3, cfg.hidden_size, dtype=torch.float32),),
        )
        (hidden, *_) = model.forward(input_ids=None, position_ids=torch.zeros(1, 3, dtype=torch.int64))
    finally:
        torch.set_default_dtype(original_default_dtype)
    # fp32 residual stream handed to the next stage as the activation dtype.
    assert hidden.dtype == torch.bfloat16


@pytest.mark.parametrize("window,topk,expected_pairs", [(512, 0, 512), (0, 2, 16)])
def test_attention_cost_caps_window_or_selected_regions(window, topk, expected_pairs):
    q = torch.empty(1, 4, 16, device="meta", dtype=torch.bfloat16)
    cache = torch.empty(2, 20, 128, 2, 16, device="meta", dtype=torch.bfloat16)
    selected = torch.empty(1, 2, topk, device="meta", dtype=torch.int32) if topk else None
    args = (q, cache, selected, [1025], [1], window, topk, 8)
    op = torch.ops.tensor_cast.step5_attention.default
    result = op(*args)
    props = OpInvokeInfo(op, args, {}, result).get_perf_properties()
    assert result.shape == q.shape
    assert props.compute_ops[q.dtype].mma_ops == 4 * expected_pairs * 4 * 16
    assert props.memory_read_bytes < cache.numel() * cache.element_size()


def test_kv_read_sharing_is_per_layer_flavour():
    """Only the windowed flavour shares pages, and only while a tile is resident."""
    from tensor_cast.performance_model.builtin_model.step5 import KV_TILE_QUERIES

    assert shared_kv_pairs([16384], [16384], 8_000_000, SLIDING_KV_REUSE) == int(8_000_000 / SLIDING_KV_REUSE)
    # Below one full query tile there is no cross-tile reuse to exploit.
    assert shared_kv_pairs([KV_TILE_QUERIES], [KV_TILE_QUERIES], 65536, SLIDING_KV_REUSE) == 65536
    # A decode step (MTP: a handful of queries per sequence) keeps the bound.
    assert shared_kv_pairs([1025], [1], 1025, SLIDING_KV_REUSE) == 1025
    assert shared_kv_pairs([1025, 1025], [4, 4], 8192, SLIDING_KV_REUSE) == 8192
    # Selected regions of neighbouring queries do not overlap, so the block
    # sparse flavour never shares pages, not even in a 16384-query chunk.
    assert shared_kv_pairs([16384], [16384], 8_000_000, SPARSE_KV_REUSE) == 8_000_000


def test_prefill_attention_read_uses_measured_page_sharing():
    """Both measured prefill layers are reproduced from their KV access pattern.

    ATLAS-950 P measures 0.485 ms for a 16384-token sliding-window layer (the
    zero-reuse gather bound charges 1.86 ms, the 4x page sharing accounts for
    the gap) and 13.67 ms for a block-sparse layer (the gather bound, 12.89 ms,
    is what the scattered region set costs). The KV read must carry the
    per-flavour sharing while the MMA term stays on the causal pairs.
    """
    q = torch.empty(16384, 16, 192, device="meta", dtype=torch.bfloat16)
    cache = torch.empty(2, 129, 128, 1, 192, device="meta", dtype=torch.bfloat16)
    selected = torch.empty(16384, 1, 512, device="meta", dtype=torch.int32)
    op = torch.ops.tensor_cast.step5_attention.default
    for args, cap, reuse, measured in (
        ((q, cache, None, [16384], [16384], 512, 0, 8), 512, SLIDING_KV_REUSE, 0.485e-3),
        ((q, cache, selected, [16384], [16384], 0, 512, 8), 512 * 8, SPARSE_KV_REUSE, 13.67e-3),
    ):
        props = OpInvokeInfo(op, args, {}, op(*args)).get_perf_properties()
        pairs = capped_causal_pairs(16384, 16384, cap)
        kv_bytes = 2 * shared_kv_pairs([16384], [16384], pairs, reuse) * 1 * 192 * 2
        # Activation traffic (q read, selection list) rides on top of the KV gather.
        assert props.memory_read_bytes >= kv_bytes
        assert props.compute_ops[q.dtype].mma_ops == 4 * pairs * 16 * 192
        # The analytic layer time must land within +-10% of the measurement.
        assert abs(_attention_layer_time_s(props) / measured - 1) < 0.10


def _attention_layer_time_s(props):
    """Analytic roofline time of one attention layer on ATLAS-950."""
    from tensor_cast.device import DeviceProfile

    device = DeviceProfile.all_device_profiles["ATLAS_950_486T_96G"]
    bandwidth = device.memory_bandwidth_bytes_ps * device.memory_efficiency
    memory_s = (
        props.memory_read_bytes + props.memory_write_bytes + props.memory_readwrite_bytes
    ) / bandwidth
    compute_s = 0.0
    for dtype, ops in props.compute_ops.items():
        compute_s += ops.mma_ops / (device.mma_ops[dtype] * device.compute_efficiency)
        compute_s += ops.gp_ops / (device.gp_ops[dtype] * device.compute_efficiency)
    return max(compute_s, memory_s) + device.static_cost.mma_op_cost_s


def _attention_op_time_s(args, device_name="ATLAS_950_486T_96G"):
    """Full-model time of one ``step5_attention`` invoke, estimator included."""
    from tensor_cast.device import DeviceProfile
    from tensor_cast.performance_model.op_estimator_registry import get_op_estimator

    op = torch.ops.tensor_cast.step5_attention.default
    info = OpInvokeInfo(op, args, {}, op(*args))
    device = DeviceProfile.all_device_profiles[device_name]
    estimator = get_op_estimator(op, device_name) or get_op_estimator(op, None)
    return estimator(info, device).execution_time_s


def test_decode_attention_pays_the_sub_tile_gather_penalty():
    """A decode step holds far less than one query tile, so the gather scatters.

    ATLAS-950 D measures 13.24 us for a 32-query sliding layer and 50.06 us for
    the block-sparse one, against a 8.69 us / 33.74 us roofline: both flavours
    reach 2/3 of the modelled bandwidth because every KV page is fetched for a
    single query. A prefill chunk keeps a full 128-query tile in flight and must
    not be discounted.
    """
    from tensor_cast.performance_model.builtin_model.step5 import KV_SUBTILE_EFFICIENCY

    assert 0 < KV_SUBTILE_EFFICIENCY < 1
    q = torch.empty(32, 16, 192, device="meta", dtype=torch.bfloat16)
    cache = torch.empty(2, 1025, 128, 1, 192, device="meta", dtype=torch.bfloat16)
    selected = torch.empty(32, 1, 512, device="meta", dtype=torch.int32)
    for args, roofline_us, measured_us in (
        ((q, cache, None, [131072] * 8, [4] * 8, 512, 0, 8), 8.69, 13.24),
        ((q, cache, selected, [131072] * 8, [4] * 8, 0, 512, 8), 33.74, 50.06),
    ):
        props = OpInvokeInfo(torch.ops.tensor_cast.step5_attention.default, args, {}, q).get_perf_properties()
        assert abs(_attention_layer_time_s(props) * 1e6 / roofline_us - 1) < 0.05
        modelled_us = _attention_op_time_s(args) * 1e6
        assert abs(modelled_us / measured_us - 1) < 0.10, (modelled_us, measured_us)


def test_prefill_attention_keeps_the_streaming_roofline():
    """A saturated query tile re-reads the same pages, so no discount applies."""
    q = torch.empty(16384, 16, 192, device="meta", dtype=torch.bfloat16)
    cache = torch.empty(2, 129, 128, 1, 192, device="meta", dtype=torch.bfloat16)
    props_args = (q, cache, None, [16384], [16384], 512, 0, 8)
    props = OpInvokeInfo(
        torch.ops.tensor_cast.step5_attention.default, props_args, {}, q
    ).get_perf_properties()
    assert abs(_attention_op_time_s(props_args) / _attention_layer_time_s(props) - 1) < 1e-9


def test_qkv_norm_rope_is_one_pass_over_the_projection():
    """The fused kernel reads the qkv block once and writes q/k/v once.

    vLLM-Ascend's ``_split_qkv_norm_rope_192_kernel`` (and HuggingFace's CUDA
    fusion) do split + q/k RMSNorm + RoPE in a single kernel. Three separate
    kernels would round-trip q and k through HBM twice more, so the fused
    charge must be one read plus one write of the projection.
    """
    tokens, heads, kv_heads, head_dim = 16384, 16, 1, 192
    q = torch.empty(tokens, heads, head_dim, device="meta", dtype=torch.bfloat16)
    k = torch.empty(tokens, kv_heads, head_dim, device="meta", dtype=torch.bfloat16)
    v = torch.empty(tokens, kv_heads, head_dim, device="meta", dtype=torch.bfloat16)
    q_weight = torch.empty(head_dim, device="meta", dtype=torch.bfloat16)
    k_weight = torch.empty(head_dim, device="meta", dtype=torch.bfloat16)
    cos_sin = torch.empty(tokens, 2 * head_dim, device="meta", dtype=torch.bfloat16)
    op = torch.ops.tensor_cast.step5_qkv_norm_rope.default
    out = op(q, k, v, q_weight, k_weight, cos_sin, head_dim)
    assert [t.shape for t in out] == [q.shape, k.shape, v.shape]
    props = OpInvokeInfo(op, (q, k, v, q_weight, k_weight, cos_sin, head_dim), {}, out).get_perf_properties()
    projection_bytes = (q.numel() + k.numel() + v.numel()) * 2
    assert props.memory_write_bytes == projection_bytes
    assert props.memory_read_bytes == projection_bytes + cos_sin.numel() * 2 + 2 * head_dim * 2
    # One read + one write at the ATLAS-950 streaming bandwidth: ~71 us/layer,
    # i.e. below the 605 us the measured kernel needs, which is 8.5x that bound.
    assert _attention_layer_time_s(props) < 0.10e-3


def test_indexer_state_maintenance_is_charged_outside_the_score_gemm():
    """Region-summary upkeep is its own pass, not part of ``step5_indexer``."""
    tokens, dim, topk = 16384, 256, 512
    q = torch.empty(tokens, 4, dim, device="meta", dtype=torch.bfloat16)
    k = torch.empty(tokens, 1, dim, device="meta", dtype=torch.bfloat16)
    cache = torch.empty(1 << 20, device="meta", dtype=torch.uint8)
    op = torch.ops.tensor_cast.step5_indexer_state.default
    args = (q, k, k, cache, [tokens], [tokens], topk, 8, 1)
    props = OpInvokeInfo(op, args, {}, op(*args)).get_perf_properties()
    assert props.memory_readwrite_bytes == 2 * tokens * dim * 2
    assert props.memory_write_bytes == tokens * topk * 4 + tokens * 4
    assert props.compute_ops == {}


def test_indexer_state_pays_every_auxiliary_launch():
    """The measured layer runs twelve aux kernels, so the op pays twelve launches.

    The measured ATLAS-950 full-attention layer spends ~1.45 ms in
    ``_build_prefill_groups`` / ``_update_prefill`` / ``_write_ring`` /
    ``_append_current_region_kernel`` / ``_update_verify`` / ``ComputeFAMetadata``
    over ~51 MB of traffic, i.e. it is launch bound: modelling the pass as one
    operator would charge one launch for twelve. The bytes stay the roofline;
    only the launch count is asserted here.
    """
    tokens, dim, topk = 16384, 256, 512
    q = torch.empty(tokens, 4, dim, device="meta", dtype=torch.bfloat16)
    k = torch.empty(tokens, 1, dim, device="meta", dtype=torch.bfloat16)
    cache = torch.empty(1 << 20, device="meta", dtype=torch.uint8)
    op = torch.ops.tensor_cast.step5_indexer_state.default
    args = (q, k, k, cache, [tokens], [tokens], topk, 8, 1)
    props = OpInvokeInfo(op, args, {}, op(*args)).get_perf_properties()
    assert props.extra_static_cost_count == INDEXER_STATE_KERNELS - 1
    # The launch floor, not the payload, is what a twelve-kernel pass adds.
    device = DeviceProfile.all_device_profiles["ATLAS_950_486T_96G"]
    result = _estimate_default(OpInvokeInfo(op, args, {}, op(*args)), device)
    assert result.statistics["static_cost_time_s"] == pytest.approx(
        device.static_cost.gp_op_cost_s * INDEXER_STATE_KERNELS
    )
    assert result.execution_time_s * 1e6 == pytest.approx(38.0, abs=6.0)


@pytest.mark.parametrize("decode,tp", [(False, 1), (True, 1), (False, 2), (True, 2), (True, 4)])
def test_text_prefill_decode_operator_counts(tmp_path, decode, tp):
    cfg = tiny_config()
    (tmp_path / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    user = UserInputConfig(
        model_id=str(tmp_path),
        num_queries=1,
        query_len=1 if decode else 8,
        context_length=32 if decode else 0,
        decode=decode,
        world_size=tp,
        tp_size=tp,
        quantize_linear_action=QuantizeLinearAction.DISABLED,
        disable_repetition=True,
    )
    report = run_simulation_verification(user)
    assert report.passed, report.simulation.get("traceback", report.to_dict())


@pytest.mark.parametrize("compiled", [False, True])
def test_image_prefill_and_compiled_text(tmp_path, compiled):
    (tmp_path / "config.json").write_text(json.dumps(tiny_config()), encoding="utf-8")
    user = UserInputConfig(
        model_id=str(tmp_path),
        num_queries=1,
        query_len=8,
        quantize_linear_action=QuantizeLinearAction.DISABLED,
        disable_repetition=True,
        do_compile=compiled,
        image_batch_size=None if compiled else 1,
        image_height=None if compiled else 56,
        image_width=None if compiled else 56,
    )
    report = run_simulation_verification(user)
    assert report.passed, report.simulation.get("traceback", report.to_dict())


def mtp_tiny_config(num_mtp_layers=3):
    """Tiny Step5 VL config carrying the checkpoint's trailing MTP layers.

    The hub checkpoint pads every per-layer array with one entry per MTP layer;
    reproduce that layout so the config split and the MTP block build are both
    exercised on the same contract as ``stepfun-ai/Step-5-Preview``.
    """
    config = tiny_config()
    text = config["text_config"]
    text["num_nextn_predict_layers"] = num_mtp_layers
    for key, value in (
        ("layer_types", "sliding_attention"),
        ("rope_theta", 10000.0),
        ("partial_rotary_factors", 1.0),
        ("swiglu_limits", 7.0),
        ("swiglu_limits_shared", 7.0),
    ):
        text[key] = list(text[key]) + [value] * num_mtp_layers
    return config


def mtp_user_input(model_id, *, tp=1, decode=False, compile_model=False, speculative_tokens=3):
    return UserInputConfig(
        model_id=str(model_id),
        num_queries=1,
        query_len=1 if decode else 8,
        context_length=32 if decode else 0,
        decode=decode,
        world_size=tp,
        tp_size=tp,
        quantize_linear_action=QuantizeLinearAction.DISABLED,
        disable_repetition=True,
        do_compile=compile_model,
        speculative_method="mtp",
        num_speculative_tokens=speculative_tokens,
        num_speculative_tokens_explicit=True,
    )


def test_config_splits_mtp_layer_arrays():
    text = Step5VLConfig(**mtp_tiny_config(3)).text_config
    assert text.num_nextn_predict_layers == 3
    # The main stack keeps exactly its own entries; the MTP tail is split off.
    assert text.layer_types == ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"]
    assert text.mtp_layer_types == ["sliding_attention"] * 3
    assert text.mlp_layer_types == ["dense", "dense", "dense", "sparse"]
    # The checkpoint's MTP blocks carry a plain MLP, not the shared-expert MoE.
    assert text.mtp_mlp_layer_types == ["dense"] * 3
    # Trailing swiglu bounds are restored so an MTP block can index them directly.
    assert len(text.swiglu_limits) == 7
    assert text.swiglu_limits[4:] == [7.0] * 3
    assert text.swiglu_limits_shared[4:] == [7.0] * 3


def test_mtp_block_matches_checkpoint_structure():
    from tensor_cast.layers.step5 import step5_layer_type
    from tensor_cast.transformers.builtin_model.step5 import Step5DecoderLayer, Step5MLP

    text = Step5VLConfig(**mtp_tiny_config(3)).text_config
    mtp_idx = text.num_hidden_layers
    assert step5_layer_type(text, mtp_idx) == "sliding_attention"
    with torch.device("meta"):
        layer = Step5DecoderLayer(text, mtp_idx)
    # Checkpoint layers 92-94 are dense sliding-attention blocks: no indexer,
    # local attention window, dense SwiGLU MLP clamped at the declared bound.
    assert layer.attention_type == "sliding_attention"
    assert layer.self_attn.is_sparse_layer is False
    assert layer.self_attn.is_local_attention is True
    assert layer.self_attn.sliding_window == text.sliding_window
    assert not hasattr(layer.self_attn, "index_query")
    assert isinstance(layer.mlp, Step5MLP)
    assert layer.mlp.limit == 7.0
    assert not hasattr(layer.mlp, "experts")
    assert layer.self_attn.q_proj.weight.shape == (4 * 16, 32)
    assert layer.self_attn.g_proj.weight.shape == (4, 32)


def test_mtp_requires_checkpoint_declared_layers(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps(tiny_config()), encoding="utf-8")
    report = run_simulation_verification(mtp_user_input(tmp_path, speculative_tokens=1))
    assert not report.passed
    traceback = report.simulation.get("traceback", "")
    assert "declares no MTP layers" in traceback


def test_mtp_rejects_more_layers_than_checkpoint(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps(mtp_tiny_config(3)), encoding="utf-8")
    report = run_simulation_verification(mtp_user_input(tmp_path, speculative_tokens=5))
    assert not report.passed
    traceback = report.simulation.get("traceback", "")
    assert "declares 3 native MTP layer(s)" in traceback


@pytest.mark.parametrize("decode,tp", [(False, 1), (True, 1), (False, 2), (True, 2), (False, 4), (True, 4)])
def test_text_mtp_prefill_decode_operator_counts(tmp_path, decode, tp):
    (tmp_path / "config.json").write_text(json.dumps(mtp_tiny_config(3)), encoding="utf-8")
    report = run_simulation_verification(mtp_user_input(tmp_path, tp=tp, decode=decode))
    assert report.passed, report.simulation.get("traceback", report.to_dict())
    attention = next(check for check in report.key_op_checks if check.category == "attention")
    # Four main-stack layers plus three MTP steps, one attention op each.
    assert attention.op_breakdown["tensor_cast.step5_attention.default"] == 4 + 3
    # The MTP-enabled case degrades count equality on purpose; only warnings.
    assert all(issue.severity == "warning" for issue in report.issues)


@pytest.mark.parametrize("tp", [1, 4])
def test_mtp_compiled_text(tmp_path, tp):
    (tmp_path / "config.json").write_text(json.dumps(mtp_tiny_config(3)), encoding="utf-8")
    report = run_simulation_verification(mtp_user_input(tmp_path, tp=tp, compile_model=True))
    assert report.passed, report.simulation.get("traceback", report.to_dict())
    attention = next(check for check in report.key_op_checks if check.category == "attention")
    assert attention.op_breakdown["tensor_cast.step5_attention.default"] == 4 + 3


def _tp_geometry_model(num_heads, num_groups, tp_size):
    from types import SimpleNamespace

    text_config = SimpleNamespace(num_attention_heads=num_heads, num_key_value_heads=num_groups)
    parallel_config = SimpleNamespace(tensor_parallel_size=tp_size)
    return SimpleNamespace(
        text_config=text_config,
        model_config=SimpleNamespace(parallel_config=parallel_config),
    )


def test_tp_geometry_accepts_group_partition_and_replication():
    from tensor_cast.transformers.builtin_model.step5 import _validate_step5_tp_geometry

    # Production layout partitions the four KV groups; above them the groups
    # replicate, matching the checkpoint's own _groups_per_rank rule.
    _validate_step5_tp_geometry(_tp_geometry_model(64, 4, 1))
    _validate_step5_tp_geometry(_tp_geometry_model(64, 4, 2))
    _validate_step5_tp_geometry(_tp_geometry_model(64, 4, 4))
    _validate_step5_tp_geometry(_tp_geometry_model(64, 4, 8))
    _validate_step5_tp_geometry(_tp_geometry_model(64, 4, 64))


def test_tp_geometry_rejects_fractional_groups():
    from tensor_cast.transformers.builtin_model.step5 import _validate_step5_tp_geometry

    with pytest.raises(ValueError, match="not divisible by tp_size=6"):
        _validate_step5_tp_geometry(_tp_geometry_model(64, 4, 6))
    with pytest.raises(ValueError, match="one must divide the other"):
        _validate_step5_tp_geometry(_tp_geometry_model(12, 4, 6))


def test_image_prefill_with_mtp(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps(mtp_tiny_config(3)), encoding="utf-8")
    user = UserInputConfig(
        model_id=str(tmp_path),
        num_queries=1,
        query_len=8,
        quantize_linear_action=QuantizeLinearAction.DISABLED,
        disable_repetition=True,
        image_batch_size=1,
        image_height=56,
        image_width=56,
        speculative_method="mtp",
        num_speculative_tokens=3,
        num_speculative_tokens_explicit=True,
    )
    report = run_simulation_verification(user)
    assert report.passed, report.simulation.get("traceback", report.to_dict())
    vision_attention = next(check for check in report.key_op_checks if check.category == "attention")
    assert vision_attention.op_breakdown["tensor_cast.step5_attention.default"] == 4 + 3


def test_step5_norms_use_one_fused_rms_norm_kernel():
    """Step5 normalizes an fp32 residual, which must not stay 8 elementwise nodes.

    ``Step3p7RMSNorm`` upcasts to fp32 and casts back with ``type_as``, but with
    ``fp32_residual_connection=True`` both casts are no-ops, so the traced graph
    keeps the pure fp32 in-place form that none of the shared RMSNorm patterns
    covers (they all carry a leading upcast and a trailing cast). The adapter
    therefore emits the fused operator itself.
    """
    from transformers.models.step3p7.modeling_step3p7 import Step3p7RMSNorm

    from tensor_cast.compilation import get_backend
    from tensor_cast.device import TEST_DEVICE
    from tensor_cast.performance_model.analytic import AnalyticPerformanceModel
    from tensor_cast.runtime import Runtime
    from tensor_cast.transformers.builtin_model.step5 import _apply_step5_fused_norms

    class Layer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.norm = Step3p7RMSNorm(32, 1e-5)

        def forward(self, hidden_states, attn_out):
            # Step5DecoderLayer with fp32_residual_connection=True.
            residual = hidden_states.float() + attn_out.float()
            return self.norm(residual)

    layer = Layer().to("meta")
    _apply_step5_fused_norms(layer)
    compiled = torch.compile(layer, backend=get_backend(), fullgraph=True)
    hidden_states = torch.empty((1, 4, 32), dtype=torch.bfloat16, device="meta")
    attn_out = torch.empty((1, 4, 32), dtype=torch.bfloat16, device="meta")
    with torch.no_grad(), Runtime(AnalyticPerformanceModel(TEST_DEVICE), TEST_DEVICE) as runtime:
        output = compiled(hidden_states, attn_out)
    assert output.dtype == torch.float32
    table = runtime.table_averages()
    # Residual add + normalization collapse into one fused kernel.
    assert "tensor_cast.add_rms_norm" in table or "tensor_cast.rms_norm" in table
    assert "aten.pow.Tensor_Scalar" not in table
    assert "aten.mean.dim" not in table
    assert "aten.rsqrt.default" not in table


def test_fp32_residual_post_attention_norm_is_one_fused_kernel():
    """The fp32 residual path must dispatch fused add + RMSNorm + cast.

    vLLM-Ascend runs ``fused_add_rms_norm_cast``: a bf16 layer output is added
    into the fp32 residual, normalized and cast back. Emitting that as one
    operator (instead of ``residual + attn.float()`` followed by the RMSNorm)
    also keeps the row-parallel ``all_reduce`` as the norm's direct producer,
    which is the shape the sequence-parallel pass rewrites into
    reduce_scatter + local norm + all_gather.
    """
    from tensor_cast.compilation import get_backend
    from tensor_cast.device import TEST_DEVICE
    from tensor_cast.performance_model.analytic import AnalyticPerformanceModel
    from tensor_cast.runtime import Runtime

    config = Step5Config(**tiny_config()["text_config"])
    # The builder creates parameters under the activation dtype, which is where
    # the layer reads ``activation_dtype`` from.
    default_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        layer = Step5DecoderLayer(config, 0).to("meta")
    finally:
        torch.set_default_dtype(default_dtype)
    fused = torch.compile(layer._fused_post_attention_norm, backend=get_backend(), fullgraph=True)
    attn = torch.empty((1, 8, 32), dtype=torch.bfloat16, device="meta")
    residual = torch.empty((1, 8, 32), dtype=torch.float32, device="meta")
    with torch.no_grad(), Runtime(AnalyticPerformanceModel(TEST_DEVICE), TEST_DEVICE) as runtime:
        normalized, residual_out = fused(attn, residual)
    # The low-precision activation feeds the next projection; the residual stays fp32.
    assert normalized.dtype == torch.bfloat16
    assert residual_out.dtype == torch.float32
    table = runtime.table_averages()
    # One fused kernel replaces the separate add + upcast + RMSNorm chain, and
    # its epilogue already produces both dtypes, so no upcast of the residual
    # (``prims.convert_element_type``) is left in the graph.
    assert "tensor_cast.add_rms_norm_fp32_residual" in table
    assert "tensor_cast.add_rms_norm2" not in table
    assert "aten.add.Tensor" not in table
    assert "prims.convert_element_type.default" not in table


def _run_compiled_ffn_activation(module):
    """Compile a Step5 FFN block and return the operator names it dispatched."""
    from tensor_cast.compilation import get_backend
    from tensor_cast.device import TEST_DEVICE
    from tensor_cast.performance_model.analytic import AnalyticPerformanceModel
    from tensor_cast.runtime import Runtime

    module = module.to("meta")
    compiled = torch.compile(module, backend=get_backend(), fullgraph=True)
    x = torch.empty((1, 5, 32), dtype=torch.bfloat16, device="meta")
    with torch.no_grad(), Runtime(AnalyticPerformanceModel(TEST_DEVICE), TEST_DEVICE) as runtime:
        compiled(x)
    return runtime


@pytest.mark.parametrize("block", ["dense", "shared", "routed"])
def test_ffn_activation_compiles_to_one_fused_step5_swiglu(block):
    """Every Step5 FFN must dispatch a single clamp-after-SiLU activation.

    Spelling the checkpoint's ``silu(gate).clamp(max=limit) * clamp(up)`` out as
    separate elementwise nodes also hid the gate/up pair from the sink-split
    rewrite, which left every routed expert with its own down projection
    instead of one grouped matmul.
    """
    from tensor_cast.transformers.builtin_model.step5 import Step5MLP

    cfg = Step5Config(**{k: v for k, v in tiny_config()["text_config"].items() if k != "model_type"})
    if block == "routed":
        from transformers.models.step3p7.modeling_step3p7 import Step3p7Experts

        packed = Step3p7Experts(cfg, swiglu_limit=7.0)
        module = Step5ExpertMLP(packed, 0)
    else:
        module = Step5MLP(cfg, 3, is_shared_expert=block == "shared")

    runtime = _run_compiled_ffn_activation(module)
    names = [str(event.op_invoke_info.func) for event in runtime.event_list]
    activations = [event.op_invoke_info for event in runtime.event_list if "swiglu" in str(event.op_invoke_info.func)]

    assert names.count("tensor_cast.step5_swiglu.default") == 1
    assert not any("clamp_" in name for name in names)
    assert not any(name.endswith("tensor_cast.silu.default") for name in names)
    activation = activations[0]
    assert activation.args[2] == module.limit
    assert activation.get_perf_properties().compute_ops[torch.bfloat16].gp_ops == activation.args[0].numel() * 11


class _RouterGate(torch.nn.Module):
    """The Step5 gate surface ``route_step5_gate`` consumes."""

    def __init__(self, experts: int, hidden: int) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.empty((experts, hidden), dtype=torch.float32, device="meta"))
        self.routed_scaling_factor = 3.0
        self.norm_expert_weight = True
        self.e_score_correction_bias = torch.zeros(experts, dtype=torch.float32, device="meta")


def test_router_reads_exactly_the_tokens_the_moe_block_is_handed():
    """No EP-domain widening: the gate runs on its own rows.

    The measured gate GEMM is ``[8,4096] x [352,4096]`` for a 32-token decode
    step at TP4 and ``[4096,4096] x [352,4096]`` for a 16384-token prefill chunk,
    i.e. exactly the sequence shard the layer reduce-scattered, and
    ``MoeGatingTopK`` then reads those same rows. A gateway that multiplied the
    domain by ``EP`` produced a ``[256,352]`` gating block in decode and had to
    slice the result back to the rank's own tokens.
    """
    gate = _RouterGate(experts=352, hidden=64)
    hidden = torch.empty((8, 64), dtype=torch.bfloat16, device="meta")
    indices, weights = route_step5_gate(gate, hidden, 8)
    assert indices.shape == (8, 8)
    assert weights.shape == (8, 8)
    assert weights.dtype == torch.bfloat16


def test_sequence_parallel_needs_the_compilation_flag_and_expert_parallel(monkeypatch):
    """FlashComm1 is opt-in, and only for a TP x EP deployment.

    ``use_sequence_parallel_moe`` is true when every rank is TP-sharded *and*
    expert parallelism spans more than one rank; with either missing, vLLM-Ascend
    keeps the historical full-token layout and so does the simulation.
    """
    from tensor_cast import config as tensor_cast_config

    def model(tp_size: int, ep_size: int):
        parallel = types.SimpleNamespace(tensor_parallel_size=tp_size, expert_parallel_size=ep_size)
        return types.SimpleNamespace(model_config=types.SimpleNamespace(parallel_config=parallel))

    monkeypatch.setattr(tensor_cast_config.compilation.passes, "enable_sequence_parallel", False)
    assert not _step5_sequence_parallel_enabled(model(4, 4))
    monkeypatch.setattr(tensor_cast_config.compilation.passes, "enable_sequence_parallel", True)
    assert _step5_sequence_parallel_enabled(model(4, 4))
    assert not _step5_sequence_parallel_enabled(model(1, 4))
    assert not _step5_sequence_parallel_enabled(model(4, 1))


def test_sequence_parallel_layer_hands_the_moe_a_shard():
    """The MoE block must not shard (or gather) the shard a second time."""
    from tensor_cast.model_config import MoEConfig

    assert MoEConfig(module_name="m").input_is_sequence_parallel is False
    assert MoEConfig(module_name="m", input_is_sequence_parallel=True).input_is_sequence_parallel is True


def _collect_runtime_events(user_input):
    """Run one case and return its ordered runtime events, like ``run_verification``."""
    from tensor_cast.core.input_generator import generate_inputs
    from tensor_cast.core.model_runner import ModelRunner

    runtime = ModelRunner(user_input)
    events = []
    runtime.run_inference(
        generate_inputs_func=generate_inputs,
        runtime_observer=lambda observer: events.extend(observer.event_list),
    )
    return events


def _token_domain_events(events, op_name, hidden_size):
    """Events of ``op_name`` whose trailing dim is the token-domain hidden size.

    The LM head all-gathers its vocab-sharded logits in the same operator, so the
    hidden size is what separates the token domain from the vocab domain.
    """
    return [
        event
        for event in events
        if str(event.op_invoke_info.func) == op_name and event.op_invoke_info.args[0].shape[-1] == hidden_size
    ]


def test_flashcomm1_keeps_every_layer_on_the_rank_local_shard(tmp_path, monkeypatch):
    """One gather per layer, one reduce-scatter back, one model-exit gather.

    vLLM-Ascend's ``AscendStep5DecoderLayer`` all-gathers only the normalized
    activation for attention, reduce-scatters the row-parallel ``o_proj`` back
    onto the shard, and runs the router and the experts there; the dense FFN
    gathers around its own block. Nothing all-reduces, and the single full-token
    gather of the pass sits at the model exit before the final norm.
    """
    from tensor_cast import config as tensor_cast_config

    cfg = tiny_config()
    (tmp_path / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    layers = int(cfg["text_config"]["num_hidden_layers"])
    hidden = int(cfg["text_config"]["hidden_size"])
    tokens, tp_size = 8, 2
    user = UserInputConfig(
        model_id=str(tmp_path),
        num_queries=1,
        query_len=tokens,
        world_size=tp_size,
        tp_size=tp_size,
        ep_size=tp_size,
        quantize_linear_action=QuantizeLinearAction.DISABLED,
        disable_repetition=True,
    )
    monkeypatch.setattr(tensor_cast_config.compilation.passes, "enable_sequence_parallel", True)
    events = _collect_runtime_events(user)
    shard = tokens // tp_size
    # ``moe_gating_top_k_sigmoid`` runs once per MoE layer, everything else dense.
    moe_layers = sum(
        1 for event in events if str(event.op_invoke_info.func) == "tensor_cast.moe_gating_top_k_sigmoid.default"
    )
    dense_layers = layers - moe_layers
    assert 0 < moe_layers < layers + 1

    assert not [e for e in events if str(e.op_invoke_info.func) == "tensor_cast.all_reduce.default"]
    reduce_scatter = _token_domain_events(events, "tensor_cast.reduce_scatter.default", hidden)
    # One per layer for the o_proj epilogue, one more around each dense FFN.
    assert len(reduce_scatter) == layers + dense_layers
    assert [e.op_invoke_info.args[0].shape[-2] for e in reduce_scatter] == [tokens] * (layers + dense_layers)

    gathers = _token_domain_events(events, "tensor_cast.all_gather.default", hidden)
    # One per layer for attention, one around each dense FFN, one model exit.
    assert len(gathers) == layers + dense_layers + 1
    assert [e.op_invoke_info.args[0].shape[-2] for e in gathers] == [shard] * (layers + dense_layers + 1)

    # The router, the gating and the experts read the shard, never the full chunk.
    router_inputs = [
        event.op_invoke_info.args[0].shape[-2]
        for event in events
        if str(event.op_invoke_info.func) == "tensor_cast.step5_router_gemm.default"
    ]
    assert router_inputs == [shard] * moe_layers
    gating = [
        event.op_invoke_info.args[0].shape
        for event in events
        if str(event.op_invoke_info.func) == "tensor_cast.moe_gating_top_k_sigmoid.default"
    ]
    assert gating == [(1, shard, cfg["text_config"]["moe_num_experts"])] * moe_layers


def test_shared_expert_stays_data_parallel_under_flashcomm1(tmp_path, monkeypatch):
    """Measured shared-expert DP: replicated weights, the layer's own rows.

    vLLM-Ascend builds the shared expert as
    ``Step5MLP(..., reduce_results=..., sequence_parallel=SP)``; with FlashComm1 on,
    ``replicate = sequence_parallel and not shard_sequence_parallel`` makes both
    projections ``disable_tp`` replicas and runs them on the sequence shard the
    decoder layer already holds -- no TP all-reduce, no extra gather. The measured
    decode block shows exactly that: ``gate_up [8,4096] x [3072,4096]``, i.e. 8 of
    the 32 tokens (the TP shard) and the full 3072 width. ``enable_shared_expert_dp``
    is what keeps the weights replicated when the model is built without SP; the
    simulation follows the same layout by construction, and this test pins it.
    """
    from tensor_cast import config as tensor_cast_config
    from tensor_cast.transformers.builtin_model.step5 import Step5MLP

    cfg = tiny_config()
    (tmp_path / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    hidden = int(cfg["text_config"]["hidden_size"])
    share = int(cfg["text_config"]["share_expert_dim"])
    tokens, tp_size = 8, 2
    user = UserInputConfig(
        model_id=str(tmp_path),
        num_queries=1,
        query_len=tokens,
        world_size=tp_size,
        tp_size=tp_size,
        ep_size=tp_size,
        quantize_linear_action=QuantizeLinearAction.DISABLED,
        disable_repetition=True,
    )
    monkeypatch.setattr(tensor_cast_config.compilation.passes, "enable_sequence_parallel", True)

    from tensor_cast.core.model_runner import ModelRunner

    shared = [
        module
        for module in ModelRunner(user).model._inner.modules()
        if isinstance(module, Step5MLP) and getattr(module, "intermediate_size", None) == share
    ]
    assert shared
    for module in shared:
        # Replicated weights: full width, not ``share // tp``.
        assert module.gate_proj.weight.shape == (share, hidden)
        assert module.up_proj.weight.shape == (share, hidden)
        assert module.down_proj.weight.shape == (hidden, share)

    rows = []
    layer_forward = Step5MLP.forward

    def forward(self, hidden_states):
        if getattr(self, "intermediate_size", None) == share:
            rows.append(tuple(hidden_states.shape))
        return layer_forward(self, hidden_states)

    monkeypatch.setattr(Step5MLP, "forward", forward)
    events = _collect_runtime_events(user)
    shard = tokens // tp_size
    # One call per MoE layer, on the layer's shard (4 of 8 rows), never on the
    # whole chunk and never on an exchanged (expert-major) buffer.
    assert rows == [(1, shard, hidden)]
    assert not [event for event in events if str(event.op_invoke_info.func) == "tensor_cast.all_reduce.default"]
    # The MoE block still routes and dispatches on the same shard.
    router_rows = [
        event.op_invoke_info.args[0].shape[-2]
        for event in events
        if str(event.op_invoke_info.func) == "tensor_cast.step5_router_gemm.default"
    ]
    assert router_rows == [shard]


def test_shared_expert_tp_shards_the_projections_and_reduces_once(tmp_path, monkeypatch):
    """``--enable-shared-expert-tp`` really shards the shared expert.

    The tp_plan pattern is ``{prefix}.*.shared_expert*.gate_proj``. ``fnmatch``
    expands ``*`` across dots, so it already matches Step5's deeper
    ``...moe.fused_moe.shared_experts.gate_proj`` path -- the switch is not a
    no-op, and this test pins that contract: both column projections become
    ``share // tp`` wide, the row-parallel down projection keeps
    ``reduce_output=False`` (the MoE block reduces once, see
    ``ParallelMoELayer._run_shared_experts``), and the pass pays exactly one
    ``all_reduce`` per MoE layer. Without the switch the projections stay full
    width and no all-reduce is issued (the measured shared-expert DP layout).
    """
    from tensor_cast import config as tensor_cast_config
    from tensor_cast.transformers.builtin_model.step5 import Step5MLP

    cfg = tiny_config()
    (tmp_path / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    hidden = int(cfg["text_config"]["hidden_size"])
    share = int(cfg["text_config"]["share_expert_dim"])
    tokens, tp_size = 8, 2
    user = UserInputConfig(
        model_id=str(tmp_path),
        num_queries=1,
        query_len=tokens,
        world_size=tp_size * tp_size,
        tp_size=tp_size,
        ep_size=tp_size * tp_size,
        quantize_linear_action=QuantizeLinearAction.DISABLED,
        disable_repetition=True,
        shared_expert_tp_size=tp_size,
    )
    monkeypatch.setattr(tensor_cast_config.compilation.passes, "enable_sequence_parallel", True)

    from tensor_cast.core.model_runner import ModelRunner

    def shared_projections(shared_expert_tp_size):
        user.shared_expert_tp_size = shared_expert_tp_size
        return [
            module
            for module in ModelRunner(user).model._inner.modules()
            if isinstance(module, Step5MLP) and getattr(module, "intermediate_size", None) == share
        ]

    sharded = shared_projections(tp_size)
    assert sharded
    for module in sharded:
        assert module.gate_proj.weight.shape == (share // tp_size, hidden)
        assert module.up_proj.weight.shape == (share // tp_size, hidden)
        assert module.down_proj.weight.shape == (hidden, share // tp_size)
        assert not getattr(module.down_proj, "reduce_output", True)

    replicated = shared_projections(1)
    assert replicated
    for module in replicated:
        assert module.gate_proj.weight.shape == (share, hidden)
        assert module.down_proj.weight.shape == (hidden, share)

    user.shared_expert_tp_size = tp_size
    events = _collect_runtime_events(user)
    reductions = [event for event in events if str(event.op_invoke_info.func) == "tensor_cast.all_reduce.default"]
    # Exactly one MoE-side reduction per MoE layer (the shared-expert epilogue);
    # every other TP reduction is a reduce-scatter under FlashComm1.
    assert len(reductions) == 1
    assert reductions[0].op_invoke_info.args[0].shape == (tokens // tp_size, hidden)


def test_flashcomm1_keeps_the_mtp_verify_window_whole(tmp_path, monkeypatch):
    """The draft block still sees every verify position under FlashComm1.

    ``Step5MultiTokenPredictorLayer`` concatenates ``inputs_embeds`` with
    ``previous_hidden_states`` and the proposal LM head indexes the whole window,
    so the draft block gathers the rank-local shard back to the window on both
    sides. Without that the concatenation sees a shard and the MTP pass fails on
    a domain mismatch instead of simulating.
    """
    from tensor_cast import config as tensor_cast_config

    (tmp_path / "config.json").write_text(json.dumps(mtp_tiny_config(3)), encoding="utf-8")
    window, tp_size = 4, 2
    user = UserInputConfig(
        model_id=str(tmp_path),
        num_queries=1,
        query_len=window,
        context_length=32,
        decode=True,
        world_size=tp_size,
        tp_size=tp_size,
        ep_size=tp_size,
        quantize_linear_action=QuantizeLinearAction.DISABLED,
        disable_repetition=True,
        speculative_method="mtp",
        num_speculative_tokens=3,
        num_speculative_tokens_explicit=True,
    )
    monkeypatch.setattr(tensor_cast_config.compilation.passes, "enable_sequence_parallel", True)
    events = _collect_runtime_events(user)
    hidden = int(mtp_tiny_config(3)["text_config"]["hidden_size"])
    shard = window // tp_size
    assert not [e for e in events if str(e.op_invoke_info.func) == "tensor_cast.all_reduce.default"]
    gathers = _token_domain_events(events, "tensor_cast.all_gather.default", hidden)
    # Every gather starts on the shard: the MTP window gather re-reads the
    # draft layer's rank-local output instead of a tensor already grown to the
    # window, and the model exit gathers the target stack's shard once.
    assert [e.op_invoke_info.args[0].shape[-2] for e in gathers] == [shard] * len(gathers)
    assert len(gathers) == 4 + 3 + 1 + 3 + 3 + 3

    # The window itself is restored: every draft block concatenates its
    # embeddings with four ``previous_hidden_states`` rows, not with a shard.
    draft_cat_rows = [
        event.op_invoke_info.args[0][0].shape[-2]
        for event in events
        if str(event.op_invoke_info.func) == "aten.cat.default"
        and isinstance(event.op_invoke_info.args[0], (list, tuple))
        and len(event.op_invoke_info.args[0]) == 2
        and all(getattr(arg, "shape", (0,))[-2:] == (window, hidden) for arg in event.op_invoke_info.args[0])
    ]
    assert draft_cat_rows == [window] * 3
