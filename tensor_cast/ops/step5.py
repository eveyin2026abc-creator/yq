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


"""Shape-only Step5 sparse index, attention and qkv-epilogue operators."""

from typing import Optional, Tuple

import torch

from ..utils import register_tensor_cast_op


@register_tensor_cast_op("step5_qkv_norm_rope")
def step5_qkv_norm_rope(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos_sin: torch.Tensor,
    rotary_dim: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Split the fused qkv projection and apply q/k RMSNorm + RoPE in one kernel.

    vLLM-Ascend runs this as ``_split_qkv_norm_rope_192_kernel``: the single
    qkv projection output is split into q/k/v, q and k are RMS-normalised over
    the head dimension and rotated, and all three are written back. HuggingFace
    fuses the same three steps for its CUDA path, and the CPU fallback is the
    only decomposition that runs them as separate kernels.

    Args:
        query: (tokens, heads, head_dim) slice of the qkv projection.
        key: (tokens, kv_heads, head_dim) slice of the qkv projection.
        value: (tokens, kv_heads, head_dim) slice of the qkv projection.
        q_weight: (head_dim,) q RMSNorm weight.
        k_weight: (head_dim,) k RMSNorm weight.
        cos_sin: (tokens, rotary_dim * 2) concatenated cos/sin.
        rotary_dim: rotated width of the head.

    Returns:
        (query_out, key_out, value_out) with the input shapes.
    """
    del q_weight, k_weight, cos_sin, rotary_dim
    return torch.empty_like(query), torch.empty_like(key), torch.empty_like(value)


@register_tensor_cast_op("step5_indexer_state", mutates_args=("cache",))
def step5_indexer_state(
    query: torch.Tensor,
    key: torch.Tensor,
    z: torch.Tensor,
    cache: torch.Tensor,
    seq_lens: list[int],
    query_lens: list[int],
    topk: int,
    region_size: int,
    provider_groups: int,
) -> torch.Tensor:
    """Maintain the region summaries the Step5 selector scores.

    vLLM-Ascend splits this out of the score GEMM: ``_build_prefill_groups``
    assigns tokens to scoring groups, ``_update_prefill`` / ``_write_ring``
    push the pending K/Z rows into the ring and refresh the FP8 region summary
    of every completed region, and ``_append_current_region_kernel`` records
    the partial region each token still belongs to. They run once per
    full-attention layer before ``IndexerRegionScore``.
    """
    if region_size <= 0 or provider_groups <= 0:
        raise ValueError("Step5 sparse dimensions must be positive")
    if len(seq_lens) != len(query_lens):
        raise ValueError("Step5 packed lengths must match")
    return torch.empty_like(cache)


@register_tensor_cast_op("step5_indexer", mutates_args=("cache",))
def step5_indexer(
    query: torch.Tensor,
    key: torch.Tensor,
    z: torch.Tensor,
    weights: torch.Tensor,
    cache: torch.Tensor,
    seq_lens: list[int],
    query_lens: list[int],
    topk: int,
    region_size: int,
    provider_groups: int,
) -> torch.Tensor:
    if topk <= 0 or region_size <= 0 or provider_groups <= 0:
        raise ValueError("Step5 sparse dimensions must be positive")
    return torch.empty((query.shape[0], provider_groups, topk), device=query.device, dtype=torch.int32)


@register_tensor_cast_op("step5_attention")
def step5_attention(
    query: torch.Tensor,
    kv_cache: torch.Tensor,
    selected: Optional[torch.Tensor],
    seq_lens: list[int],
    query_lens: list[int],
    window: int,
    topk: int,
    region_size: int,
) -> torch.Tensor:
    if len(seq_lens) != len(query_lens) or sum(query_lens) != query.shape[0]:
        raise ValueError("Step5 packed lengths must match query tokens")
    if any(q <= 0 or s < q for s, q in zip(seq_lens, query_lens)):
        raise ValueError("Step5 query lengths must be positive and no greater than sequence lengths")
    return torch.empty_like(query)


@register_tensor_cast_op("step5_router_gemm")
def step5_router_gemm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Step5's FLOAT router projection.

    The reference checks out ``hidden_states.float()`` and a fp32 weight, but the
    AscendC matmul consumes the bf16 activation directly and promotes inside the
    kernel, so materializing a fp32 copy is a full pass the hardware never runs.
    ``weight`` is fp32 (the router is a FLOAT GEMM) and the logits come out fp32.
    """
    return torch.empty((*x.shape[:-1], weight.shape[0]), dtype=torch.float32, device=x.device)
