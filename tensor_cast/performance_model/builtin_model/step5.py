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


"""Analytic Step5 costs derived from StepFun's region selector and GQA math.

The sparse selector ranks regions of eight tokens, not individual tokens.
Costs count causal pairs for each packed request, including cached prefixes.
Index projections/norms/RoPE, gates and KV writes are separate runtime ops.
"""

import math

import torch

from .. import _estimate_default
from ..bound_analyzer import StatsKey
from ..op_efficiency import register_op_efficiency_variant
from ..op_estimator_registry import register_op_estimator
from ..op_invoke_info import OpInvokeInfo


def capped_causal_pairs(seq_len, query_len, cap):
    start = seq_len - query_len + 1
    uncapped_end = min(seq_len, cap)
    count = max(0, uncapped_end - start + 1)
    return count * (start + uncapped_end) // 2 + (query_len - count) * cap


def visible_region_sum(length, region_size):
    complete, tail = divmod(length, region_size)
    return region_size * complete * (complete + 1) // 2 + tail * (complete + 1)


#: Query tile the attention kernel walks. A tile hands every query in it the
#: same K/V pages, so the zero-reuse gather bound over-charges the KV read by up
#: to the tile size. Sharing only starts once a full tile is in flight, which is
#: why a decode step (one or a few queries per sequence) keeps the gather bound.
KV_TILE_QUERIES = 128
#: KV page sharing realised per attention flavour on ATLAS-950 P (16384-token
#: chunk, TP4, sliding window 512, one KV head per rank). The two flavours are
#: not interchangeable, so they carry separate factors instead of one average:
#:
#: * Sliding window: the window is four KV blocks, so the pages a tile touches
#:   stay resident while the tile walks its queries and the gather bound drops by
#:   ~4x. Charging 6.34 GB / 4.0 of KV plus 201 MB of activation traffic
#:   (q read and output write) and one 5 us launch gives 0.513 ms, against the
#:   measured 0.485 ms/layer.
#: * Block sparse: each query gathers its own 512 selected regions (4096 tokens)
#:   and neighbouring queries pick different regions, so the selected regions
#:   barely overlap. The measured 13.67 ms/layer is the plain gather bound
#:   (12.89 ms), i.e. no sharing.
SLIDING_KV_REUSE = 4.0
SPARSE_KV_REUSE = 1.0
#: Fraction of the streaming roofline the paged KV gather reaches when a query
#: tile is *not* saturated (a decode step walks one query per page). The
#: measured ATLAS-950 decode layers are 13.24 us (sliding) and 50.06 us (block
#: sparse) against a 8.69 us / 33.74 us roofline, i.e. both flavours run at 2/3
#: of the model. Streaming rows (prefill: a 128-query tile re-reads the same
#: pages) reach the full roofline and are not discounted.
KV_SUBTILE_EFFICIENCY = 2.0 / 3.0


def query_tile_saturated(queries):
    """Whether a query tile is full enough to amortise the KV page fetches."""
    mean_queries = sum(queries) / max(len(queries), 1)
    return mean_queries >= KV_TILE_QUERIES


def shared_kv_pairs(seqs, queries, pairs, reuse):
    """Zero-reuse gather pairs divided by the page sharing the kernel realises."""
    mean_queries = sum(queries) / max(len(queries), 1)
    realised = max(1.0, min(reuse, mean_queries / KV_TILE_QUERIES))
    return int(pairs / realised)


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.step5_attention.default)
def step5_attention_properties(info):
    query, cache, selected, seqs, queries, window, topk, region = info.args
    cap = window if window else (topk * region if selected is not None else max(seqs))
    pairs = sum(capped_causal_pairs(s, q, cap) for s, q in zip(seqs, queries))
    heads, dim = query.shape[-2:]
    kv_heads = cache.shape[-2]
    props = info.get_memory_access_properties(exclude_input_ids={1})
    props.compute_ops[query.dtype] = OpInvokeInfo.ComputeOps(mma_ops=4 * pairs * heads * dim)
    softmax = props.compute_ops.setdefault(torch.float32, OpInvokeInfo.ComputeOps())
    softmax.gp_ops += 5 * pairs * heads
    # Per-query KV traffic, scaled by the page sharing that flavour realises
    # (``SLIDING_KV_REUSE`` / ``SPARSE_KV_REUSE``); do not charge the whole
    # allocated cache.
    reuse = SPARSE_KV_REUSE if selected is not None else SLIDING_KV_REUSE
    props.memory_read_bytes += 2 * shared_kv_pairs(seqs, queries, pairs, reuse) * kv_heads * dim * cache.element_size()
    return props


@register_op_efficiency_variant(torch.ops.tensor_cast.step5_attention.default)
def _step5_attention_efficiency_variant(info):
    _, _, selected, _, _, window, _, _ = info.args
    if selected is not None:
        return "gbsa"
    if window and window > 0:
        return "sliding_fa3"
    return "attention"


@register_op_efficiency_variant(torch.ops.aten.mm.default)
def _step5_matmul_efficiency_variant(info):
    """Give Step-5 linear kernels stable deployment-role names.

    The leading token dimension changes with batch/chunking, while the weight
    dimensions are fixed by the model.  Matching on the latter therefore keeps
    one efficiency profile valid throughout throughput search.
    """
    weight = info.args[1]
    return _step5_linear_role(tuple(int(dim) for dim in weight.shape))


def _step5_linear_role(shape):
    if shape in ((3072, 4096), (3456, 4096)):
        return "o_proj"
    if shape in ((4096, 3472), (4096, 5012)):
        return "qkv_proj"
    if shape == (4096, 6912):
        return "shared_w13"
    if shape == (1536, 4096):
        return "shared_w2"
    if shape == (4096, 32224):
        return "lm_head"
    return None


@register_op_efficiency_variant(torch.ops.tensor_cast.fp8_linear.default)
def _step5_fp8_linear_efficiency_variant(info):
    return _step5_linear_role(tuple(int(dim) for dim in info.args[1].shape))


@register_op_efficiency_variant(torch.ops.tensor_cast.grouped_matmul_fp8.default)
def _step5_grouped_matmul_efficiency_variant(info):
    weights = info.args[1]
    if not weights:
        return None
    shape = tuple(int(dim) for dim in weights[0].shape)
    if shape == (4096, 3072):
        return "w13"
    if shape == (1536, 4096):
        return "w2"
    return None


@register_op_estimator(torch.ops.tensor_cast.step5_attention.default, None, supports_op_efficiency=True)
def _estimate_step5_attention(info, device_profile, *, op_efficiency=None):
    """Roofline, discounted when a decode step cannot saturate a query tile.

    A saturated tile re-reads the same KV pages for 128 queries, so the gather
    streams at the modelled bandwidth. Below one tile each page is fetched for
    a single query (the block table hands out scattered 8-token regions), and
    both measured ATLAS-950 decode flavours land on the same 1.5x ratio over the
    model (13.24 us vs 8.69 us sliding, 50.06 us vs 33.74 us block sparse), so
    the discount covers the whole invoke, launch prologue included. Prefill
    chunks keep a saturated tile and are not discounted.
    """
    result = _estimate_default(info, device_profile, op_efficiency=op_efficiency)
    _, _, _, _, queries, _, _, _ = info.args
    if not queries or query_tile_saturated(queries) or KV_SUBTILE_EFFICIENCY >= 1.0:
        return result
    if result.execution_time_s <= 0:
        return result
    result.execution_time_s /= KV_SUBTILE_EFFICIENCY
    for key in (StatsKey.MEMORY_ACCESS, StatsKey.COMPUTE, StatsKey.MMA_OPS, StatsKey.GP_OPS):
        if key in result.statistics:
            result.statistics[key] /= KV_SUBTILE_EFFICIENCY
    result.statistics["static_cost_time_s"] = result.statistics.get("static_cost_time_s", 0.0) / KV_SUBTILE_EFFICIENCY
    result.statistics["kv_subtile_efficiency"] = KV_SUBTILE_EFFICIENCY
    return result


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.step5_qkv_norm_rope.default)
def step5_qkv_norm_rope_properties(info):
    """Split + q/k RMSNorm + RoPE as the single fused kernel the deployment runs.

    Both HuggingFace and vLLM-Ascend fuse the three steps: the measured
    ``_split_qkv_norm_rope_192_kernel`` reads the fused ``[16384, 3456]`` qkv
    projection once (`tokens x (q + k + v) x 2 B` = 113 MB), normalises q and k
    over the head dimension, rotates them and writes q/k/v back (another
    113 MB), i.e. one read plus one write of the projection. Charging separate
    ``rms_norm(q) -> rms_norm(k) -> fused_rope`` kernels round-trips q and k
    through HBM twice more than the fused kernel does, which is why the
    decomposition is not the deployed cost.
    """
    query, key, value, q_weight, k_weight, cos_sin, rotary_dim = info.args
    props = OpInvokeInfo.PerformanceProperties()
    qkv_elements = int(query.numel() + key.numel() + value.numel())
    props.memory_read_bytes += qkv_elements * query.element_size() + cos_sin.numel() * cos_sin.element_size()
    props.memory_read_bytes += int(q_weight.numel() + k_weight.numel()) * q_weight.element_size()
    props.memory_write_bytes += qkv_elements * query.element_size()
    # RMSNorm is 5 FP32 GP ops per element (square, accumulate, rsqrt, scale,
    # weight); RoPE is 3 per rotated element, the same convention as ``fused_rope``.
    normed = int(query.numel() + key.numel())
    head_dim = int(query.shape[-1])
    rotated_width = head_dim if rotary_dim is None or int(rotary_dim) <= 0 else min(int(rotary_dim), head_dim)
    rotated = normed * rotated_width // head_dim
    props.compute_ops[torch.float32] = OpInvokeInfo.ComputeOps(gp_ops=5 * normed + 3 * rotated)
    return props


#: Kernel launches the region-summary maintenance stands in for. The measured
#: full-attention layer runs ``_build_prefill_groups``, ``_update_prefill``,
#: ``_write_ring``, ``_append_current_region_kernel`` plus ``_update_verify`` and
#: the ``ComputeFAMetadata`` family several times each: twelve invocations of a
#: few-MB kernel, i.e. launch bound rather than bandwidth bound. Modelling the
#: pass as one operator would pay a single launch for twelve, so the properties
#: multiply the device's per-launch static cost by the measured invocation count.
INDEXER_STATE_KERNELS = 12


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.step5_indexer_state.default)
def step5_indexer_state_properties(info):
    """Region-summary maintenance that runs before the selector scores regions.

    The measured full-attention layer walks ``_build_prefill_groups`` (token
    lengths / group ids), ``_update_prefill`` and ``_write_ring`` (pending K/Z
    rows, ``[16384, 1, 256]`` BF16 each) and ``_append_current_region_kernel``
    (``[16384, 512]`` INT32) before ``IndexerRegionScore``. They maintain the
    FP8 region summaries the selector reads, so they are a separate memory pass
    over the pending K/Z rows and the per-token region cursor, not part of the
    score GEMM. Each of them is its own launch, which is why the op also carries
    the measured invocation count as extra static cost.
    """
    query, key, z, cache, seqs, queries, topk, region, groups = info.args
    del z, cache, region, groups
    tokens = sum(queries)
    dim = int(query.shape[-1])
    elem = key.element_size()
    props = OpInvokeInfo.PerformanceProperties()
    # `_update_prefill` + `_write_ring`: read the pending K/Z rows, write the
    # ring slot and refresh the FP8 region summary that was completed.
    props.memory_readwrite_bytes += 2 * tokens * dim * elem
    # `_append_current_region_kernel`: per-token region cursor table.
    props.memory_write_bytes += tokens * max(int(topk), 1) * 4
    # `_build_prefill_groups`: group id per token plus the length arrays.
    props.memory_write_bytes += tokens * 4
    props.memory_read_bytes += len(seqs) * 16
    props.extra_static_cost_count += INDEXER_STATE_KERNELS - 1
    return props


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.step5_indexer.default)
def step5_indexer_properties(info):
    query, key, z, weights, cache, seqs, queries, topk, region, groups = info.args
    heads, dim = query.shape[-2:]
    # The selector scores complete regions and the current partial region.
    region_pairs = sum(visible_region_sum(s, region) - visible_region_sum(s - q, region) for s, q in zip(seqs, queries))
    tokens = sum(queries)
    props = info.get_memory_access_properties(exclude_input_ids={4})
    # The reference rounds activations to E4M3, then widens for BF16 score GEMM.
    props.compute_ops[query.dtype] = OpInvokeInfo.ComputeOps(mma_ops=2 * region_pairs * heads * dim)
    selector = props.compute_ops.setdefault(torch.float32, OpInvokeInfo.ComputeOps())
    # topk <= 1 selects a single region; floor the log2 operand to keep topk=0 valid.
    log2_topk = max(1, math.ceil(math.log2(max(topk, 2))))
    selector.gp_ops += (
        # CSA softmax-weighted sum over K/Z, weighted ReLU scores and selection.
        8 * tokens * dim
        + 3 * region_pairs * heads
        + sum(q * groups * math.ceil(s / region) * log2_topk for s, q in zip(seqs, queries))
    )
    props.memory_read_bytes += region_pairs * dim
    # Pending K/Z read+write and FP8 summary updates, not a full-cache rewrite.
    props.memory_readwrite_bytes += 8 * tokens * dim
    props.memory_write_bytes += sum((s // region - (s - q) // region) * dim for s, q in zip(seqs, queries))
    return props


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.step5_router_gemm.default)
def step5_router_gemm_properties(info):
    """FLOAT router GEMM on the bf16 activation, promoted inside the kernel."""
    x, weight = info.args
    hidden = int(x.shape[-1])
    tokens = int(x.numel() // hidden)
    props = OpInvokeInfo.PerformanceProperties()
    props.memory_read_bytes += x.numel() * x.element_size() + weight.numel() * weight.element_size()
    props.memory_write_bytes += tokens * int(weight.shape[0]) * 4
    props.compute_ops[torch.float32] = OpInvokeInfo.ComputeOps(mma_ops=2 * tokens * int(weight.shape[0]) * hidden)
    return props
