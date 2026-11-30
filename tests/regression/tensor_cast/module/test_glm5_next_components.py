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


"""GLM5 Next component-interaction contracts."""

from types import SimpleNamespace

import pytest
import torch


@pytest.mark.parametrize("tp_size", [1, 2])
def test_glm5_next_kda_patch_uses_local_tp_heads(tp_size):
    modeling_glm5_next = pytest.importorskip("transformers.models.glm5_next.modeling_glm5_next")
    from transformers.models.glm5_next.configuration_glm5_next import Glm5NextTextConfig
    from tensor_cast.core.input_generator import glm5_next_kda_state_shape
    from tensor_cast.layers.glm5_next import glm5_next_kda_forward
    from tensor_cast.layers.parallel_linear import ColumnParallelLinear, RowParallelLinear
    from tensor_cast.parallel_group import ParallelGroup
    from tensor_cast.device import TEST_DEVICE
    from tensor_cast.performance_model.analytic import AnalyticPerformanceModel
    from tensor_cast.performance_model.linear_attention import gated_delta_rule_ops
    from tensor_cast.runtime import Runtime

    cfg = Glm5NextTextConfig(hidden_size=32, linear_num_heads=4, linear_head_dim=8)
    group = ParallelGroup(0, [list(range(tp_size))], tp_size)
    with torch.device("meta"):
        module = modeling_glm5_next.Glm5NextTextLinearAttention(cfg, 0).to(torch.bfloat16)
    module.tensor_cast_tp_size = tp_size
    module.tensor_cast_tp_rank = 0
    for parent, name in [(module, n) for n in ("q_proj", "k_proj", "v_proj", "b_proj", "g_b_proj")] + [
        (module.forget_gate, "f_b_proj")
    ]:
        setattr(parent, name, ColumnParallelLinear(getattr(parent, name), group, group, head_num=4))
    module.o_proj = RowParallelLinear(module.o_proj, group, group, head_num=4)
    metadata = SimpleNamespace(
        query_lens=torch.tensor([1, 1]), seq_lens=torch.tensor([20, 100]), is_decode_values=[True, True]
    )
    state = torch.empty(glm5_next_kda_state_shape(cfg, torch.bfloat16, tp_size, 2), device="meta", dtype=torch.uint8)
    assert state.shape == (2, 1792 // tp_size)
    hidden = torch.empty((1, 2, 32), device="meta", dtype=torch.bfloat16)
    with torch.no_grad(), Runtime(AnalyticPerformanceModel(TEST_DEVICE), TEST_DEVICE) as runtime:
        output = glm5_next_kda_forward(module, hidden, attention_meta=metadata, kv_cache_by_layers={0: state})
    assert output.shape == hidden.shape
    events = [e.op_invoke_info for e in runtime.event_list]
    core = next(info for info in events if info.func == torch.ops.tensor_cast.glm5_next_kda.default)
    assert core.args[0].shape == (1, 2, 4 // tp_size, 8)
    props = core.get_perf_properties()
    assert props.memory_read_bytes >= state.numel()
    assert props.memory_write_bytes >= state.numel()
    expected_mma, _, _ = gated_delta_rule_ops(1, 1, 4 // tp_size, 8, 8, use_recurrent=True)
    assert props.compute_ops[torch.float32].mma_ops == 2 * expected_mma
    assert any("all_reduce" in str(info.func) for info in events) == (tp_size > 1)


@pytest.mark.parametrize("decode", [False, True])
def test_kda_single_token_phase_and_state_io(decode):
    from tensor_cast.performance_model import OpInvokeInfo
    from tensor_cast.performance_model.linear_attention import gated_delta_rule_ops

    q = torch.empty((1, 1, 4, 8), device="meta", dtype=torch.bfloat16)
    state = torch.empty((1, 1792), device="meta", dtype=torch.uint8)
    args = (
        q,
        q,
        q,
        q,
        q.new_empty((1, 1, 4)),
        q,
        q.new_empty((3, 32, 4)),
        q.new_empty(4),
        q.new_empty(32),
        q.new_empty(8),
        state,
        torch.tensor([1]),
        torch.tensor([100 if decode else 1]),
        [decode],
        -5.0,
        1e-5,
    )
    op = torch.ops.tensor_cast.glm5_next_kda.default
    props = OpInvokeInfo(op, args, {}, op(*args)).get_perf_properties()
    expected_mma, expected_hidden_gp, expected_fp32_gp = gated_delta_rule_ops(1, 1, 4, 8, 8, use_recurrent=decode)
    assert props.compute_ops[torch.float32].mma_ops == expected_mma
    assert props.compute_ops[torch.bfloat16].gp_ops >= expected_hidden_gp
    assert props.compute_ops[torch.float32].gp_ops >= expected_fp32_gp
    assert props.memory_write_bytes == state.numel() + q.numel() * 2
    assert props.memory_readwrite_bytes > 0


def test_kda_mtp_decode_uses_chunk_path_for_multiple_query_tokens():
    """HF routes MTP decode (Q>1) through chunk KDA, not the recurrent kernel."""
    from tensor_cast.performance_model import OpInvokeInfo
    from tensor_cast.performance_model.linear_attention import gated_delta_rule_ops

    q = torch.empty((1, 2, 4, 8), device="meta", dtype=torch.bfloat16)
    state = torch.empty((1, 1792), device="meta", dtype=torch.uint8)
    args = (
        q,
        q,
        q,
        q,
        q.new_empty((1, 2, 4)),
        q,
        q.new_empty((3, 32, 4)),
        q.new_empty(4),
        q.new_empty(32),
        q.new_empty(8),
        state,
        torch.tensor([2]),
        torch.tensor([102]),
        [True],
        -5.0,
        1e-5,
    )
    op = torch.ops.tensor_cast.glm5_next_kda.default
    props = OpInvokeInfo(op, args, {}, op(*args)).get_perf_properties()

    expected_mma, _, _ = gated_delta_rule_ops(1, 2, 4, 8, 8, use_recurrent=False)
    assert props.compute_ops[torch.float32].mma_ops == expected_mma
    assert props.memory_read_bytes >= state.numel()
    assert props.memory_write_bytes >= state.numel()


def test_kpool_scores_pools_and_preserves_tail_width():
    from tensor_cast.performance_model import OpInvokeInfo

    q = torch.empty((1, 2, 4, 8), device="meta", dtype=torch.bfloat16)
    args = (
        q,
        q.new_empty((1, 2, 8)),
        q.new_empty((1, 2, 8)),
        q.new_empty((1, 2, 4)),
        q.new_empty((4, 8)),
        q.new_empty((8, 128, 17)),
        torch.tensor([1, 1]),
        torch.tensor([16, 33]),
        4,
        8,
        True,
    )
    op = torch.ops.tensor_cast.glm5_next_kpool_indexer.default
    out = op(*args)
    props = OpInvokeInfo(op, args, {}, out).get_perf_properties()
    assert out.shape == (1, 2, 11)
    assert out.dtype == torch.int32
    assert props.compute_ops[torch.float32].mma_ops == 2 * (4 + 9) * 4 * 8
    without_tail = op(*args[:-1], False)
    assert without_tail.shape[-1] == 8


def test_clamped_swiglu_compiles_as_one_activation():
    from tensor_cast.compilation import get_backend
    from tensor_cast.device import TEST_DEVICE
    from tensor_cast.performance_model.analytic import AnalyticPerformanceModel
    from tensor_cast.runtime import Runtime

    def activation(gate, up):
        return torch.ops.tensor_cast.clamped_swiglu(gate, up, 7.0)

    compiled = torch.compile(activation, backend=get_backend(), fullgraph=True)
    x = torch.empty((2, 4), dtype=torch.bfloat16, device="meta")
    with torch.no_grad(), Runtime(AnalyticPerformanceModel(TEST_DEVICE), TEST_DEVICE) as runtime:
        compiled(x, x.clone())
    names = [str(e.op_invoke_info.func) for e in runtime.event_list]
    assert names.count("tensor_cast.clamped_swiglu.default") == 1
    assert not any("clamp_" in name for name in names)
    activation_event = next(
        e.op_invoke_info
        for e in runtime.event_list
        if e.op_invoke_info.func == torch.ops.tensor_cast.clamped_swiglu.default
    )
    assert activation_event.get_perf_properties().compute_ops[torch.bfloat16].gp_ops == x.numel() * 11


@pytest.mark.parametrize("returns_tuple", [False, True])
def test_glm5_next_hc_mtp_normalizes_decoder_output(returns_tuple):
    from tensor_cast.layers.deepseek_v4 import HyperConnectedMultiTokenPredictorLayer

    class DecoderBlock(torch.nn.Module):
        def forward(self, hidden_states, *, position_ids, position_embeddings, input_ids, **kwargs):
            self.received = (hidden_states.shape, position_ids, position_embeddings, input_ids, kwargs)
            if returns_tuple:
                return hidden_states, torch.tensor([0])
            return hidden_states

    config = SimpleNamespace(hidden_size=4, rms_norm_eps=1e-5, hc_mult=2)
    decoder = DecoderBlock()
    predictor = HyperConnectedMultiTokenPredictorLayer(config, decoder)
    embeds = torch.randn(1, 2, 4)
    previous = torch.randn(1, 2, 4)
    position_ids = torch.arange(2).unsqueeze(0)
    mtp_input_ids = torch.ones(1, 2, dtype=torch.long)

    output = predictor(
        embeds,
        position_ids,
        previous,
        position_embeddings=None,
        mtp_input_ids=mtp_input_ids,
        attention_meta="decode",
    )

    assert predictor.hc_mult == 2
    assert output.shape == embeds.shape
    shape, received_positions, received_embeddings, received_ids, received_kwargs = decoder.received
    assert shape == (1, 2, 2, 4)
    assert received_positions is position_ids
    assert received_embeddings is None
    assert received_ids is mtp_input_ids
    assert received_kwargs == {"attention_meta": "decode"}
