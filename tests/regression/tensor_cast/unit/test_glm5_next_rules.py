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


"""GLM5 Next local configuration and operator contracts."""

import torch

from tensor_cast.layers.glm5_next import glm5_next_nope_position_embeddings
from tensor_cast.transformers.builtin_model.glm5_next import Glm5NextMoeExpertMLP
from tensor_cast.transformers.custom_model_registry import get_model_profile


class _PackedExperts(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden_dim = 2
        self.intermediate_dim = 3
        self.swiglu_limit = 10.0
        self.gate_up_proj = torch.nn.Parameter(torch.arange(12.0).reshape(1, 6, 2))
        self.down_proj = torch.nn.Parameter(torch.arange(6.0).reshape(1, 2, 3))


def test_glm5_next_profile_registers_language_components():
    profile = get_model_profile("glm5_next")

    assert profile is not None
    assert profile.moe_module_name == "Glm5NextTextMoE"
    assert profile.mla_module_name == "Glm5NextTextAttention"
    assert profile.language_layers_path_str == "language_model.layers"
    assert profile.visual_mlp_linear_mapping["visual.blocks.*.mlp.gate_proj"] is not None
    assert profile.visual_merger_linear_mapping["visual.merger.down_proj"] is not None
    # ``merger.proj`` feeds a full-width LayerNorm and must remain replicated
    # when vision TP shards the subsequent SwiGLU projections.
    assert "visual.merger.proj" not in profile.visual_merger_linear_mapping


def test_glm5_next_packed_expert_preserves_clamped_swiglu_layout():
    packed = _PackedExperts()
    expert = Glm5NextMoeExpertMLP(packed, 0)
    hidden_states = torch.tensor([[1.0, -1.0]])

    expected_gate, expected_up = torch.nn.functional.linear(hidden_states, packed.gate_up_proj[0]).chunk(2, dim=-1)
    expected = torch.nn.functional.linear(
        torch.nn.functional.silu(expected_gate.clamp(max=10.0)) * expected_up.clamp(min=-10.0, max=10.0),
        packed.down_proj[0],
    )
    torch.testing.assert_close(expert(hidden_states), expected)


def test_glm5_next_nope_embeddings_keep_sequence_and_zero_rotary_dimension():
    hidden_states = torch.empty(2, 7, 4, 16)

    cos, sin = glm5_next_nope_position_embeddings(hidden_states)

    assert cos.shape == sin.shape == (7, 0)
    assert cos.dtype == sin.dtype == hidden_states.dtype


def test_glm5_next_zero_rotary_dimension_has_no_modeled_rope_cost():
    from tensor_cast.performance_model.op_invoke_info import OpInvokeInfo

    q = torch.empty((1, 7, 4, 8), dtype=torch.bfloat16, device="meta")
    cos, sin = glm5_next_nope_position_embeddings(q)
    rope = OpInvokeInfo(torch.ops.tensor_cast.apply_rope_inplace.default, (q, cos, sin, True, False, 0), {}, q)
    properties = rope.get_perf_properties()

    assert not properties.compute_ops
    assert properties.memory_read_bytes == 0
    assert properties.memory_write_bytes == 0
    assert properties.memory_readwrite_bytes == 0
    assert properties.extra_static_cost_count == 0
