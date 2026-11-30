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


"""GLM5 Next model-level compile and inference regressions."""

import pytest
import torch


@pytest.fixture
def tiny_glm5_next_path(tmp_path):
    from transformers.models.glm5_next.configuration_glm5_next import (
        Glm5NextConfig,
        Glm5NextTextConfig,
        Glm5NextVisionConfig,
    )

    text = Glm5NextTextConfig(
        hidden_size=32,
        intermediate_size=64,
        moe_intermediate_size=16,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=4,
        n_routed_experts=4,
        num_experts_per_tok=2,
        n_shared_experts=1,
        q_lora_rank=16,
        kv_lora_rank=16,
        qk_nope_head_dim=8,
        qk_rope_head_dim=0,
        v_head_dim=8,
        linear_num_heads=4,
        linear_head_dim=8,
        index_n_heads=4,
        index_head_dim=8,
        index_topk=8,
        index_kpool=4,
        vocab_size=64,
        rms_norm_eps=1e-5,
        pad_token_id=0,
        eos_token_id=1,
        layer_types=["linear_attention"] * 3 + ["deepseek_sparse_attention"],
        mlp_layer_types=["dense"] * 3 + ["sparse"],
        indexer_types=["full"] * 4,
    )
    vision = Glm5NextVisionConfig(hidden_size=32, out_hidden_size=32, intermediate_size=64, depth=1, num_heads=4)
    cfg = Glm5NextConfig(text_config=text.to_dict(), vision_config=vision.to_dict())
    cfg.architectures = ["Glm5NextForConditionalGeneration"]
    cfg.image_token_id = 2
    cfg.video_token_id = 3
    cfg.save_pretrained(tmp_path)
    return str(tmp_path)


@pytest.mark.parametrize("tp,query_len,context", [(1, 1, 32), (2, 1, 32), (1, 7, 0)])
def test_glm5_next_model_compiled_semantic_coverage(tiny_glm5_next_path, tp, query_len, context):
    from tensor_cast.core.input_generator import generate_inputs
    from tensor_cast.core.user_config import UserInputConfig
    from tensor_cast.device import TEST_DEVICE

    from tests.helpers.l1_scenario import isolated_l1_executor

    user = UserInputConfig(
        model_id=tiny_glm5_next_path,
        device=TEST_DEVICE.name,
        do_compile=True,
        world_size=tp,
        tp_size=tp,
        num_queries=2,
        query_len=query_len,
        context_length=context,
    )
    with isolated_l1_executor() as executor:
        runner = executor.runner(user)
    inputs = generate_inputs(runner.model, runner.request_info_default)
    assert inputs["kv_cache_by_layers"][0].dtype == torch.uint8
    assert inputs["kv_cache_by_layers"][0].shape[0] == 2
    assert inputs["indexer_cache_by_layers"][3].shape[-1] == 17
    result = runner.run_inference(generate_inputs_func=generate_inputs)
    event_names = {event["name"] for event in result.runtime_event_list}
    assert {
        "tensor_cast.glm5_next_kda.default",
        "tensor_cast.glm5_next_kpool_indexer.default",
        "tensor_cast.hc_pre_inv_rms.default",
        "tensor_cast.hc_pre_sinkhorn.default",
        "tensor_cast.hc_post.default",
        "tensor_cast.mhc_head.default",
        "tensor_cast.clamped_swiglu.default",
    } <= event_names
    assert "tensor_cast.linear_attention.default" not in event_names
    assert not any(name.startswith("aten.clamp") for name in event_names)
    assert "aten.mean.dim" not in event_names


@pytest.mark.parametrize("num_mtp_tokens,tp,fp8", [(1, 1, False), (3, 2, True)])
def test_glm5_next_mtp_compiled_nope_path(tiny_glm5_next_path, num_mtp_tokens, tp, fp8):
    from tensor_cast.core.quantization.datatypes import QuantizeAttentionAction, QuantizeLinearAction

    from tests.helpers.l1_scenario import isolated_l1_executor
    from tensor_cast.core.user_config import UserInputConfig
    from tensor_cast.device import TEST_DEVICE

    user = UserInputConfig(
        model_id=tiny_glm5_next_path,
        device=TEST_DEVICE.name,
        do_compile=True,
        num_mtp_tokens=num_mtp_tokens,
        world_size=tp,
        tp_size=tp,
        quantize_linear_action=QuantizeLinearAction.FP8 if fp8 else QuantizeLinearAction.W8A8_DYNAMIC,
        quantize_attention_action=QuantizeAttentionAction.FP8 if fp8 else QuantizeAttentionAction.DISABLED,
        num_queries=1,
        query_len=1,
        context_length=32,
    )
    with isolated_l1_executor() as executor:
        runner = executor.runner(user)
    assert runner.model._inner.rotary_emb is None
    result = runner.run_inference()
    indexer_event = next(
        event for event in result.runtime_event_list if event["name"] == "tensor_cast.glm5_next_kpool_indexer.default"
    )
    assert indexer_event["call_times"] == num_mtp_tokens + 1


def test_glm5_next_visual_tp_compile(tiny_glm5_next_path):
    from tensor_cast.core.input_generator import generate_inputs
    from tensor_cast.core.user_config import UserInputConfig

    from tests.helpers.l1_scenario import isolated_l1_executor
    from tensor_cast.device import TEST_DEVICE

    user = UserInputConfig(
        model_id=tiny_glm5_next_path,
        device=TEST_DEVICE.name,
        do_compile=True,
        world_size=2,
        tp_size=2,
        vision_tp_size=2,
        num_queries=1,
        query_len=1,
        context_length=0,
        image_batch_size=1,
        image_height=28,
        image_width=28,
    )
    with isolated_l1_executor() as executor:
        runner = executor.runner(user)
    inputs = generate_inputs(runner.model, runner.request_info_default)
    # GLM5Next's official resize policy has a 16-token minimum.  A 28x28
    # image is therefore resized to 112x112, yielding an 8x8 patch grid.
    assert inputs["pixel_values"].shape[0] == 64
    result = runner.run_inference(generate_inputs_func=generate_inputs)
    event_names = {event["name"] for event in result.runtime_event_list}
    assert "tensor_cast.all_reduce.default" in event_names
