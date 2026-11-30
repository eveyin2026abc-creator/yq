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


"""Adaptive DSpark model-level execution regression."""

import pytest


@pytest.mark.parametrize("compile_model", [False, True])
def test_dspark_target_is_varlen_while_draft_stays_full(compile_model):
    from dataclasses import replace
    from tensor_cast.core.input_generator import RequestInfo, generate_inputs_varlen
    from tests.helpers.l1_scenario import isolated_l1_executor
    from tensor_cast.core.user_config import UserInputConfig

    config = UserInputConfig(
        model_id="tests/assets/model_config/qwen3_dense_0_6b",
        device="TEST_DEVICE",
        num_queries=2,
        query_len=4,
        context_length=16,
        decode=True,
        do_compile=compile_model,
        num_hidden_layers_override=1,
        speculative_method="dspark",
        num_speculative_tokens=3,
        num_draft_layers=1,
        dspark_adaptive_verification=True,
        dspark_acceptance_rates=[0.9, 0.8, 0.1],
    )
    with isolated_l1_executor() as executor:
        runner = executor.runner(config)
    requests = [RequestInfo(3, 19), RequestInfo(1, 17)]
    inputs = generate_inputs_varlen(runner.model, requests, config.block_size)
    spec = inputs["sampling_metadata"].spec_decode_metadata
    assert spec.verification_lens == (3, 1)
    assert spec.logits_indices.numel() == 4
    assert inputs["attention_meta"].query_lens_values == [3, 1]
    events = []
    result = runner.run_inference(
        requests,
        generate_inputs_func=generate_inputs_varlen,
        runtime_observer=lambda rt: events.extend(e.op_invoke_info for e in rt.event_list),
    )
    confidence = [e for e in events if str(e.func) == "aten.mm.default" and e.args[1].shape[-1] == 1]
    assert len(confidence) == 4  # One full generic draft window for the batch.
    attention = [e for e in events if str(e.func) == "tensor_cast.attention.default"]
    assert len(attention) == 2  # One target pass and one draft pass.
    draft = runner.model._inner.draft
    projection_dims = (draft.context_kv_proj.in_features, draft.context_kv_proj.out_features)
    context_projections = [
        e for e in events if str(e.func) == "aten.mm.default" and tuple(e.args[1].shape) == projection_dims
    ]
    assert [e.args[0].shape[0] for e in context_projections] == [sum(spec.verification_lens)]
    assert result.execution_time_s["analytic"] > 0
    assert result.peak_memory_usage_gb >= result.model_weight_size_gb
    if not compile_model:
        base = runner.run_inference([RequestInfo(1, 17)] * 2, generate_inputs_func=generate_inputs_varlen)
        one_extra = runner.run_inference(
            [RequestInfo(2, 18), RequestInfo(1, 17)], generate_inputs_func=generate_inputs_varlen
        )
        assert base.execution_time_s["analytic"] <= one_extra.execution_time_s["analytic"]

    full_requests = [RequestInfo(4, 20), RequestInfo(4, 20)]
    fixed_config = replace(config, dspark_adaptive_verification=False, dspark_acceptance_rates=None)
    with isolated_l1_executor() as executor:
        fixed = executor.runner(fixed_config)
    fixed_metrics = fixed.run_inference(full_requests, generate_inputs_func=generate_inputs_varlen)
    full_metrics = runner.run_inference(full_requests, generate_inputs_func=generate_inputs_varlen)
    assert full_metrics.execution_time_s == pytest.approx(fixed_metrics.execution_time_s)
    assert full_metrics.peak_memory_usage_gb == pytest.approx(fixed_metrics.peak_memory_usage_gb)
    if not compile_model:
        from collections import Counter

        histograms = []
        for batch_requests in (requests, requests * 5):
            step_events = []
            runner.run_inference(
                batch_requests,
                generate_inputs_func=generate_inputs_varlen,
                runtime_observer=lambda rt, sink=step_events: sink.extend(e.op_invoke_info for e in rt.event_list),
            )
            histograms.append(Counter(str(e.func) for e in step_events))
        assert histograms[0] == histograms[1]
        for op_name in ("aten.slice.Tensor", "aten.cat.default", "aten.arange.default"):
            assert histograms[0][op_name] == histograms[1][op_name]
