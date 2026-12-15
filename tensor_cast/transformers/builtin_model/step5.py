# Copyright 2026 The StepFun and HuggingFace Inc. team. All rights reserved.
# Copyright (c) 2026 Huawei Technologies Co.,Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Adapted from Transformers v5.16.1 models/step3p7/modeling_step3p7.py.
# Modified for Step5 TensorCast simulation: sparse attention, cache accounting,
# routing, residual precision and shape-only vision execution.
# A copy of the Apache license is in
# tensor_cast/transformers/builtin_model/licenses/LICENSE.


"""Step 5 Preview simulation adapter, based on the released StepFun architecture.

The shared Step3p7 components provide the identical perception encoder and
zero-centred norms. Step5-specific routing, residual precision and sparse GQA
are implemented here, without importing the CUDA-only standalone runtime.
"""

import types

import torch
from transformers import AutoConfig, AutoModel
from transformers.modeling_outputs import BaseModelOutput
from transformers.models.step3p7.configuration_step3p7 import (
    Step3p7Config,
    Step3p7TextConfig,
    Step3p7VisionConfig,
)
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.models.step3p7.modeling_step3p7 import (
    Step3p7DecoderLayer,
    Step3p7Model,
    Step3p7MLP,
    Step3p7PreTrainedModel,
    Step3p7RMSNorm,
    Step3p7RotaryEmbedding,
    Step3p7SparseMoeBlock,
    Step3p7TextModel,
    Step3p7VisionModel,
)

from ... import config
from ...layers.parallel_linear import ColumnParallelLinear
from ...layers.step5 import Step5Attention, Step5VisionAttention, step5_layer_config, step5_layer_type
from ..custom_model_registry import ModelProfile, MoeExpertMLP, register_model_profile


class Step5Config(Step3p7TextConfig):
    model_type = "step5"

    def __post_init__(self, **kwargs):
        self.sparse_config = kwargs.pop("sparse_config", None)
        self.fp32_residual_connection = kwargs.pop("fp32_residual_connection", True)
        self.use_head_wise_attn_gate = kwargs.pop("use_head_wise_attn_gate", True)
        self.norm_expert_weight = kwargs.pop("norm_expert_weight", True)
        self.use_moe_router_bias = kwargs.pop("use_moe_router_bias", True)
        # The checkpoint pads every per-layer array with one trailing entry per
        # MTP layer; ``Step3p7TextConfig`` trims them to the main stack and keeps
        # the MTP attention/MLP types apart. Keep the raw tail so a simulated MTP
        # block built at ``num_hidden_layers + k`` can index the same values the
        # checkpoint declares instead of guessing them from the last main layer.
        raw_swiglu_limits = list(self.swiglu_limits or [])
        raw_swiglu_limits_shared = list(self.swiglu_limits_shared or [])
        moe_layers = kwargs.pop("moe_layer_list", None)
        if moe_layers is not None:
            self.mlp_layer_types = ["sparse" if i in moe_layers else "dense" for i in range(self.num_hidden_layers)]
        super().__post_init__(**kwargs)
        num_mtp_layers = int(getattr(self, "num_nextn_predict_layers", 0) or 0)
        if moe_layers is not None and num_mtp_layers and self.mtp_mlp_layer_types is None:
            # ``moe_layer_list`` stops at the last main-stack layer, so the MTP
            # tail is dense (the checkpoint's MTP blocks carry a plain MLP).
            padded = ["sparse" if i in moe_layers else "dense" for i in range(self.num_hidden_layers + num_mtp_layers)]
            self.mlp_layer_types = padded[: self.num_hidden_layers]
            self.mtp_mlp_layer_types = padded[self.num_hidden_layers :]
        expected_layers = self.num_hidden_layers + num_mtp_layers
        if len(raw_swiglu_limits) == expected_layers:
            self.swiglu_limits = raw_swiglu_limits
        if len(raw_swiglu_limits_shared) == expected_layers:
            self.swiglu_limits_shared = raw_swiglu_limits_shared
        sparse = self.sparse_config
        if sparse and sparse.get("enabled", True):
            if sparse.get("compression_method", "csa_block_compress") != "csa_block_compress":
                raise ValueError("Step5 requires CSA block compression")
            if sparse.get("attention_impl", "sparse_gqa") != "sparse_gqa":
                raise ValueError("Unsupported Step5 sparse attention implementation")


class Step5VLConfig(Step3p7Config):
    model_type = "step5_vl"
    sub_configs = {"vision_config": Step3p7VisionConfig, "text_config": Step5Config}

    def __post_init__(self, **kwargs):
        if isinstance(self.text_config, dict):
            self.text_config = Step5Config(**{k: v for k, v in self.text_config.items() if k != "model_type"})
        elif self.text_config is None:
            self.text_config = Step5Config()
        super().__post_init__(**kwargs)


def step5_clamped_swiglu(gate: torch.Tensor, up: torch.Tensor, limit: float) -> torch.Tensor:
    """Step5's clamped SwiGLU as one fused operator.

    The checkpoint clamps both projections (``swiglu_limits`` for the routed
    experts, ``swiglu_limits_shared`` for the dense/shared FFN) after the gate
    activation, and the Ascend kernel performs that whole expression inside the
    FFN activation. Spelling it out as ``silu -> clamp -> clamp -> mul`` in
    float32 added six elementwise nodes per expert to the graph and, worse,
    hid the gate/up pair from the sink-split rewrite: the split holding the
    per-expert token ranges could not move past the activation, so every expert
    kept its own down projection instead of sharing one grouped matmul.

    ``step5_swiglu`` keeps the checkpoint's clamp order (``+inf`` means "no
    clamp"), so the fused operator is numerically identical to the reference.
    """
    return torch.ops.tensor_cast.step5_swiglu(gate, up, limit)


def _step5_fused_rms_norm_forward(self, hidden_states):
    """Normalize in fp32 and scale by ``1 + weight`` as one fused kernel.

    ``Step3p7RMSNorm`` writes that out as
    ``convert -> pow -> mean -> add -> rsqrt -> mul -> mul(1 + weight)``.
    Step5's ``fp32_residual_connection`` makes both dtype casts no-ops, so the
    traced graph keeps the pure fp32 in-place form - and none of the shared
    ``tensor_cast`` RMSNorm patterns covers it (they are registered for
    fp16/bf16 inputs and carry a leading upcast plus a trailing cast back), so
    every norm stayed decomposed into eight elementwise nodes and cost ~23% of
    a decode step. Emitting the fused operator here keeps the fix inside the
    Step5 adapter: no shared pattern or pass is touched, so every other model
    matches exactly as before.
    """
    return torch.ops.tensor_cast.rms_norm(hidden_states, 1.0 + self.weight.float(), self.eps)


def _apply_step5_fused_norms(module):
    """Route every Step3p7 RMSNorm below ``module`` through the fused operator."""
    for submodule in module.modules():
        if isinstance(submodule, Step3p7RMSNorm):
            submodule.forward = types.MethodType(_step5_fused_rms_norm_forward, submodule)


def resolve_step5_quant_config(quant_config):
    """Pin the FP8 GEMM output to BF16 so a quantized exchange can round-trip.

    vllm-ascend quantizes the routed tokens inside ``npu_moe_distribute_dispatch``,
    so the experts read an FP8 activation while their GEMMs still write the BF16
    activation dtype the combine exchanges. ``TensorCastQuantLinear`` otherwise
    derives the output dtype from its input, which would silently downcast the
    whole MoE output. Every FP8 GEMM in the deployment writes BF16, so stating it
    on the recipe is exact for this model and a no-op for the BF16 inputs.

    The checkpoint also leaves layers 88/89/90's expert weights BF16
    (``modules_to_not_convert``). That cannot be expressed here: ``maybe_reuse_layers``
    runs before quantization and keys the 88 MoE layers on their submodule
    structure, so one module instance serves all of them and a per-layer
    exclusion has no name to match. See step5-preview-p-alignment.md §21.8.
    """
    for linear_config in quant_config.linear_configs.values():
        if linear_config.out_dtype is None:
            linear_config.out_dtype = torch.bfloat16
    return quant_config


class Step5MLP(Step3p7MLP):
    def forward(self, hidden_states):
        return self.down_proj(
            step5_clamped_swiglu(self.gate_proj(hidden_states), self.up_proj(hidden_states), self.limit)
        )


class Step5DecoderLayer(Step3p7DecoderLayer):
    def __init__(self, config, layer_idx):
        main_layers = int(getattr(config, "num_hidden_layers", 0) or 0)
        is_mtp_layer = layer_idx >= main_layers
        # MTP blocks index per-layer arrays at their absolute layer index, which
        # is beyond the main-stack lists when the checkpoint declares no tail.
        # Build them from the padded per-layer view so the adapter's own
        # "no native MTP layers" validation fires instead of a bare IndexError.
        layer_config = step5_layer_config(config, layer_idx) if is_mtp_layer else config
        if is_mtp_layer:
            self._init_mtp_block(config, layer_idx, layer_config)
        else:
            super().__init__(config, layer_idx)
            self.self_attn = Step5Attention(config, layer_idx)
        self.fp32_residual = config.fp32_residual_connection
        self.activation_dtype = self.self_attn.q_proj.weight.dtype
        # FlashComm1 wiring is resolved once in ``patch_step5``; ``is_moe_layer``
        # is captured before ``patch_moe`` swaps the block for its parallel
        # wrapper, so the forward never has to probe the wrapped module.
        self.sequence_parallel = False
        self.sequence_parallel_group = None
        self.is_moe_layer = not hasattr(self.mlp, "limit")
        # Step5 clamps dense and shared FFNs independently, after SiLU.
        if hasattr(self.mlp, "limit"):
            self.mlp = Step5MLP(layer_config, layer_idx)
            swiglu_limits = getattr(layer_config, "swiglu_limits", None)
            self.mlp.limit = swiglu_limits[layer_idx] if swiglu_limits else 7.0
        else:
            self.mlp.shared_experts = Step5MLP(layer_config, layer_idx, is_shared_expert=True)
            self.mlp.gate.routed_scaling_factor = config.moe_router_scaling_factor
            self.mlp.gate.norm_expert_weight = config.norm_expert_weight

    def _init_mtp_block(self, config, layer_idx, layer_config):
        """Build an appended MTP block, which lives outside ``per_layer_config``.

        ``Step3p7DecoderLayer`` resolves its attention sub-config through
        ``config.per_layer_config[layer_idx]``, and that view is bounded by
        ``num_hidden_layers`` because the heterogeneous overrides only describe
        the main stack. The MTP block keeps its absolute layer index (the KV
        cache and RoPE lookups are keyed by it) but borrows the override of a
        main-stack layer with the same declared type, so only the lookup source
        differs from the parent implementation.
        """
        GradientCheckpointingLayer.__init__(self)
        self.hidden_size = config.hidden_size
        self.self_attn = Step5Attention(config, layer_idx)
        self.attention_type = step5_layer_type(config, layer_idx)
        if self.mlp_layer_type(config, layer_idx) == "sparse":
            mlp_class = Step3p7SparseMoeBlock
        else:
            mlp_class = Step3p7MLP
        self.mlp = mlp_class(layer_config, layer_idx)
        self.input_layernorm = Step3p7RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = Step3p7RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    @staticmethod
    def mlp_layer_type(config, layer_idx: int) -> str:
        """Dense/MoE dispatch for an appended MTP layer.

        The checkpoint's ``mtp_mlp_layer_types`` wins over the padded main-stack
        list: Step5's MTP blocks carry a plain MLP even though the last
        main-stack layer is MoE, so repeating the last entry would build an MoE
        block the checkpoint does not have.
        """
        main_layers = int(getattr(config, "num_hidden_layers", 0) or 0)
        if layer_idx >= main_layers:
            mtp_layer_types = getattr(config, "mtp_mlp_layer_types", None) or []
            mtp_idx = layer_idx - main_layers
            if 0 <= mtp_idx < len(mtp_layer_types):
                return mtp_layer_types[mtp_idx]
        mlp_layer_types = getattr(config, "mlp_layer_types", None) or []
        if 0 <= layer_idx < len(mlp_layer_types):
            return mlp_layer_types[layer_idx]
        return mlp_layer_types[-1] if mlp_layer_types else "dense"

    def _post_attention_scale(self):
        """Scale factor for the fused post-attention RMSNorm (Gemma ``1 + w``)."""
        return 1.0 + self.post_attention_layernorm.weight.float()

    def _fused_post_attention_norm(self, attn, residual):
        """Add, normalize and cast back as the one kernel vLLM-Ascend runs.

        ``fused_add_rms_norm_cast`` adds the attention output into the fp32
        residual, normalizes the sum and casts the result back, so the traced
        layer keeps the row-parallel reduction as the norm's direct producer and
        saves the separate bf16->fp32 upcast of the layer output.

        Under FlashComm1 that reduction is the layer's own ``reduce_scatter``
        (see ``_forward_sequence_parallel``), which is why it lands on the
        rank-local sequence shard exactly like the measured
        ``fused_add_rms_norm_cast`` on 8 of 32 decode tokens.
        """
        return torch.ops.tensor_cast.add_rms_norm_fp32_residual(
            attn,
            residual,
            self._post_attention_scale(),
            self.post_attention_layernorm.eps,
        )

    def forward(self, hidden_states, attention_mask=None, position_embeddings=None, **kwargs):
        if self.sequence_parallel:
            return self._forward_sequence_parallel(
                hidden_states, attention_mask=attention_mask, position_embeddings=position_embeddings, **kwargs
            )
        residual = hidden_states.float() if self.fp32_residual else hidden_states
        # Norm + cast in one kernel: the fp32 residual is normalized and written
        # straight to the activation dtype (vllm-ascend's rms_norm_cast).
        normalized = torch.ops.tensor_cast.rms_norm_cast(
            residual, self.input_layernorm.weight, self.input_layernorm.eps, self.activation_dtype
        )
        attn, _ = self.self_attn(normalized, position_embeddings, attention_mask, **kwargs)
        if self.fp32_residual:
            normalized, residual = self._fused_post_attention_norm(attn, residual)
            ff = self.mlp(normalized)
            # Mixed-dtype add: the bf16 update is promoted in-register into the
            # fp32 residual instead of being materialized as fp32 first.
            return torch.ops.tensor_cast.residual_add_bf16(ff, residual)
        residual = residual + attn
        normalized = self.post_attention_layernorm(residual).to(self.activation_dtype)
        ff = self.mlp(normalized)
        return residual + ff

    def _forward_sequence_parallel(self, hidden_states, attention_mask=None, position_embeddings=None, **kwargs):
        """One decoder layer on vLLM-Ascend's FlashComm1 token layout.

        ``AscendStep5DecoderLayer.forward`` keeps the layer on the rank-local
        sequence shard, all-gathers the normalized activation for the attention
        block, reduce-scatters the row-parallel ``o_proj`` partial straight back
        into the shard, and runs the router, the experts and the shared expert on
        that shard. The dense FFN gathers around its own block for the same
        reason (``AscendStep5MLP``: gathered gate/up, unreduced down_proj,
        ``sp_reduce_scatter``). The layer hands the shard back, exactly like
        ``AscendStep5DecoderLayer.forward``: the one full-token gather of the
        block sits at the model exit (``AscendStep5Model``'s ``sp_all_gather``
        before the final norm, the LM head and the MTP projection), which
        ``_apply_step5_sequence_parallel_exit_gather`` charges once per pass.

        Shapes this reproduces, per 32-token decode step at TP4 (measured op
        table, 1202_1.md §7.3): ``fused_add_rms_norm_cast`` on 8 rows,
        ``hcom_allGather`` 8 -> 32, qkv/attention/o_proj on 32,
        ``hcom_reduceScatter`` 32 -> 8, router ``[8,4096]x[352,4096]``,
        ``MoeGatingTopK`` on ``[8,352]``, ``MoeDistributeDispatch`` ``[8,4096]``.
        """
        group = self.sequence_parallel_group
        axis = -2 if hidden_states.dim() == 3 else 0
        residual = hidden_states.float() if self.fp32_residual else hidden_states
        # Each rank owns one contiguous token shard at the layer entry. vLLM-Ascend
        # slices only the full chunk -- it compares the incoming length against the
        # packed token count (``input_is_sequence_parallel = hidden.shape[0] !=
        # full_num_tokens``) -- so a tensor that is already rank-local, like the MTP
        # verify window, passes through unsliced instead of being cut twice.
        if self._sp_full_token_count(kwargs) in (None, residual.shape[axis]):
            residual = group.slice(residual, dim=axis)
        normalized = torch.ops.tensor_cast.rms_norm_cast(
            residual, self.input_layernorm.weight, self.input_layernorm.eps, self.activation_dtype
        )
        gathered = group.all_gather(normalized, dim=axis)
        if getattr(self.self_attn.o_proj, "reduce_output", False):
            raise ValueError(
                "Step5 FlashComm1 needs the o_proj row-parallel all-reduce disabled: the layer "
                "reduce-scatters its partial output instead"
            )
        attn, _ = self.self_attn(gathered, position_embeddings, attention_mask, **kwargs)
        attn = group.reduce_scatter(attn, dim=axis)
        if self.fp32_residual:
            normalized, residual = self._fused_post_attention_norm(attn, residual)
        else:
            residual = residual + attn
            normalized = self.post_attention_layernorm(residual).to(self.activation_dtype)
        if self.is_moe_layer:
            ff = self.mlp(normalized)
        else:
            if getattr(self.mlp.down_proj, "reduce_output", False):
                raise ValueError(
                    "Step5 FlashComm1 needs the dense down_proj all-reduce disabled: the layer "
                    "reduce-scatters its partial output instead"
                )
            ff = group.reduce_scatter(self.mlp(group.all_gather(normalized, dim=axis)), dim=axis)
        if self.fp32_residual:
            return torch.ops.tensor_cast.residual_add_bf16(ff, residual)
        return residual + ff

    @staticmethod
    def _sp_full_token_count(kwargs):
        """Packed token count of the whole chunk, from the attention metadata."""
        metadata = kwargs.get("attention_meta")
        query_lens = getattr(metadata, "query_lens_values", None) if metadata is not None else None
        return sum(query_lens) if query_lens else None


class Step5TextModel(Step3p7TextModel):
    config_class = Step5Config

    def __init__(self, config):
        Step3p7PreTrainedModel.__init__(self, config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size
        self.embed_tokens = torch.nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)
        self.layers = torch.nn.ModuleList([Step5DecoderLayer(config, i) for i in range(config.num_hidden_layers)])
        self.norm = Step3p7RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = Step3p7RotaryEmbedding(config=config)
        self.gradient_checkpointing = False
        self.post_init()
        # Pipeline stages other than the first replace ``embed_tokens`` with a
        # ``PPMissingLayer`` after construction, so the activation dtype this
        # forward restores has to be captured while the embedding still exists.
        self.stage_output_dtype = self.embed_tokens.weight.dtype

    def forward(self, *args, **kwargs):
        result = super().forward(*args, **kwargs)
        # Official final norm restores the activation dtype before lm_head.
        embed_weight = getattr(self.embed_tokens, "weight", None)
        dtype = self.stage_output_dtype if embed_weight is None else embed_weight.dtype
        if isinstance(result, tuple):
            return (result[0].to(dtype), *result[1:])
        result.last_hidden_state = result.last_hidden_state.to(dtype)
        return result


class Step5VisionModel(Step3p7VisionModel):
    def forward(self, pixel_values, **kwargs):
        batch, _, height, width = pixel_values.shape
        grid_h, grid_w = height // self.config.patch_size, width // self.config.patch_size
        hidden = self.pre_layernorm(self.embeddings(pixel_values, interpolate_pos_encoding=True))
        rows, cols = torch.meshgrid(
            torch.arange(grid_h, device=hidden.device), torch.arange(grid_w, device=hidden.device), indexing="ij"
        )
        positions = torch.stack((rows, cols), dim=-1).reshape(1, grid_h * grid_w, 2)
        rotary = self.rotary_emb(hidden, positions)
        for layer in self.layers:
            hidden = layer(hidden, position_embeddings=rotary, **kwargs)
        hidden = hidden.transpose(1, 2).reshape(batch, self.config.hidden_size, grid_h, grid_w)
        hidden = self.downsampler2(self.downsampler1(hidden))
        return BaseModelOutput(last_hidden_state=hidden.flatten(2).transpose(1, 2))


class Step5VLModel(Step3p7Model):
    config_class = Step5VLConfig

    def __init__(self, config):
        Step3p7PreTrainedModel.__init__(self, config)
        self.vision_model = Step5VisionModel(config.vision_config)
        for layer in self.vision_model.layers:
            layer.self_attn = Step5VisionAttention(config.vision_config)
        self.language_model = Step5TextModel(config.text_config)
        self.vocab_size = config.text_config.vocab_size
        self.multi_modal_projector = torch.nn.Linear(
            config.vision_config.hidden_size * 4, config.text_config.hidden_size, bias=config.projector_bias
        )
        self.image_placeholder_token_id = config.image_token_id
        self.post_init()

    def get_placeholder_mask(self, input_ids, inputs_embeds, image_features):
        # Simulation has shape-only IDs. Avoid the HF scalar-value assertion;
        # input_generator reserves the exact number of projected image tokens.
        if input_ids is not None and input_ids.is_meta:
            return (input_ids == self.config.image_token_id).unsqueeze(-1)
        return super().get_placeholder_mask(input_ids, inputs_embeds, image_features)


class Step5ExpertMLP(MoeExpertMLP):
    def __init__(self, original_experts_module, expert_idx):
        super().__init__(original_experts_module, expert_idx)
        self.limit = original_experts_module.limit

    def forward(self, hidden_states):
        # See ``step5_clamped_swiglu``: keep the per-expert activation a single
        # operator so SinkSplitPass can hoist the expert token split past it and
        # group every expert's down projection into one grouped matmul.
        return self.down_proj(
            step5_clamped_swiglu(self.gate_proj(hidden_states), self.up_proj(hidden_states), self.limit)
        )


def route_step5_gate(
    gate,
    hidden_states,
    top_k,
    input_ids=None,
    moe_layer_idx=None,
    *,
    tp_size=1,
    tp_rank=0,
):
    """Step5's FLOAT router, computed on the tokens the MoE block is handed.

    ``vllm_ascend.models.step5.model.AscendStep5MoE.forward`` runs ``self.gate``
    on exactly the activation it receives, and under FlashComm1
    (``use_sequence_parallel_moe``) that is the reduce-scattered sequence shard:
    the measured gate GEMM is ``[8,4096] x [352,4096]`` in the 32-card decode
    case (32 tokens / TP4) and ``[4096,4096]`` for a 16384-token prefill chunk.
    The top-k/sigmoid epilogue then reads the same rows -- the measured
    ``MoeGatingTopK`` gets ``[8,352]`` -- and the routed experts are dispatched
    from that local set.

    Widening the domain here (once ``EP`` replicas of ``T / TP`` rows, then a
    ``tensor_split`` back) invented a 256x352 gating block in decode and handed
    the router rows no rank owned; the shard the layer produces is the correct
    domain, so the gate simply consumes it (issue: router shape audit).
    """
    del tp_size, tp_rank
    if not gate.norm_expert_weight:
        raise ValueError("Step5 simulation currently requires normalized expert weights")
    # One FLOAT GEMM that eats the bf16 activation directly: no fp32 copy of
    # the routed token block is ever materialized.
    logits = torch.ops.tensor_cast.step5_router_gemm(hidden_states, gate.weight.float())
    weights, indices = torch.ops.tensor_cast.moe_gating_top_k_sigmoid(
        logits, top_k, gate.routed_scaling_factor, gate.e_score_correction_bias
    )
    return indices, weights.to(hidden_states.dtype)


def _validate_step5_mtp(model):
    """Step5 MTP consumes the native next-token layers declared by the checkpoint.

    The hub config declares ``num_nextn_predict_layers=3`` and the weights carry
    ``model.layers.{num_hidden_layers..}`` MTP blocks (enorm/hnorm/eh_proj +
    decoder block + shared head). Simulating more MTP steps than the checkpoint
    owns would invent layers that have no weights, and simulating any at all on a
    checkpoint without them would fabricate structure, so both are rejected
    while a prefix (fewer speculative tokens than MTP layers) stays valid.
    """
    mtp_config = model.model_config.mtp_config
    if mtp_config is None:
        return
    text_config = getattr(model, "text_config", None) or model.hf_config
    declared = int(getattr(text_config, "num_nextn_predict_layers", 0) or 0)
    requested = int(mtp_config.num_mtp_layers)
    if declared <= 0:
        raise ValueError(
            "Step5 checkpoint declares no MTP layers (num_nextn_predict_layers=0); run without speculative decoding"
        )
    if requested > declared:
        raise ValueError(
            f"Step5 checkpoint declares {declared} native MTP layer(s) but "
            f"{requested} were requested; lower --num-speculative-tokens"
        )


def _validate_step5_tp_geometry(model):
    """Reject TP layouts the Step5 head geometry cannot express.

    Q heads split evenly across ranks, and the 4 KV/provider groups must either
    partition the same way or be replicated when TP exceeds them (the official
    ``_groups_per_rank`` rule). Anything else would give a rank a fractional
    group, which the sharded projections silently cannot represent, so fail with
    the model-level reason instead of a projection-level head error.
    """
    text_config = getattr(model, "text_config", None) or model.hf_config
    tp_size = int(model.model_config.parallel_config.tensor_parallel_size or 1)
    if tp_size <= 1:
        return
    num_heads = int(getattr(text_config, "num_attention_heads", 0) or 0)
    num_groups = int(getattr(text_config, "num_key_value_heads", 0) or 0)
    if num_heads and num_heads % tp_size:
        raise ValueError(f"Step5 num_attention_heads={num_heads} is not divisible by tp_size={tp_size}")
    if num_heads and num_groups and num_heads % num_groups:
        raise ValueError(f"Step5 num_attention_heads={num_heads} is not divisible by num_attention_groups={num_groups}")
    if num_groups and num_groups % tp_size and tp_size % num_groups:
        raise ValueError(
            f"Step5 tp_size={tp_size} and num_attention_groups={num_groups} are incompatible: "
            "one must divide the other (TP above the group count replicates KV heads)"
        )


def _step5_sequence_parallel_enabled(model) -> bool:
    """Whether this deployment runs vLLM-Ascend's FlashComm1 sequence parallel.

    ``vllm_ascend.patch.platform.patch_parallel_config.use_sequence_parallel_moe``
    derives the flag from ``all2all_backend == "allgather_reducescatter"`` with
    expert parallelism on TP > 1, i.e. the measured Step5 node always runs it.
    The simulation takes the same switch from the existing compilation pass flag
    so every other model (and a Step5 run without it) keeps the historical
    full-token layout.
    """
    parallel = model.model_config.parallel_config
    return (
        bool(config.compilation.passes.enable_sequence_parallel)
        and int(parallel.tensor_parallel_size or 1) > 1
        and int(parallel.expert_parallel_size or 1) > 1
    )


def _apply_step5_sequence_parallel(model) -> None:
    """Hand every Step5 block the FlashComm1 token layout.

    The layer needs the TP group to reduce-scatter its attention output and the
    MoE block must stop sharding on its own: ``ParallelMoELayer`` would
    otherwise slice the already-local shard a second time and all-gather it back.
    """
    tp_group = model.parallel_group_manager.tp_group
    for module in model._inner.modules():
        if isinstance(module, Step5DecoderLayer):
            module.sequence_parallel = True
            module.sequence_parallel_group = tp_group
    moe_config = model.model_config.moe_config
    if moe_config is not None:
        moe_config.input_is_sequence_parallel = True
    _apply_step5_sequence_parallel_exit_gather(model, tp_group)


def _gather_step5_model_output(group, output):
    """All-gather the hidden state of a model output, keeping its container.

    The layer stack hands back the rank-local shard, so the model exit has to
    restore the full chunk for the final norm, the LM head and the MTP
    projection. ``return_dict`` decides whether the hidden state arrives as a
    bare tensor, as ``ModelOutput.last_hidden_state`` or as element 0 of the
    tuple (``CausalLmWrapper`` reads it that way), so every carrier is handled.
    """
    hidden = output if isinstance(output, torch.Tensor) else getattr(output, "last_hidden_state", None)
    if not isinstance(hidden, torch.Tensor):
        if isinstance(output, (tuple, list)) and output and isinstance(output[0], torch.Tensor):
            hidden = output[0]
        else:
            return output
    if hidden.dim() not in (2, 3):
        return output
    gathered = group.all_gather(hidden, dim=-2 if hidden.dim() == 3 else 0)
    if isinstance(output, torch.Tensor):
        return gathered
    if isinstance(output, (tuple, list)):
        return type(output)((gathered, *output[1:]))
    output.last_hidden_state = gathered
    return output


def _apply_step5_sequence_parallel_exit_gather(model, tp_group) -> None:
    """Charge vLLM-Ascend's single model-exit ``sp_all_gather``.

    ``AscendStep5Model.forward`` closes the layer loop with ``sp_all_gather`` so the
    final norm, the LM head and the MTP projection all read the full chunk, while
    the layers below hand back the rank-local shard. The text model carries the
    gather because every path ends there: the VL wrapper delegates to it, and a
    pipeline-stage model re-wraps that same instance after the VL wrapper is
    dropped, so patching the outer wrapper would lose the gather under PP.
    """
    candidates = [m for m in model._inner.modules() if isinstance(m, (Step5VLModel, Step5TextModel))]
    text_models = [m for m in candidates if isinstance(m, Step5TextModel)]
    target = text_models[0] if text_models else (candidates[0] if candidates else None)
    if target is None:
        return
    model_forward = target.forward

    def forward(*args, **kwargs):
        return _gather_step5_model_output(tp_group, model_forward(*args, **kwargs))

    target.forward = forward


def patch_step5(model):
    _validate_step5_mtp(model)
    parallel = model.model_config.parallel_config
    if parallel.decode_context_parallel_size != 1 or parallel.vision_tensor_parallel_size != 1:
        raise ValueError("Step5 currently requires DCP=1 and vision TP=1")
    if model.model_config.quant_config.attention_configs:
        raise ValueError("Step5 currently requires an unquantized KV cache")
    _validate_step5_tp_geometry(model)
    pg = model.parallel_group_manager
    tp_group = pg.tp_group
    _apply_step5_fused_norms(model._inner)
    for module in model._inner.modules():
        if isinstance(module, Step5Attention):
            module.g_proj = ColumnParallelLinear(
                module.g_proj, tp_group, tp_group, head_num=module.config.num_attention_heads
            )
            module.configure_indexer_tp(tp_group)
    if _step5_sequence_parallel_enabled(model):
        _apply_step5_sequence_parallel(model)


for _model_type, _config, _model in (
    ("step5", Step5Config, Step5TextModel),
    ("step5_vl", Step5VLConfig, Step5VLModel),
):
    AutoConfig.register(_model_type, _config)
    AutoModel.register(_config, _model)
    register_model_profile(
        ModelProfile(
            model_type=_model_type,
            model_family="step5",
            moe_module_name="Step3p7SparseMoeBlock",
            moe_num_experts_key="n_routed_experts",
            moe_gate_router=route_step5_gate,
            # vllm-ascend moves the MoE tokens with npu_moe_distribute_dispatch_v2
            # and npu_moe_distribute_combine_v2, which write the expert-major
            # buffer once each instead of materialising the generic vLLM
            # repeat/regroup/expand blocks.
            moe_fused_distribute_comm=True,
            custom_expert_module_type=Step5ExpertMLP,
            mtp_block_module_name="Step5DecoderLayer",
            patch_method=patch_step5,
            quant_config_resolver=resolve_step5_quant_config,
            # 23 full-attention (DSA) + 72 sliding-window layers: the sliding
            # layers only retain ``sliding_window`` tokens per request, so a
            # global full-history block count would overstate the KV pool by
            # ~3.8x at 128k context. Mirrors vllm-ascend's per-group planner
            # (``models/step5/cache_config.py``).
            kv_capacity_policy="hybrid_window",
            language_module_path="language_model" if _model_type == "step5_vl" else None,
            language_layers_path_str="language_model.layers" if _model_type == "step5_vl" else "layers",
            visual_module_path="vision_model" if _model_type == "step5_vl" else None,
            language_model_only_extra_paths=("multi_modal_projector",) if _model_type == "step5_vl" else (),
            visual_layers_module_path="vision_model.layers" if _model_type == "step5_vl" else None,
            visual_layers_path_str="vision_model.layers" if _model_type == "step5_vl" else None,
        )
    )
