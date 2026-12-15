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

"""Per-layer paged-KV capacity policy.

Why this exists
---------------
``_get_kv_cache_info`` sizes every paged KV cache from one global ``num_blocks``,
so every layer is charged the whole request history. Hybrid-attention models do
not work that way: only the full-attention layers keep the full history, while a
sliding-window layer retains ``window`` tokens per request (its block manager
recycles the ring and only admits a few pages). Charging a windowed layer the
full context therefore overstates the KV pool by the full/window layer ratio --
3.8x for Step5-Preview at 128k context, which is what made the simulator reject
a 128k x 8-request case that the real serving stack runs comfortably.

Policy is opt-in per model through ``ModelProfile.kv_capacity_policy``; the
default ``"full"`` reproduces the historical allocation byte-for-byte, so every
model that does not declare a policy keeps its existing memory and timing
numbers.

What the policy does NOT change
-------------------------------
Only the block count of a layer's paged cache changes. No operator is affected:
``reshape_and_cache``/``ScatterPaKvCache`` writes ``query_len`` tokens per step
and ``step5_attention`` derives its read traffic from ``seq_lens`` plus the
window/topk cap, so KV bytes and kernel time stay independent. The sparse
indexer summary cache is likewise untouched (it is sized from the global pool in
``input_generator``), as is the attention timing model.

Relationship to vLLM-ascend
---------------------------
The numbers mirror ``vllm_ascend/models/step5/cache_config.py``
(``get_step5_max_memory_usage``): the sparse group grows as ``seq_len`` while
each sliding group saturates at its admission cap (``cdiv(min(sw - 1 + extra,
max_len), block) + 1`` pages, i.e. 5 x 128 = 640 tokens at ``window = 512``).
Both sides then land within 1% of the same total; the readable
``min(seq_len, window) + query_len`` form is kept, with
``SLIDING_WINDOW_CAPACITY_SLACK_TOKENS`` available to align to whole pages.
"""

from typing import List, Optional

POLICY_FULL = "full"
POLICY_HYBRID_WINDOW = "hybrid_window"

#: Accepted ``kv_capacity_policy`` values.
SUPPORTED_POLICIES = (POLICY_FULL, POLICY_HYBRID_WINDOW)

#: ``ModelProfile`` field and model-instance attribute carrying the policy.
#: An attribute on the model object wins, which keeps fixtures and one-off
#: invocations independent of the registry.
POLICY_ATTRIBUTE = "kv_capacity_policy"

#: Extra tokens granted to a sliding-window layer. vLLM's block manager saturates
#: the sliding group at whole pages (one page beyond ``window - 1 + extra``), so
#: a page size here matches that bookkeeping exactly; the default keeps
#: "window + this step's writes" (the difference is < 1% of total KV).
SLIDING_WINDOW_CAPACITY_SLACK_TOKENS = 0

#: Attention types that keep only a bounded history.
SLIDING_LAYER_TYPE = "sliding_attention"

_WINDOW_FIELDS = ("sliding_window", "sliding_window_size", "swa_sliding_window")


def _normalize_policy(value: object, source: str) -> str:
    text = str(value).strip().lower()
    if text not in SUPPORTED_POLICIES:
        raise ValueError(
            f"{source} declares unsupported kv_capacity_policy={value!r}; expected one of {SUPPORTED_POLICIES}"
        )
    return text


def _lookup_profile(model_type: str):
    """ModelProfile for ``model_type`` or None (lazy import keeps ``core`` light)."""
    from ..transformers.custom_model_registry import get_model_profile

    return get_model_profile(model_type)


def resolve_kv_capacity_policy(model) -> str:
    """Resolve the capacity policy of ``model``: instance attribute, profile, default.

    ``str`` values only: unit fixtures pass ``MagicMock`` objects, whose arbitrary
    attributes must not be mistaken for a declaration.
    """
    override = getattr(model, POLICY_ATTRIBUTE, None)
    if isinstance(override, str):
        return _normalize_policy(override, f"{type(model).__name__}.{POLICY_ATTRIBUTE}")
    model_type = getattr(getattr(getattr(model, "model_config", None), "hf_config", None), "model_type", None)
    if not isinstance(model_type, str) or not model_type:
        return POLICY_FULL
    profile = _lookup_profile(model_type)
    declared = getattr(profile, POLICY_ATTRIBUTE, None) if profile is not None else None
    if not isinstance(declared, str):
        return POLICY_FULL
    return _normalize_policy(declared, f"ModelProfile({model_type!r}).{POLICY_ATTRIBUTE}")


def _candidate_configs(model):
    """Config objects that may declare layer types and the sliding window."""
    candidates = (
        getattr(model, "text_config", None),
        getattr(getattr(getattr(model, "model_config", None), "hf_config", None), "text_config", None),
        getattr(getattr(model, "model_config", None), "hf_config", None),
    )
    seen = set()
    for config in candidates:
        if config is None or id(config) in seen:
            continue
        seen.add(id(config))
        yield config


def _string_list(value: object) -> List[str]:
    if not isinstance(value, (list, tuple)):
        return []
    return [item for item in value if isinstance(item, str)]


def sliding_window_tokens(model) -> Optional[int]:
    """Declared sliding-window size in tokens, or None when the model has none."""
    for config in _candidate_configs(model):
        for field in _WINDOW_FIELDS:
            value = getattr(config, field, None)
            if isinstance(value, int) and not isinstance(value, bool) and value > 0:
                return value
    return None


def layer_attention_type(model, layer_idx: int) -> Optional[str]:
    """Attention type declared for ``layer_idx`` ("sliding_attention"/"full_attention").

    Mirrors ``tensor_cast.layers.step5.step5_layer_type``: ``layer_types`` covers
    the main stack, appended MTP layers live in ``mtp_layer_types``, and a config
    that declares neither falls back to the last declared type. Kept local so
    ``core`` does not import model adapters.
    """
    for config in _candidate_configs(model):
        layer_types = _string_list(getattr(config, "layer_types", None))
        if not layer_types:
            continue
        if 0 <= layer_idx < len(layer_types):
            return layer_types[layer_idx]
        mtp_layer_types = _string_list(getattr(config, "mtp_layer_types", None))
        main_layers = getattr(config, "num_hidden_layers", None)
        if isinstance(main_layers, int) and mtp_layer_types:
            mtp_idx = layer_idx - main_layers
            if 0 <= mtp_idx < len(mtp_layer_types):
                return mtp_layer_types[mtp_idx]
        return layer_types[-1]
    return None


def kv_capacity_seq_len(
    model,
    layer_idx: int,
    seq_len: int,
    query_len: int,
    policy: Optional[str] = None,
) -> int:
    """Tokens this layer must retain per request, including this step's writes.

    ``seq_len`` is the request history, ``query_len`` the tokens written now.
    The default (and ``"full"``) is ``seq_len + query_len``; ``"hybrid_window"``
    charges a sliding-window layer ``min(seq_len, window) + query_len``. Keeping
    ``query_len`` in the windowed form matters: dropping it would under-count one
    prefill chunk (the cache must take the writes even past the window edge).
    """
    policy = resolve_kv_capacity_policy(model) if policy is None else policy
    if policy == POLICY_HYBRID_WINDOW and layer_attention_type(model, layer_idx) == SLIDING_LAYER_TYPE:
        window = sliding_window_tokens(model)
        if window is not None:
            return min(int(seq_len), window) + int(query_len) + SLIDING_WINDOW_CAPACITY_SLACK_TOKENS
    return int(seq_len) + int(query_len)


def capacity_num_blocks(capacity_tokens: int, batch_size: int, block_size: int) -> int:
    """Pages needed for ``batch_size`` requests of ``capacity_tokens`` each.

    Same ceiling as the global ``num_blocks`` derivation in ``generate_inputs``,
    so a layer whose capacity equals the full history gets the identical count.
    """
    if block_size <= 0:
        raise ValueError("block_size must be positive")
    return max(1, -(-(capacity_tokens * batch_size) // block_size))
