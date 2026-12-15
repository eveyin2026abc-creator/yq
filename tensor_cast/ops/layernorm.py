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

from typing import List, Optional, Tuple

import torch

from ..utils import register_tensor_cast_op


@register_tensor_cast_op("rms_norm")
def _(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    return torch.empty_like(x).contiguous()


@register_tensor_cast_op("layer_norm")
def _(
    x: torch.Tensor,
    weight: Optional[torch.Tensor],
    bias: Optional[torch.Tensor],
    eps: float,
) -> torch.Tensor:
    return torch.empty_like(x).contiguous()


@register_tensor_cast_op("modulated_layer_norm")
def _(
    x: torch.Tensor,
    weight: Optional[torch.Tensor],
    bias: Optional[torch.Tensor],
    scale: torch.Tensor,
    shift: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    del scale, shift
    return torch.empty_like(x).contiguous()


@register_tensor_cast_op("rms_norm_quant")
def _(
    x: torch.Tensor,
    weight: torch.Tensor,
    quant_scale: torch.Tensor,
    quant_offset: torch.Tensor,
    eps: float,
    out_dtype: torch.dtype = torch.int8,
) -> torch.Tensor:
    return torch.empty_like(x, dtype=out_dtype).contiguous()


@register_tensor_cast_op("add_rms_norm")
def _(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    return torch.empty_like(x).contiguous()


@register_tensor_cast_op("add_rms_norm2")
def _(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    return torch.empty_like(x).contiguous(), torch.empty_like(x).contiguous()


@register_tensor_cast_op("rms_norm_cast")
def _(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """RMSNorm with the cast fused into the epilogue.

    Step5 normalizes the fp32 residual stream but consumes the result in the
    activation dtype. Normalizing to fp32 and casting afterwards costs a whole
    extra full-tensor pass; the fused kernel writes ``out_dtype`` directly.
    """
    return torch.empty_like(x, dtype=out_dtype).contiguous()


@register_tensor_cast_op("residual_add_bf16")
def _(x: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
    """``residual + x`` with the mixed-dtype promotion done in-register.

    The fp32 residual stream plus a bf16 layer output is one elementwise pass on
    hardware; materializing ``x.float()`` first would add a full upcast pass.
    """
    return torch.empty_like(residual).contiguous()


@register_tensor_cast_op("add_rms_norm_fp32_residual")
def _(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """``_fused_add_rms_norm_cast`` with the fp32 residual stream kept as is.

    Step5 keeps its residual stream in fp32 (``fp32_residual_connection``).
    ``add_rms_norm2`` shapes both results after the low-precision activation, so
    a caller holding an fp32 residual has to upcast the second result again --
    a full-tensor pass the fused kernel never runs. This variant returns the
    normalized activation in ``x``'s dtype and the updated residual in
    ``residual``'s dtype, which is exactly the two-dtype epilogue.
    """
    return torch.empty_like(x).contiguous(), torch.empty_like(residual).contiguous()


@register_tensor_cast_op("add_rms_norm_quant")
def _(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    quant_scale: torch.Tensor,
    quant_offset: torch.Tensor,
    eps: float,
    out_dtype: torch.dtype = torch.int8,
) -> torch.Tensor:
    return torch.empty_like(x, dtype=out_dtype).contiguous()


@register_tensor_cast_op("add_rms_norm_quant2")
def _(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    quant_scale: torch.Tensor,
    quant_offset: torch.Tensor,
    eps: float,
    out_dtype: torch.dtype = torch.int8,
) -> Tuple[torch.Tensor, torch.Tensor]:
    return torch.empty_like(x, dtype=out_dtype).contiguous(), torch.empty_like(x).contiguous()


@register_tensor_cast_op("rms_norm_dynamic_quant_symmetric")
def _(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    dims: List[int],
    scale_dtype: torch.dtype = torch.float32,
    out_dtype: torch.dtype = torch.int8,
) -> Tuple[torch.Tensor, torch.Tensor]:
    return torch.ops.tensor_cast.dynamic_quantize_symmetric(x, dims, scale_dtype=scale_dtype, out_dtype=out_dtype)


@register_tensor_cast_op("rms_norm_dynamic_quant_asymmetric")
def _(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    dims: List[int],
    scale_dtype: torch.dtype = torch.float32,
    out_dtype: torch.dtype = torch.int8,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return torch.ops.tensor_cast.dynamic_quantize_asymmetric(x, dims, scale_dtype=scale_dtype, out_dtype=out_dtype)


@register_tensor_cast_op("add_rms_norm_dynamic_quant_symmetric")
def _(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    dims: List[int],
    scale_dtype: torch.dtype = torch.float32,
    out_dtype: torch.dtype = torch.int8,
) -> Tuple[torch.Tensor, torch.Tensor]:
    return torch.ops.tensor_cast.dynamic_quantize_symmetric(x, dims, scale_dtype=scale_dtype, out_dtype=out_dtype)


@register_tensor_cast_op("add_rms_norm_dynamic_quant_asymmetric")
def _(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    dims: List[int],
    scale_dtype: torch.dtype = torch.float32,
    out_dtype: torch.dtype = torch.int8,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return torch.ops.tensor_cast.dynamic_quantize_asymmetric(x, dims, scale_dtype=scale_dtype, out_dtype=out_dtype)


@register_tensor_cast_op("add_rms_norm_dynamic_quant2_symmetric")
def _(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    dims: List[int],
    scale_dtype: torch.dtype = torch.float32,
    out_dtype: torch.dtype = torch.int8,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    x2 = torch.empty_like(x).contiguous()
    x1, scale = torch.ops.tensor_cast.dynamic_quantize_symmetric(x, dims, scale_dtype=scale_dtype, out_dtype=out_dtype)
    return x1, scale, x2


@register_tensor_cast_op("add_rms_norm_dynamic_quant2_asymmetric")
def _(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    dims: List[int],
    scale_dtype: torch.dtype = torch.float32,
    out_dtype: torch.dtype = torch.int8,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    x2 = torch.empty_like(x).contiguous()
    x1, scale, offset = torch.ops.tensor_cast.dynamic_quantize_asymmetric(
        x, dims, scale_dtype=scale_dtype, out_dtype=out_dtype
    )
    return x1, scale, offset, x2


@register_tensor_cast_op("rms_norm_dynamic_quant_mxfp4")
def _(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    group_size: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    return torch.ops.tensor_cast.dynamic_quantize_mxfp4(x, group_size=group_size)


@register_tensor_cast_op("add_rms_norm_dynamic_quant_mxfp4")
def _(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    group_size: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    return torch.ops.tensor_cast.dynamic_quantize_mxfp4(x, group_size=group_size)


@register_tensor_cast_op("add_rms_norm_dynamic_quant2_mxfp4")
def _(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    group_size: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    x2 = torch.empty_like(x).contiguous()
    x1, scale = torch.ops.tensor_cast.dynamic_quantize_mxfp4(x, group_size=group_size)
    return x1, scale, x2


@register_tensor_cast_op("rms_norm_dynamic_quant_mxfp8")
def _(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    group_size: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    return torch.ops.tensor_cast.dynamic_quantize_mxfp8(x, group_size=group_size)


@register_tensor_cast_op("add_rms_norm_dynamic_quant_mxfp8")
def _(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    group_size: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    return torch.ops.tensor_cast.dynamic_quantize_mxfp8(x, group_size=group_size)


@register_tensor_cast_op("add_rms_norm_dynamic_quant2_mxfp8")
def _(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    group_size: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    x2 = torch.empty_like(x).contiguous()
    x1, scale = torch.ops.tensor_cast.dynamic_quantize_mxfp8(x, group_size=group_size)
    return x1, scale, x2
