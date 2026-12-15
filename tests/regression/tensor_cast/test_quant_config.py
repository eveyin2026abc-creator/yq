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

"""test_quant_config

Whenever needed, you can execute the following code before importing transformers to configure the HuggingFace proxy.
```
import os

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
```
"""

import os
import unittest
from enum import Enum
from pathlib import Path

from parameterized import parameterized
from tensor_cast.transformers.utils import AutoModelConfigLoader, init_on_device_without_buffers
from tensor_cast.utils import get_modules_to_not_convert, pattern_match
from transformers.initialization import no_init_weights


class ConfigMode(Enum):
    """location of config file"""

    local = 0  # The configuration file is in a local directory.
    remote = 1  # The configuration file is in a remote directory


class QuantConfigTestCase(unittest.TestCase):
    def setUp(self):
        self.model_config_dir = str(Path(__file__).resolve().parents[2] / "assets" / "model_config")

    # ['lm_head', 're:.*self_attn.*', 're:.*shared_experts.*', 're:.*mlp\\.(gate|up|gate_up|down)_proj.*']
    # ["gate","e_score_correction_bias","lm_head"]

    @parameterized.expand(
        [
            # []
            ["deepseekv3.1_remote", ConfigMode.local, [False, False, False]],
            # ["lm_head", "re:.*self_attn.*", "re:.*shared_experts.*", "re:.*mlp\\.(gate|up|gate_up|down)_proj.*"]
            ["kimi_k2_thinking", ConfigMode.local, [True, True, True]],
            # ["gate","e_score_correction_bias","lm_head"]
            ["minimax_m2", ConfigMode.local, [True, True, False]],
        ]
    )
    def test_pattern_match(self, model_name_or_path, config_mode, match_result):
        test_case = [
            "lm_head",
            "model.layers.0.mlp.gate_proj",
            "model.layers.60.mlp.shared_experts.down_proj",
        ]
        if config_mode == ConfigMode.local:
            model_name_or_path = os.path.join(self.model_config_dir, model_name_or_path)

        with init_on_device_without_buffers("meta"), no_init_weights():
            auto_loader = AutoModelConfigLoader()
            hf_config = auto_loader.load_config(model_name_or_path)
            quant_config = auto_loader.load_quant_config(hf_config)
            modules_to_not_convert = get_modules_to_not_convert(quant_config)
            test_result = [pattern_match(case, modules_to_not_convert) for case in test_case]

        self.assertListEqual(test_result, match_result)


def test_non_expert_none_keeps_those_linears_unquantized():
    """``NONE`` excludes non-expert linears instead of overriding their action.

    A BF16 checkpoint with MXFP8 routed experts runs exactly this layout: the
    experts are quantized by ``--quantize-linear-action`` while the attention /
    dense / shared-expert projections stay in the checkpoint dtype.
    """
    from tensor_cast.core.quantization.config import create_quant_config
    from tensor_cast.core.quantization.datatypes import QuantizeLinearAction
    from tensor_cast.utils import pattern_match

    config = create_quant_config(
        quantize_linear_action=QuantizeLinearAction.FP8,
        quantize_non_expert_linear_action=QuantizeLinearAction.NONE,
    )
    excluded = config.modules_to_not_convert
    for name in (
        "model.layers.0.self_attn.q_proj",
        "model.layers.0.mlp.gate_proj",
        "model.layers.0.mlp.shared_experts.down_proj",
    ):
        assert pattern_match(name, excluded), name
    # Routed experts keep the broad action and must not be excluded.
    assert not pattern_match("model.layers.3.experts.7.down_proj", excluded)
    assert pattern_match("lm_head", excluded)
