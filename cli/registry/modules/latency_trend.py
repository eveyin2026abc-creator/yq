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

"""Parameters shared by latency-trend and fixed-strategy text-generate reports."""

import argparse

from cli.registry import shared as S
from cli.registry import validators as V
from cli.registry.datatypes import ModuleSpec, Param, ValidatorRef
from cli.registry.modules import text_generate as T

SPEC = ModuleSpec(
    module_id="latency_trend",
    title="Batch-size latency trends",
    cli_prog="msmodeling inference latency-trend",
    cli_description="Compare batch sizes and explicit parallel strategies in an offline HTML report.",
    log_options=False,
    fields=[
        S.MODEL_ID,
        T.NUM_QUERIES.override(required=False, cli_help="Global batch sizes to scan, e.g. --num-queries 1 2 4 8."),
        Param(name="batch-sizes", data_type="string", default="1,2,4,8,16,32,64", cli_help=argparse.SUPPRESS),
        Param(
            name="device",
            data_type="string[]",
            nargs="+",
            cli_action="extend",
            cli_extra_flags=("devices",),
            cli_help="Hardware profiles to compare with --strategy. Default: TEST_DEVICE.",
        ),
        Param(name="phase", data_type="string", choices=["decode", "prefill"], default="decode"),
        T.QUERY_LENGTH.override(required=False),
        T.CONTEXT_LENGTH.override(default=None),
        T.TP_SIZE,
        Param(
            name="input-length",
            data_type="integer",
            default=4096,
            cli_help="Prompt length used for TTFT and ITL in multi-strategy mode.",
        ),
        Param(
            name="strategy",
            data_type="string",
            cli_action="append",
            default=[],
            cli_metavar="[NAME:]tp-size=N,pp-size=N,dp-size=N,ep-size=N,dcp-size=N",
            cli_help="Repeat to compare fixed strategies, e.g. tp=4,ep=2,mtp=2,accept=1.8. "
            "Name and device count are inferred when omitted. No search is performed.",
        ),
        Param(name="strategy-file", data_type="string", cli_help="JSON or YAML file with a strategies list."),
        Param(
            name="ttft-limit",
            data_type="number",
            cli_extra_flags=("ttft-sla-ms",),
            cli_dest="ttft_sla_ms",
            cli_help="TTFT limit in milliseconds.",
        ),
        Param(
            name="tpot-limit",
            data_type="number",
            cli_extra_flags=("itl-sla-ms",),
            cli_dest="itl_sla_ms",
            cli_help="ITL/TPOT limit in milliseconds per token.",
        ),
        Param(name="metrics", data_type="string", default="ttft,itl", cli_help="Metrics: ttft, itl, or ttft,itl."),
        Param(name="top-k", data_type="integer", default=10),
        Param(
            name="quantize-linear-action",
            data_type="string",
            default="DISABLED",
            cli_extra_flags=("quantize-linear",),
            cli_dest="quantize_linear",
        ),
        Param(name="performance-model", data_type="string", default="analytic", choices=["analytic"]),
        T.NUM_HIDDEN_LAYERS_OVERRIDE.override(cli_extra_flags=("num-hidden-layers",), cli_dest="num_hidden_layers"),
        T.HTML_FILE.override(
            default="latency-trend.html",
            cli_extra_flags=("output",),
            cli_dest="output",
            cli_help="HTML output path. A JSON file with the same stem is written beside it.",
        ),
    ],
    validators=[ValidatorRef(name="latencyTrendReport", fn=V.latency_trend_report)],
)
