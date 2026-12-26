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

"""Compatibility imports for the original tools.latency_trend command."""

from cli.inference.latency_trend import (
    _batch_sizes_from_args,
    _format_command,
    build_parser,
    config_from_args,
    main,
    strategies_from_args,
    write_report,
    write_strategy_report,
)

__all__ = [
    "_batch_sizes_from_args",
    "_format_command",
    "build_parser",
    "config_from_args",
    "main",
    "strategies_from_args",
    "write_report",
    "write_strategy_report",
]
