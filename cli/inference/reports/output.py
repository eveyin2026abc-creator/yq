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

"""Write text-generate reports and log their output paths."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from cli.inference.reports.latency import LatencyReport, render_html
from cli.inference.reports.strategy import render_strategy_html, strategy_payload
from cli.inference.reports.sweep import StrategyLatencyReport
from cli.registry.validators import html_output_path


logger = logging.getLogger(__name__)


def _validated_html_path(output: str) -> Path:
    error = html_output_path(output)
    if error:
        raise ValueError(error)
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def write_strategy_report(
    report: StrategyLatencyReport, output: str, *, html_only: bool = False
) -> tuple[Path, Path | None]:
    html_path = _validated_html_path(output)
    html_path.write_text(render_strategy_html(report, download_name=html_path.name), encoding="utf-8")
    if html_only:
        return html_path, None
    json_path = html_path.with_suffix(".json")
    json_path.write_text(
        json.dumps(strategy_payload(report), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return html_path, json_path


def emit_report(
    report: LatencyReport | StrategyLatencyReport,
    output: str,
    parser: argparse.ArgumentParser,
    *,
    html_only: bool = False,
) -> Path:
    """Write the requested report and log its output paths."""
    try:
        if isinstance(report, StrategyLatencyReport):
            html_path, json_path = write_strategy_report(report, output, html_only=html_only)
        else:
            html_path = _validated_html_path(output)
            html_path.write_text(render_html(report), encoding="utf-8")
            json_path = None
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    logger.info("Wrote %s", html_path)
    if json_path is not None:
        logger.info("Wrote %s", json_path)
    return html_path
