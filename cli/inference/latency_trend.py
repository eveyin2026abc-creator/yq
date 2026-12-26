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

"""Command line for the batch-size latency trend report."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import replace
from pathlib import Path

from cli.registry.argparse_adapter import build_argparser, parse_module_args
from cli.registry.modules import get_spec
from cli.registry.modules.text_generate import separate_batch_model
from cli.registry.validators import html_output_path, parse_latency_batches
from serving_cast.service.device_comparison import format_command as _format_command
from tools.latency_trend.report import LatencyReport, render_html, report_payload
from tools.latency_trend.strategy_report import render_strategy_html, strategy_payload
from tools.latency_trend.sweep import (
    StrategySpec,
    StrategyLatencyReport,
    SweepConfig,
    run_strategy_comparison,
    run_sweep,
)


def build_parser(*, command_name: str = "latency-trend") -> argparse.ArgumentParser:
    spec = replace(get_spec("latency_trend"), cli_prog=f"msmodeling inference {command_name}")
    return build_argparser(spec)


def _batch_sizes_from_args(args: argparse.Namespace) -> list[int]:
    # Also support callers building a SweepConfig directly from parser.parse_args().
    if args.num_queries is not None:
        return list(args.num_queries)
    return parse_latency_batches(args.batch_sizes)


def config_from_args(args: argparse.Namespace) -> SweepConfig:
    if args.phase == "decode":
        query_length = 1 if args.query_length is None else args.query_length
        context_length = 4096 if args.context_length is None else args.context_length
    else:
        query_length = 2048 if args.query_length is None else args.query_length
        context_length = 0 if args.context_length is None else args.context_length
    return SweepConfig(
        model_id=args.model_id or args.model_id_positional,
        batch_sizes=_batch_sizes_from_args(args),
        device=(args.device or ["TEST_DEVICE"])[0],
        phase=args.phase,
        query_length=query_length,
        context_length=context_length,
        tp_size=args.tp_size,
        quantize_linear=args.quantize_linear,
        performance_model=args.performance_model,
        top_k=args.top_k,
        num_hidden_layers=args.num_hidden_layers,
    )


def _strategy_from_mapping(values: dict, *, default_name: str | None = None) -> StrategySpec:
    aliases = {
        "tp": "tp_size",
        "pp": "pp_size",
        "dp": "dp_size",
        "ep": "ep_size",
        "dcp": "dcp_size",
        "devices": "num_devices",
        "mtp": "num_mtp_tokens",
        "accept": "acceptance_length",
        "tp-size": "tp_size",
        "pp-size": "pp_size",
        "dp-size": "dp_size",
        "ep-size": "ep_size",
        "dcp-size": "dcp_size",
        "num-devices": "num_devices",
        "num-mtp-tokens": "num_mtp_tokens",
        "acceptance-length": "acceptance_length",
    }
    normalized = {aliases.get(key, key): value for key, value in values.items()}
    name = str(normalized.pop("name", default_name or "")).strip()
    tp = int(normalized.get("tp_size", 1))
    pp = int(normalized.get("pp_size", 1))
    dp = int(normalized.get("dp_size", 1))
    ep = int(normalized.get("ep_size", 1))
    dcp = int(normalized.get("dcp_size", 1))
    mtp = int(normalized.get("num_mtp_tokens", 0))
    normalized.setdefault("num_devices", tp * pp * dp)
    if not name:
        parts = [f"TP{tp}"]
        if pp != 1:
            parts.append(f"PP{pp}")
        if dp != 1:
            parts.append(f"DP{dp}")
        if ep != 1:
            parts.append(f"EP{ep}")
        if dcp != 1:
            parts.append(f"DCP{dcp}")
        if mtp:
            parts.append(f"MTP{mtp}")
        name = "-".join(parts)
    allowed = {
        "num_devices",
        "tp_size",
        "pp_size",
        "dp_size",
        "ep_size",
        "dcp_size",
        "num_mtp_tokens",
        "acceptance_length",
    }
    unknown = sorted(set(normalized) - allowed)
    if unknown:
        raise argparse.ArgumentTypeError(f"unknown strategy fields: {', '.join(unknown)}")
    converted = {key: (float(value) if key == "acceptance_length" else int(value)) for key, value in normalized.items()}
    return StrategySpec(name=name, **converted)


def _parse_strategy(text: str) -> StrategySpec:
    if ":" in text:
        name, raw_fields = text.split(":", 1)
    else:
        name, raw_fields = "", text
    values: dict[str, str] = {}
    for item in raw_fields.split(","):
        if not item.strip():
            continue
        if "=" not in item:
            raise argparse.ArgumentTypeError(f"invalid strategy field {item!r}")
        key, value = item.split("=", 1)
        values[key.strip()] = value.strip()
    return _strategy_from_mapping(values, default_name=name.strip())


def _load_strategy_file(path: str) -> list[StrategySpec]:
    strategy_path = Path(path)
    text = strategy_path.read_text(encoding="utf-8")
    if strategy_path.suffix.lower() == ".json":
        payload = json.loads(text)
    else:
        try:
            import yaml
        except ImportError as exc:  # pragma: no cover - depends on optional environment
            raise argparse.ArgumentTypeError("YAML strategy files require PyYAML; use JSON instead") from exc
        payload = yaml.safe_load(text)
    raw_items = payload.get("strategies") if isinstance(payload, dict) else payload
    if not isinstance(raw_items, list):
        raise argparse.ArgumentTypeError("strategy file must contain a 'strategies' list")
    return [_strategy_from_mapping(dict(item)) for item in raw_items]


def strategies_from_args(args: argparse.Namespace) -> list[StrategySpec]:
    strategies = [_parse_strategy(text) for text in args.strategy]
    if args.strategy_file:
        file_items = _load_strategy_file(args.strategy_file)
        if not file_items:
            raise argparse.ArgumentTypeError("strategy file must contain at least one strategy")
        strategies.extend(file_items)
    names = [item.name for item in strategies]
    if len(names) != len(set(names)):
        raise argparse.ArgumentTypeError("strategy names must be unique")
    return strategies


def _validated_html_path(output: str) -> Path:
    error = html_output_path(output)
    if error:
        raise ValueError(error)
    return Path(output)


def write_report(report: LatencyReport, output: str) -> tuple[Path, Path]:
    html_path = _validated_html_path(output)
    html_path.write_text(render_html(report), encoding="utf-8")
    json_path = html_path.with_suffix(".json")
    json_path.write_text(json.dumps(report_payload(report), indent=2, ensure_ascii=False), encoding="utf-8")
    return html_path, json_path


def write_strategy_report(report: StrategyLatencyReport, output: str) -> tuple[Path, Path]:
    html_path = _validated_html_path(output)
    html_path.write_text(render_strategy_html(report, download_name=html_path.name), encoding="utf-8")
    json_path = html_path.with_suffix(".json")
    json_path.write_text(json.dumps(strategy_payload(report), indent=2, ensure_ascii=False), encoding="utf-8")
    return html_path, json_path


def emit_report(report: LatencyReport | StrategyLatencyReport, output: str, parser: argparse.ArgumentParser) -> Path:
    """Write both artifacts and print the same summary for either CLI entry."""
    try:
        if isinstance(report, StrategyLatencyReport):
            html_path, json_path = write_strategy_report(report, output)
        else:
            html_path, json_path = write_report(report, output)
    except ValueError as exc:
        parser.error(str(exc))
    print(f"Wrote {html_path}")
    print(f"Wrote {json_path}")
    if isinstance(report, LatencyReport):
        print(report_payload(report)["network_summary"])
    return html_path


def main(argv: list[str] | None = None, *, command_name: str = "latency-trend") -> int:
    parser = build_parser(command_name=command_name)
    command_argv = list(argv) if argv is not None else sys.argv[1:]
    args = parse_module_args(get_spec("latency_trend"), parser, separate_batch_model(command_argv))
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    try:
        strategies = strategies_from_args(args)
    except (OSError, ValueError, argparse.ArgumentTypeError) as exc:
        parser.error(str(exc))
    devices = list(dict.fromkeys(args.device or ["TEST_DEVICE"]))
    if strategies:
        command = _format_command(["msmodeling", "inference", command_name, *command_argv])
        options = dict(
            model_id=args.model_id,
            batch_sizes=args.num_queries,
            input_length=args.input_length,
            strategies=strategies,
            quantize_linear=args.quantize_linear,
            performance_model=args.performance_model,
            num_hidden_layers=args.num_hidden_layers,
            ttft_sla_ms=args.ttft_sla_ms,
            itl_sla_ms=args.itl_sla_ms,
            command=command,
            metrics=[part.strip() for part in args.metrics.split(",") if part.strip()],
        )
        if len(devices) > 1:
            import tensor_cast.device_profiles  # noqa: F401  (register device profiles)
            from cli.utils import check_device_targets
            from serving_cast.service.device_comparison import write_comparison
            from tools.latency_trend.strategy_report import comparison_payload

            targets = argparse.Namespace(device=devices, num_devices=max(s.num_devices for s in strategies))
            if check_device_targets(targets, logging.getLogger(__name__)) is None:
                parser.error("Invalid device selection for the requested strategies")
            reports = [run_strategy_comparison(device=device, **options) for device in devices]
            write_comparison(args.output, comparison_payload(reports))
            return 0
        report = run_strategy_comparison(device=devices[0], **options)
    else:
        report = run_sweep(config_from_args(args))
    emit_report(report, args.output, parser)
    return 0
