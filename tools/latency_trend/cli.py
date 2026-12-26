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
from pathlib import Path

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
    parser = argparse.ArgumentParser(
        prog=f"msmodeling inference {command_name}",
        description=(
            "Sweep batch size on one model and write an HTML report of network latency, "
            "the top operator latency curves, and where the dominant bound switches "
            "between memory and compute."
        ),
    )
    parser.add_argument("model_id", help="Hub id or local config directory")
    parser.add_argument(
        "--num-queries",
        nargs="+",
        type=int,
        default=None,
        help="Batch sizes to scan, matching text-generate (for example: --num-queries 1 2 4 8).",
    )
    parser.add_argument(
        "--batch-sizes",
        default="1,2,4,8,16,32,64",
        help=argparse.SUPPRESS,
    )
    parser.add_argument("--device", "--devices", nargs="+", action="extend",
                        help="Hardware profiles to compare with --strategy. Default: TEST_DEVICE.")
    parser.add_argument("--phase", choices=("decode", "prefill"), default="decode")
    parser.add_argument("--query-length", type=int, default=None)
    parser.add_argument("--context-length", type=int, default=None)
    parser.add_argument("--tp-size", type=int, default=1)
    parser.add_argument(
        "--input-length",
        type=int,
        default=4096,
        help="Prompt length used by both TTFT prefill and ITL decode in multi-strategy mode.",
    )
    parser.add_argument(
        "--strategy",
        action="append",
        default=[],
        metavar="[NAME:]tp-size=N,pp-size=N,dp-size=N,ep-size=N,dcp-size=N",
        help=(
            "Explicit strategy to compare, for example 'tp-size=8' or "
            "'tp-size=4,ep-size=2,num-mtp-tokens=2,acceptance-length=1.8'. "
            "Short field names such as tp and ep remain supported. "
            "Name and devices are inferred when omitted. Repeat for multiple strategies; no search is performed."
        ),
    )
    parser.add_argument(
        "--strategy-file",
        help="JSON or YAML file containing a top-level 'strategies' list.",
    )
    parser.add_argument(
        "--ttft-limit", "--ttft-sla-ms", dest="ttft_sla_ms", type=float,
        help="TTFT limit in milliseconds; --ttft-sla-ms is a compatibility alias.",
    )
    parser.add_argument(
        "--tpot-limit", "--itl-sla-ms", dest="itl_sla_ms", type=float,
        help="ITL/TPOT limit in milliseconds per token; --itl-sla-ms is a compatibility alias.",
    )
    parser.add_argument(
        "--metrics",
        default="ttft,itl",
        help="Comma-separated metrics to generate: ttft, itl, or ttft,itl (default).",
    )
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument(
        "--quantize-linear-action", "--quantize-linear",
        dest="quantize_linear",
        default="DISABLED",
        help="Linear quantization action (default DISABLED so the roofline is easier to read)",
    )
    parser.add_argument("--performance-model", default="analytic", choices=("analytic",))
    parser.add_argument(
        "--num-hidden-layers-override", "--num-hidden-layers",
        dest="num_hidden_layers",
        type=int,
        default=0,
        help="Override layer count for a shorter trial. 0 keeps the model config.",
    )
    parser.add_argument(
        "--html-file", "--output",
        dest="output",
        default="latency-trend.html",
        help="HTML report path. A .json file with the same stem is written beside it.",
    )
    return parser


def _parse_batch_sizes(text: str) -> list[int]:
    try:
        sizes = [int(part) for part in text.split(",") if part.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid batch size in {text!r}") from exc
    if not sizes:
        raise argparse.ArgumentTypeError("at least one batch size is required")
    return sizes


def _batch_sizes_from_args(args: argparse.Namespace) -> list[int]:
    sizes = list(args.num_queries) if args.num_queries is not None else _parse_batch_sizes(args.batch_sizes)
    if not sizes:
        raise argparse.ArgumentTypeError("at least one batch size is required")
    if any(size <= 0 for size in sizes):
        raise argparse.ArgumentTypeError("batch sizes must be positive")
    return sizes


def config_from_args(args: argparse.Namespace) -> SweepConfig:
    if args.phase == "decode":
        query_length = 1 if args.query_length is None else args.query_length
        context_length = 4096 if args.context_length is None else args.context_length
    else:
        query_length = 2048 if args.query_length is None else args.query_length
        context_length = 0 if args.context_length is None else args.context_length
    return SweepConfig(
        model_id=args.model_id,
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
        "tp": "tp_size", "pp": "pp_size", "dp": "dp_size", "ep": "ep_size",
        "dcp": "dcp_size", "devices": "num_devices", "mtp": "num_mtp_tokens",
        "accept": "acceptance_length",
        "tp-size": "tp_size", "pp-size": "pp_size", "dp-size": "dp_size",
        "ep-size": "ep_size", "dcp-size": "dcp_size", "num-devices": "num_devices",
        "num-mtp-tokens": "num_mtp_tokens", "acceptance-length": "acceptance_length",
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
        "num_devices", "tp_size", "pp_size", "dp_size", "ep_size", "dcp_size",
        "num_mtp_tokens", "acceptance_length",
    }
    unknown = sorted(set(normalized) - allowed)
    if unknown:
        raise argparse.ArgumentTypeError(f"unknown strategy fields: {', '.join(unknown)}")
    converted = {
        key: (float(value) if key == "acceptance_length" else int(value))
        for key, value in normalized.items()
    }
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
        strategies.extend(_load_strategy_file(args.strategy_file))
    names = [item.name for item in strategies]
    if len(names) != len(set(names)):
        raise argparse.ArgumentTypeError("strategy names must be unique")
    return strategies


def _validated_html_path(output: str) -> Path:
    html_path = Path(output)
    if html_path.suffix.lower() != ".html":
        raise ValueError(f"HTML report path must end with .html: {output}")
    return html_path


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


def main(argv: list[str] | None = None, *, command_name: str = "latency-trend") -> int:
    parser = build_parser(command_name=command_name)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    try:
        _validated_html_path(args.output)
        strategies = strategies_from_args(args)
        batch_sizes = _batch_sizes_from_args(args)
    except (ValueError, argparse.ArgumentTypeError) as exc:
        parser.error(str(exc))
    devices = list(dict.fromkeys(args.device or ["TEST_DEVICE"]))
    if len(devices) > 1 and not strategies:
        parser.error("Multiple devices require --strategy or --strategy-file")
    args.num_queries = batch_sizes
    if strategies:
        command_argv = list(argv) if argv is not None else sys.argv[1:]
        command = _format_command(["msmodeling", "inference", command_name, *command_argv])
        options = dict(
            model_id=args.model_id,
            batch_sizes=batch_sizes,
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
        try:
            html_path, json_path = write_strategy_report(report, args.output)
        except ValueError as exc:
            parser.error(str(exc))
        print(f"Wrote {html_path}")
        print(f"Wrote {json_path}")
        return 0
    report = run_sweep(config_from_args(args))
    try:
        html_path, json_path = write_report(report, args.output)
    except ValueError as exc:
        parser.error(str(exc))
    print(f"Wrote {html_path}")
    print(f"Wrote {json_path}")
    print(report_payload(report)["network_summary"])
    return 0
