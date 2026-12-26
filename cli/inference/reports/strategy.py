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

"""Render fixed-strategy Batch/TTFT and Batch/ITL comparison reports."""

from __future__ import annotations

import html
import json
import shlex
from dataclasses import asdict
from typing import Optional, Sequence

from cli.inference.reports.sweep import StrategyLatencyPoint, StrategyLatencyReport


COLORS = ("#111827", "#0f6e8c", "#c47b2b", "#1d7a46", "#6d5bd0", "#9f2d2d", "#3f7cac", "#7a4e8a")


def strategy_payload(report: StrategyLatencyReport) -> dict:
    return {
        "model_id": report.model_id,
        "device": report.device,
        "input_length": report.input_length,
        "batch_scope": "global",
        "batch_sizes": list(report.batch_sizes),
        "performance_model": report.performance_model,
        "quantize_linear": report.quantize_linear,
        "ttft_sla_ms": report.ttft_sla_ms,
        "itl_sla_ms": report.itl_sla_ms,
        "command": report.command,
        "metrics": list(report.metrics),
        "strategies": [asdict(strategy) for strategy in report.strategies],
        "points": [
            {
                **asdict(point),
                "ttft_ms": None if point.ttft_s is None else point.ttft_s * 1e3,
                "itl_ms": None if point.itl_s is None else point.itl_s * 1e3,
            }
            for point in report.points
        ],
    }


def comparison_payload(reports: Sequence[StrategyLatencyReport]) -> dict:
    """Keep native per-device data and derive display rows without recalculating latency."""
    first = reports[0]
    points = []
    for report in reports:
        for item in report.points:
            for metric in report.metrics:
                prefill = metric == "ttft"
                seconds = item.ttft_s if prefill else item.itl_s
                points.append(
                    {
                        "device": report.device,
                        "strategy": item.strategy_name,
                        "batch": item.batch_size,
                        "rank_batch": item.batch_per_dp_rank,
                        "phase": "prefill" if prefill else "decode",
                        "latency": None if seconds is None else seconds * 1000,
                        "memory": item.prefill_memory_available_gb if prefill else item.decode_memory_available_gb,
                        "oom": item.prefill_oom if prefill else item.decode_oom,
                        "error": item.error if seconds is None else None,
                        "step": None if prefill or item.decode_step_s is None else item.decode_step_s * 1000,
                        "tokens": None if prefill else item.average_tokens_per_step,
                    }
                )
    return {
        "kind": "strategy",
        "model": first.model_id,
        "devices": [r.device for r in reports],
        "command": first.command,
        "reports": [strategy_payload(r) for r in reports],
        "points": points,
        "limits": {"ttft": first.ttft_sla_ms, "itl": first.itl_sla_ms},
    }


def _point_map(report: StrategyLatencyReport, strategy_name: str) -> dict[int, StrategyLatencyPoint]:
    return {point.batch_size: point for point in report.points if point.strategy_name == strategy_name}


def _trend_svg(report: StrategyLatencyReport, metric: str, title: str) -> str:
    width, height = 980, 370
    pad_l, pad_r, pad_t, pad_b = 62, 150, 28, 42
    plot_w, plot_h = width - pad_l - pad_r, height - pad_t - pad_b
    batches = list(report.batch_sizes)
    values = []
    for point in report.points:
        value = getattr(point, metric)
        if value is not None:
            values.append(value * 1e3)
    sla_ms = report.ttft_sla_ms if metric == "ttft_s" else report.itl_sla_ms
    domain_max = max(values + ([sla_ms] if sla_ms is not None else []), default=1.0)
    y_max = domain_max * 1.12 if domain_max > 0 else 1.0

    def x_at(index: int) -> float:
        return pad_l + plot_w / 2 if len(batches) == 1 else pad_l + plot_w * index / (len(batches) - 1)

    def y_at(value: float) -> float:
        return pad_t + plot_h * (1 - value / y_max)

    parts: list[str] = []
    if sla_ms is not None:
        sla_y = y_at(sla_ms)
        parts.append(
            f"<rect class='sla-timeout-region' x='{pad_l}' y='{pad_t}' width='{plot_w}' "
            f"height='{max(sla_y - pad_t, 0):.1f}' fill='#b42318' fill-opacity='0.075'/>"
            f"<line class='sla-line' x1='{pad_l}' y1='{sla_y:.1f}' x2='{width - pad_r}' y2='{sla_y:.1f}' "
            "stroke='#b42318' stroke-width='1.5' stroke-dasharray='6 4'/>"
            f"<text x='{width - pad_r - 4}' y='{sla_y - 6:.1f}' text-anchor='end' class='sla-label'>SLA {sla_ms:g} ms</text>"
        )
    for step in range(5):
        value = y_max * step / 4
        y = y_at(value)
        parts.append(
            f"<line x1='{pad_l}' y1='{y:.1f}' x2='{width - pad_r}' y2='{y:.1f}' stroke='#e5e7eb'/>"
            f"<text x='{pad_l - 8}' y='{y + 4:.1f}' text-anchor='end' class='tick'>{value:.3g}</text>"
        )
    for index, batch in enumerate(batches):
        parts.append(f"<text x='{x_at(index):.1f}' y='{height - 14}' text-anchor='middle' class='tick'>{batch}</text>")

    for series_index, strategy in enumerate(report.strategies):
        color = COLORS[series_index % len(COLORS)]
        by_batch = _point_map(report, strategy.name)
        coords: list[str] = []
        marks: list[str] = []
        last: Optional[tuple[float, float]] = None
        for index, batch in enumerate(batches):
            point = by_batch.get(batch)
            raw = None if point is None else getattr(point, metric)
            if raw is None:
                continue
            value = raw * 1e3
            x, y = x_at(index), y_at(value)
            coords.append(f"{x:.1f},{y:.1f}")
            last = (x, y)
            oom = point.prefill_oom if metric == "ttft_s" else point.decode_oom
            memory = point.prefill_memory_available_gb if metric == "ttft_s" else point.decode_memory_available_gb
            memory_text = "—" if memory is None else f"{memory:.2f} GB"
            tip = (
                f"{strategy.name} · global batch {batch} · per-DP batch {point.batch_per_dp_rank} · "
                f"{title} {value:.3f} ms · 可用显存 {memory_text}" + (" · OOM" if oom else "")
            )
            if metric == "itl_s" and point.decode_step_s is not None and point.average_tokens_per_step > 1:
                tip += (
                    f" · Decode+MTP step {point.decode_step_s * 1e3:.3f} ms"
                    f" · 平均 {point.average_tokens_per_step:.2f} token/step"
                )
            if sla_ms is not None and value > sla_ms:
                tip += " · 超过 SLA"
            marks.append(
                f"<g class='metric-point' tabindex='0' data-tip='{html.escape(tip, quote=True)}'>"
                f"<circle cx='{x:.1f}' cy='{y:.1f}' r='8' fill='transparent'/>"
                f"<circle cx='{x:.1f}' cy='{y:.1f}' r='4.5' fill='{'#b42318' if oom else color}' stroke='#fff'/><title>{html.escape(tip)}</title></g>"
            )
        polyline = ""
        if len(coords) >= 2:
            polyline = f"<polyline fill='none' stroke='{color}' stroke-width='2.2' points='{' '.join(coords)}'/>"
        elif len(coords) == 1:
            polyline = ""
        label = ""
        if last is not None:
            label = f"<text x='{last[0] + 7:.1f}' y='{last[1] + 4:.1f}' fill='{color}' class='series-label'>{html.escape(strategy.name)}</text>"
        parts.append(
            f"<g class='strategy-series' data-strategy='{html.escape(strategy.name, quote=True)}'>"
            + polyline
            + "".join(marks)
            + label
            + "</g>"
        )
    return (
        f"<svg viewBox='0 0 {width} {height}' role='img' aria-label='{html.escape(title)} trend'>"
        + "".join(parts)
        + f"<text x='{pad_l}' y='16' class='axis'>{html.escape(title)} (ms)</text>"
        + f"<text x='{pad_l + plot_w / 2:.1f}' y='{height - 1}' text-anchor='middle' class='axis'>Global Batch size</text>"
        + "</svg>"
    )


def _strategy_filters(report: StrategyLatencyReport) -> str:
    rows = ["<button class='strategy-filter on' data-strategy='*'>全部策略</button>"]
    for index, strategy in enumerate(report.strategies):
        color = COLORS[index % len(COLORS)]
        detail = f"TP={strategy.tp_size} · PP={strategy.pp_size} · DP={strategy.dp_size} · EP={strategy.ep_size} · DCP={strategy.dcp_size}"
        if strategy.num_mtp_tokens:
            accept = 5.0 if strategy.acceptance_length is None else strategy.acceptance_length
            detail += f" · MTP={strategy.num_mtp_tokens} · accept={min(accept, strategy.num_mtp_tokens):g}"
        rows.append(
            f"<button class='strategy-filter' data-strategy='{html.escape(strategy.name, quote=True)}'>"
            f"<i style='background:{color}'></i><span><b>{html.escape(strategy.name)}</b><small>{detail}</small></span></button>"
        )
    return "<aside class='strategy-filters'><h3>切分策略</h3>" + "".join(rows) + "</aside>"


def _table(report: StrategyLatencyReport) -> str:
    rows = []
    specs = {item.name: item for item in report.strategies}
    show_mtp_details = any(item.num_mtp_tokens for item in report.strategies) or any(
        abs(point.average_tokens_per_step - 1.0) > 1e-9 for point in report.points
    )
    for point in report.points:
        strategy = specs[point.strategy_name]
        ttft = "—" if point.ttft_s is None else f"{point.ttft_s * 1e3:.3f}"
        itl = "—" if point.itl_s is None else f"{point.itl_s * 1e3:.3f}"
        step = "—" if point.decode_step_s is None else f"{point.decode_step_s * 1e3:.3f}"
        states = []
        if point.prefill_oom or point.decode_oom:
            states.append("OOM")
        if report.ttft_sla_ms is not None and point.ttft_s is not None and point.ttft_s * 1e3 > report.ttft_sla_ms:
            states.append("TTFT 超时")
        if report.itl_sla_ms is not None and point.itl_s is not None and point.itl_s * 1e3 > report.itl_sla_ms:
            states.append("ITL 超时")
        status = point.error or " / ".join(states) or "正常"
        mtp_cells = f"<td>{step}</td><td>{point.average_tokens_per_step:.2f}</td>" if show_mtp_details else ""
        rows.append(
            f"<tr class='strategy-row' data-strategy='{html.escape(point.strategy_name, quote=True)}'>"
            f"<td>{html.escape(point.strategy_name)}</td><td>{strategy.tp_size}/{strategy.pp_size}/{strategy.dp_size}</td>"
            f"<td>{point.batch_size}</td><td>{point.batch_per_dp_rank or '—'}</td><td>{ttft}</td><td>{itl}</td>"
            f"{mtp_cells}"
            f"<td class='{'bad' if status != '正常' else ''}'>{html.escape(status)}</td></tr>"
        )

    def header(label: str, description: str) -> str:
        return (
            f"<th><abbr title='{html.escape(description, quote=True)}' "
            f"style='text-decoration:underline dotted;text-underline-offset:3px;cursor:default'>"
            f"{html.escape(label)}</abbr></th>"
        )

    mtp_headers = (
        header("Decode step ms", "一次 Decode/MTP 执行步骤的总时间。")
        + header("Token/step", "一次 Decode/MTP 步骤平均产出的 Token 数。")
        if show_mtp_details
        else ""
    )
    return (
        "<div class='table-wrap'><table><thead><tr>"
        + header("策略", "本行采用的并行切分方案；名称通常由 TP、PP、DP、EP 等组成。")
        + header("TP/PP/DP", "依次表示张量并行、流水线并行和数据并行的数量。")
        + header("Global Batch", "整个集群一次处理的请求数，也是趋势图的横轴。")
        + header("Per-DP Batch", "每个数据并行副本实际处理的 Batch，即 Global Batch ÷ DP。")
        + header("TTFT ms", "Prefill 阶段从请求开始到首个 Token 就绪的模型执行时间。")
        + header("ITL ms/token", "Decode 阶段平均生成一个 Token 的模型执行时间；MTP 会按平均产出折算。")
        + mtp_headers
        + header("状态", "显示正常、OOM、SLA 超时或执行错误。")
        + "</tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table></div>"
    )


def _base_text_generate_commands(report: StrategyLatencyReport) -> str:
    commands = []
    for strategy in report.strategies:
        batches = [str(batch // strategy.dp_size) for batch in report.batch_sizes if batch % strategy.dp_size == 0]
        common = [
            "--num-queries",
            *batches,
            "--device",
            report.device,
            "--num-devices",
            str(strategy.num_devices),
            "--tp-size",
            str(strategy.tp_size),
            "--pp-size",
            str(strategy.pp_size),
            "--dp-size",
            str(strategy.dp_size),
            "--ep-size",
            str(strategy.ep_size),
            "--dcp-size",
            str(strategy.dcp_size),
        ]
        if "ttft" in report.metrics:
            args = [
                "msmodeling",
                "inference",
                "text-generate",
                report.model_id,
                *common,
                "--query-length",
                str(report.input_length),
                "--prefill",
                "--html-file",
                f"{strategy.name.lower()}-prefill.html",
            ]
            commands.append((f"{strategy.name} · Prefill / TTFT", shlex.join(args)))
        if "itl" in report.metrics:
            args = [
                "msmodeling",
                "inference",
                "text-generate",
                report.model_id,
                *common,
                "--query-length",
                "1",
                "--context-length",
                str(report.input_length),
                "--decode",
            ]
            if strategy.num_mtp_tokens:
                args.extend(["--speculative-method", "mtp", "--num-speculative-tokens", str(strategy.num_mtp_tokens)])
            args.extend(["--html-file", f"{strategy.name.lower()}-decode.html"])
            commands.append((f"{strategy.name} · Decode / ITL", shlex.join(args)))
    if not commands:
        return ""
    content = "".join(f"<h4>{html.escape(label)}</h4><pre>{html.escape(command)}</pre>" for label, command in commands)
    return (
        "<details class='base-commands'><summary>查看底层 text-generate 等价命令</summary>"
        "<p>多策略命令只负责组织扫描；每个数据点仍复用 text-generate 仿真链路。DP 时 --num-queries 为每个 DP rank 的 batch。</p>"
        + content
        + "</details>"
    )


def render_strategy_html(report: StrategyLatencyReport, *, download_name: str = "strategy-latency.html") -> str:
    payload = json.dumps(strategy_payload(report), ensure_ascii=False).replace("<", "\\u003c")
    command_block = ""
    if report.command.strip():
        command_block = (
            "<section class='command-block'><div><b>生成命令</b>"
            "<button type='button' id='copy-command'>复制命令</button></div>"
            f"<pre id='command-text'>{html.escape(report.command.strip())}</pre></section>"
        )
    metrics = [metric for metric in report.metrics if metric in {"ttft", "itl"}]
    metric_tabs = ""
    if len(metrics) > 1:
        labels = {"ttft": "TTFT · Prefill", "itl": "ITL · Decode/MTP"}
        metric_tabs = (
            "<div class='metric-tabs'>"
            + "".join(
                f"<button class='metric-tab{' on' if index == 0 else ''}' data-metric='{metric}'>{labels[metric]}</button>"
                for index, metric in enumerate(metrics)
            )
            + "</div>"
        )
    panels = []
    for index, metric in enumerate(metrics):
        if metric == "ttft":
            title, note, field = "Batch size – TTFT", "Prefill 模型侧首 Token 前执行时间。", "ttft_s"
        else:
            title, note, field = (
                "Batch size – ITL",
                "Decode 与 MTP 完整 step 按平均产出 Token 数折算的单 Token 时延。",
                "itl_s",
            )
        panels.append(
            f"<section class='chart metric-panel' data-metric='{metric}'{' hidden' if index else ''}>"
            f"<h2>{title}</h2><p>{note}</p>{_trend_svg(report, field, metric.upper())}</section>"
        )
    chart_content = metric_tabs + "".join(panels)
    base_commands = _base_text_generate_commands(report)
    return f"""<!doctype html><html lang='zh-CN'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>
<title>{html.escape(report.model_id)} 策略时延趋势</title><style>
*{{box-sizing:border-box}}body{{margin:0;background:#f4f5f7;color:#1f2430;font:14px/1.5 ui-sans-serif,system-ui,"Segoe UI","PingFang SC","Noto Sans SC",sans-serif}}header,main{{max-width:1360px;margin:14px auto;padding:18px;background:#fff;border:1px solid #e1e5eb;border-radius:14px}}h1{{margin:0;font-size:22px}}.meta{{color:#6b7280;margin:5px 0 0}}.toolbar{{display:flex;justify-content:space-between;align-items:center;gap:10px}}button{{cursor:pointer;border:1px solid #d5dae3;background:#fff;border-radius:7px;padding:6px 10px;white-space:nowrap;font:13px/1.3 ui-sans-serif,system-ui,sans-serif}}.command-block,.base-commands{{margin-bottom:12px;padding:10px;border:1px solid #e1e5eb;border-radius:10px;background:#f8f9fb}}.command-block>div{{display:flex;align-items:center;justify-content:space-between;gap:8px}}.command-block pre,.base-commands pre{{margin:7px 0 0;overflow:auto;white-space:pre-wrap;overflow-wrap:anywhere;color:#374151;font:12px/1.55 ui-monospace,SFMono-Regular,Menlo,Consolas,monospace}}.base-commands summary{{cursor:pointer;font-weight:650}}.base-commands h4{{margin:10px 0 0}}.base-commands p{{color:#6b7280;font-size:12px}}.readout{{margin:12px 0 0;padding:8px 10px;background:#f6f7f9;border-radius:8px;color:#4b5563}}.layout{{display:grid;grid-template-columns:minmax(0,1fr) 270px;gap:12px;margin-top:14px}}.charts{{display:grid;gap:10px}}.metric-tabs{{display:flex;gap:5px}}.metric-tab.on{{background:#111827;color:#fff}}.chart{{border:1px solid #e1e5eb;border-radius:12px;padding:10px}}.chart h2{{font-size:16px;margin:0 0 2px}}.chart p{{margin:0;color:#6b7280;font-size:12px}}[hidden]{{display:none!important}}svg{{display:block;width:100%;height:auto;margin-top:6px}}.tick,.axis{{fill:#6b7280;font:11px/1 ui-sans-serif,system-ui,sans-serif}}.sla-label{{fill:#b42318;font:600 10px/1 ui-sans-serif,system-ui,sans-serif}}.series-label{{font:600 10px/1 ui-sans-serif,system-ui,sans-serif;paint-order:stroke;stroke:#fff;stroke-width:4px}}.metric-point{{cursor:pointer}}.metric-point:focus circle:last-of-type{{stroke:#111827;stroke-width:2.5}}.strategy-filters{{border:1px solid #e1e5eb;background:#f8f9fb;border-radius:12px;padding:10px;max-height:780px;overflow:auto}}.strategy-filters h3{{margin:0 0 8px}}.strategy-filter{{display:flex;width:100%;align-items:center;gap:8px;text-align:left;border:0;background:transparent}}.strategy-filter.on{{background:#e5e7eb}}.strategy-filter i{{width:10px;height:10px;border-radius:50%;flex:none}}.strategy-filter span{{min-width:0}}.strategy-filter b,.strategy-filter small{{display:block}}.strategy-filter small{{color:#6b7280}}.table-wrap{{overflow:auto;margin-top:16px}}table{{width:100%;border-collapse:collapse;background:#fff;font-size:13px}}th,td{{padding:8px 10px;border-bottom:1px solid #eef0f4;text-align:right;font-variant-numeric:tabular-nums}}th{{font-size:12px;color:#6b7280;font-weight:650}}th:first-child,td:first-child{{text-align:left}}.bad{{color:#b42318}}@media(max-width:900px){{body>*{{max-width:calc(100% - 16px)}}.layout{{grid-template-columns:1fr}}.strategy-filters{{max-height:300px}}}}
</style></head><body><header><div class='toolbar'><div><h1>{html.escape(report.model_id)} · 多切分策略时延趋势</h1><p class='meta'>Input length {report.input_length} · Global Batch · {html.escape(report.device)} · {html.escape(report.performance_model)}</p></div><button id='download' data-name='{html.escape(download_name, quote=True)}'>下载 HTML</button></div><p class='readout' id='readout'>点击圆点查看策略、Batch、时延和显存。</p></header><main>{command_block}{base_commands}<div class='layout'><div class='charts'>{chart_content}</div>{_strategy_filters(report)}</div>{_table(report)}</main><script>
const filters=[...document.querySelectorAll('.strategy-filter')];function selectStrategy(name){{document.querySelectorAll('.strategy-series,.strategy-row').forEach(el=>el.toggleAttribute('hidden',name!=='*'&&el.dataset.strategy!==name));filters.forEach(btn=>btn.classList.toggle('on',btn.dataset.strategy===name));}}filters.forEach(btn=>btn.addEventListener('click',()=>selectStrategy(btn.dataset.strategy)));document.querySelectorAll('.metric-tab').forEach(btn=>btn.addEventListener('click',()=>{{document.querySelectorAll('.metric-panel').forEach(panel=>panel.toggleAttribute('hidden',panel.dataset.metric!==btn.dataset.metric));document.querySelectorAll('.metric-tab').forEach(item=>item.classList.toggle('on',item===btn));}}));document.querySelectorAll('.metric-point').forEach(point=>{{const show=()=>document.getElementById('readout').textContent=point.dataset.tip;point.addEventListener('click',show);point.addEventListener('keydown',e=>{{if(e.key==='Enter'||e.key===' ')show();}});}});const copy=document.getElementById('copy-command');if(copy)copy.addEventListener('click',()=>{{const text=document.getElementById('command-text').textContent;navigator.clipboard?.writeText(text).then(()=>copy.textContent='已复制');}});document.getElementById('download').addEventListener('click',e=>{{const blob=new Blob(['<!doctype html>'+document.documentElement.outerHTML],{{type:'text/html;charset=utf-8'}});const a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download=e.currentTarget.dataset.name;a.click();URL.revokeObjectURL(a.href);}});
</script><script type='application/json' id='report-data'>{payload}</script></body></html>"""
