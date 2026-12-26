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
from typing import Sequence

from cli.inference.reports.frontier import FRONTIER_PANEL, FRONTIER_SCRIPT, FRONTIER_STYLE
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
    batches = list(report.batch_sizes)
    sla_ms = report.ttft_sla_ms if metric == "ttft_s" else report.itl_sla_ms
    parts = ["<g class='metric-grid'></g>"]
    if sla_ms is not None:
        parts.append(
            "<g class='sla-overlay' hidden>"
            "<rect class='sla-timeout-region' fill='#b42318' fill-opacity='0.075'/>"
            "<line class='sla-line' stroke='#b42318' stroke-dasharray='6 4'/>"
            f"<text class='sla-label' text-anchor='end'>SLA {sla_ms:g} ms</text></g>"
        )
    for series_index, strategy in enumerate(report.strategies):
        color = COLORS[series_index % len(COLORS)]
        by_batch = _point_map(report, strategy.name)
        marks: list[str] = []
        for index, batch in enumerate(batches):
            point = by_batch.get(batch)
            raw = None if point is None else getattr(point, metric)
            if raw is None:
                continue
            value = raw * 1e3
            oom = point.prefill_oom if metric == "ttft_s" else point.decode_oom
            memory = point.prefill_memory_available_gb if metric == "ttft_s" else point.decode_memory_available_gb
            memory_text = "—" if memory is None else f"{memory:.2f} GB"
            tip = (
                f"{strategy.name} · Global Batch {batch} · "
                + (f"Per-DP Batch {point.batch_per_dp_rank} · " if strategy.dp_size > 1 else "")
                + f"{title} {value:.3f} ms · 可用显存 {memory_text}"
                + (" · OOM" if oom else "")
            )
            if metric == "itl_s" and point.decode_step_s is not None and point.average_tokens_per_step > 1:
                tip += (
                    f" · Decode+MTP step {point.decode_step_s * 1e3:.3f} ms"
                    f" · 平均 {point.average_tokens_per_step:.2f} token/step"
                )
            if sla_ms is not None and value > sla_ms:
                tip += " · 超过 SLA"
            marks.append(
                f"<g class='metric-point' tabindex='0' role='button' data-index='{index}' data-ms='{value}' "
                f"data-tip='{html.escape(tip, quote=True)}' aria-label='{html.escape(tip, quote=True)}'>"
                "<circle r='8' fill='transparent'/>"
                f"<circle r='4.6' fill='{'#b42318' if oom else color}' stroke='#fff' stroke-width='1.4'/>"
                f"<title>{html.escape(tip)}</title></g>"
            )
        parts.append(
            f"<g class='strategy-series' data-strategy='{html.escape(strategy.name, quote=True)}' data-color='{color}'>"
            f"<path fill='none' stroke='{color}' stroke-width='2.3' stroke-linejoin='round'/>" + "".join(marks) + "</g>"
        )
    return (
        f"<svg role='group' aria-label='{html.escape(title)} trend' data-sla='{sla_ms or 0}'>"
        + "".join(parts)
        + "<g class='metric-tags'></g></svg>"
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


def _metric_value(seconds: float | None, oom: bool, limit: float | None, name: str) -> str:
    ms = None if seconds is None else seconds * 1e3
    value = "—" if ms is None else f"{ms:.3f}"
    issues = ["OOM"] if oom else []
    if limit is not None and ms is not None and ms > limit:
        issues.append(f"{name} 超时")
    return value + (f"<small class='bad'>{' · '.join(issues)}</small>" if issues else "")


def _table(report: StrategyLatencyReport) -> str:
    """One row per global batch. Keep each strategy's settings in its column header."""
    groups, headings = [], []
    cells = {batch: [] for batch in report.batch_sizes}
    for index, spec in enumerate(report.strategies):
        name = html.escape(spec.name, quote=True)
        attr = f"data-strategy='{name}'"
        detail = f"TP={spec.tp_size} · PP={spec.pp_size} · DP={spec.dp_size} · EP={spec.ep_size} · DCP={spec.dcp_size}"
        by_batch = _point_map(report, spec.name)
        mtp = "itl" in report.metrics and (
            spec.num_mtp_tokens or any(abs(p.average_tokens_per_step - 1.0) > 1e-9 for p in by_batch.values())
        )
        columns = []
        if spec.dp_size > 1:
            columns.append(("Per-DP Batch", "每个数据并行副本的请求数，等于 Global Batch ÷ DP。"))
        if "ttft" in report.metrics:
            columns.append(("TTFT", "Prefill 阶段从请求开始到首个 Token 就绪的模型执行时间（ms）。"))
        if "itl" in report.metrics:
            columns.append(("ITL", "Decode 平均生成一个 Token 的时间（ms/token），已计入 MTP 产出。"))
        if mtp:
            columns.extend([("Decode step ms", "一次 Decode/MTP 执行步骤的总时间。"), ("Token/step", "每步平均产出。")])
        color = COLORS[index % len(COLORS)]
        groups.append(
            f"<th {attr} scope='colgroup' colspan='{len(columns)}' title='{detail}'>"
            f"<i style='background:{color}'></i>{name}</th>"
        )
        for c, (label, help_text) in enumerate(columns):
            border = " class='group-start'" if c == 0 else ""
            headings.append(f"<th {attr}{border} scope='col' title='{help_text}'>{label}</th>")
        for batch, row in cells.items():
            point = by_batch.get(batch)
            if point is None or (point.error and point.ttft_s is None and point.itl_s is None):
                error = html.escape(point.error) if point and point.error else "—"
                row.append(f"<td {attr} class='group-start bad' colspan='{len(columns)}'>{error}</td>")
                continue
            values = []
            if spec.dp_size > 1:
                values.append(str(point.batch_per_dp_rank or "—"))
            if "ttft" in report.metrics:
                values.append(_metric_value(point.ttft_s, point.prefill_oom, report.ttft_sla_ms, "TTFT"))
            if "itl" in report.metrics:
                values.append(_metric_value(point.itl_s, point.decode_oom, report.itl_sla_ms, "ITL"))
            if mtp:
                step = "—" if point.decode_step_s is None else f"{point.decode_step_s * 1e3:.3f}"
                values.extend([step, f"{point.average_tokens_per_step:.2f}"])
            if point.error:
                values[0] += f"<small class='bad'>{html.escape(point.error)}</small>"
            for c, value in enumerate(values):
                border = " class='group-start'" if c == 0 else ""
                row.append(f"<td {attr}{border}>{value}</td>")
    rows = "".join(f"<tr><th scope='row'>{batch}</th>{''.join(row)}</tr>" for batch, row in cells.items())
    units = []
    if "ttft" in report.metrics:
        units.append("TTFT 首 Token 时延（ms）")
    if "itl" in report.metrics:
        units.append("ITL 生成间隔（ms/token）")
    expanded = " open" if len(cells) <= 8 and len(report.points) <= 24 else ""
    return (
        f"<details class='strategy-details'{expanded}>"
        "<summary><b>各策略时延对比</b>"
        f"<span>{len(cells)} 个 Batch · <span id='matrix-count'>{len(groups)}</span> 种策略</span>"
        "<strong class='expand'>展开明细</strong><strong class='collapse'>收起明细</strong></summary>"
        f"<div class='matrix-units'>{' · '.join(units)}</div>"
        "<div class='table-wrap'><table class='strategy-matrix' aria-label='各策略时延对比'><thead><tr>"
        "<th scope='col' rowspan='2' title='所有数据并行副本合计的请求数'>Global Batch</th>"
        + "".join(groups)
        + "</tr><tr>"
        + "".join(headings)
        + "</tr></thead><tbody>"
        + rows
        + "</tbody></table></div></details>"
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


_CHART_STYLE = """
.strategy-details{border:1px solid #e1e7ee;border-radius:10px;overflow:hidden;margin-top:12px}
.strategy-details summary{display:flex;align-items:center;gap:8px 14px;flex-wrap:wrap;background:#f7f9fb;
padding:12px 14px;cursor:pointer;list-style:none}
.strategy-details summary::-webkit-details-marker{display:none}
.strategy-details summary>span,.matrix-units{color:#59667a;font-size:12px}
.strategy-details summary strong{margin-left:auto;color:#116777;font-weight:600;font-size:13px}
.strategy-details[open] .expand,.strategy-details:not([open]) .collapse{display:none}
.strategy-details .expand:after{content:" ﹀"}
.strategy-details .collapse:after{content:" ︿"}
.matrix-units{padding:8px 14px}
.strategy-details .table-wrap{max-height:460px;margin:0}
.strategy-matrix{border-collapse:separate;border-spacing:0}
.strategy-matrix thead{position:sticky;top:0;z-index:2}
.strategy-matrix th{background:#f7f9fb;text-align:right;white-space:nowrap}
.strategy-matrix th[scope=colgroup],.strategy-matrix .group-start{border-left:1px solid #e3e9ef}
.strategy-matrix th[scope=colgroup]{color:#182a40;text-align:center;font-size:13px}
.strategy-matrix th i{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:6px}
.strategy-matrix th[rowspan],.strategy-matrix th[scope=row]{position:sticky;left:0;z-index:1;text-align:left;color:#23314a}
.strategy-matrix th[scope=row]{background:#fff}
.strategy-matrix tbody tr:hover>*{background:#f1f8fa}
.strategy-matrix td{min-width:72px}
.strategy-matrix small{display:block;overflow-wrap:anywhere}
.strategy-matrix td.bad{max-width:250px;overflow-wrap:anywhere}

.layout{display:grid;grid-template-columns:minmax(0,1fr) 258px;gap:16px;align-items:start;margin-top:12px}
.charts{min-width:0}
.metric-bar,.metric-tabs,.metric-sla{display:flex;align-items:center;flex-wrap:wrap;gap:8px}
.metric-bar{gap:12px 18px;margin:14px 0 10px}
.metric-bar .metric-sla{margin-left:auto}
.metric-x,.e2e-output{display:flex;align-items:center;gap:7px;color:#4b5563;font-size:13px;max-width:100%}
.metric-x select,.e2e-output input{font:inherit;border:1px solid #dce2ea;border-radius:7px;
padding:6px 9px;min-width:0;background:white;color:#172337}
.e2e-output input{width:96px}
.e2e-output input[aria-invalid=true]{outline:1px solid #b42318}
#frontier .pf-tools label{max-width:100%}
#frontier .pf-tools select{min-width:0;max-width:100%}
@media(max-width:650px){.metric-bar .metric-sla{margin:0}.metric-x select{flex:1}}
.metric-sla{font-size:13px;color:#59667a;gap:14px}
.metric-sla label{display:flex;align-items:center;gap:6px;cursor:pointer}
.metric-sla input{width:15px;height:15px;accent-color:#066e71;margin:0}
.metric-tab.on{background:#172337;color:#fff}
.metric-panel h2{font-size:17px;font-weight:650;margin:0}
.metric-panel p{margin:6px 0 0;font-size:13px;color:#59667a}
[hidden]{display:none!important}
.metric-panel svg{display:block;width:100%;height:clamp(320px,29vw,420px);overflow:visible}
.tick,.axis{fill:#58677b;font:12px system-ui,sans-serif}
.sla-label{fill:#b42318;font:600 11px system-ui,sans-serif}
.metric-point{cursor:pointer}
.metric-point:hover circle:last-of-type,.metric-point:focus circle:last-of-type,
.metric-point.selected circle:last-of-type{stroke:#172337;stroke-width:2.5}
.metric-tags{pointer-events:none}
.metric-tags text{font:650 12px system-ui,sans-serif;fill:white}
.strategy-filters{border:1px solid #e3e9ef;background:#f7f9fb;border-radius:11px;padding:12px;max-height:435px;overflow:auto}
.strategy-filters h3{margin:0 0 8px;font-size:14px}
.strategy-filter{display:flex;width:100%;align-items:center;gap:8px;text-align:left;border:0;background:transparent;padding:8px 6px}
.strategy-filter.on,.strategy-filter:hover{background:#e5edf3}
.strategy-filter i{width:9px;height:9px;border-radius:50%;flex:none}
.strategy-filter span{min-width:0;white-space:normal;overflow-wrap:anywhere}
.strategy-filter b,.strategy-filter small{display:block}
.strategy-filter small{color:#627287;font-size:11px;margin-top:3px}
.readout{padding:10px 12px;border-radius:8px;background:#f3f8fa;min-height:40px;font-size:13px;color:#23495c}
@media(max-width:900px){.layout{grid-template-columns:minmax(0,1fr)}.strategy-filters{max-height:235px}}
"""

_INTERACTIVITY_SCRIPT = r"""
const originalReport='<!doctype html>'+document.documentElement.outerHTML;
// Reuse the paired phases of each strategy/batch. The recorded ITL already includes MTP.
const requestAxis = (() => {
 const report=JSON.parse(document.getElementById("report-data").textContent);
 const valid=v=>Number.isFinite(v)&&v>0;
 const paired=p=>p&&!p.prefill_oom&&valid(p.ttft_ms)&&!p.decode_oom&&valid(p.itl_ms);
 const enabled=report.metrics.includes("ttft")&&report.metrics.includes("itl")&&report.points.some(paired);
 const lengthInputs=[];
 const listeners=[];
 let length=1024;
 const label="E2E Normalized Interactivity";
 function rate(p){
  if(!length||!p||p.prefill_oom||!valid(p.ttft_ms))return null;
  if(length===1)return 1000/p.ttft_ms;
  if(!paired(p))return null;
  return 1000*length/(p.ttft_ms+(length-1)*p.itl_ms)
 }
 function bind(parent,redraw){
  const wrap=document.createElement("label"),field=document.createElement("input");
  wrap.className="e2e-output";
  field.id=parent.querySelector("select").id+"-length";
  field.title="设输出长度为 L，估算速度 = 1,000 × L ÷ [TTFT (ms) + (L − 1) × ITL (ms)]";
  field.type="number";field.min=1;field.step=1;field.value=length;
  wrap.append("假设输出 ",field," Token");
  parent.after(wrap);
  lengthInputs.push(field);listeners.push(redraw);
  field.oninput=()=>{
   const n=field.valueAsNumber;
   length=Number.isSafeInteger(n)&&n>0?n:null;
   for(const input of lengthInputs){
    if(input!==field)input.value=length??"";
    input.setAttribute("aria-invalid",length==null)
   }
   listeners.forEach(refresh=>refresh())
  };
  return wrap
 }
 const guide=()=>length?"端到端速度 = 输出 Token 数 ÷ 总用时（秒），含首 Token 等待时间。":"输出长度请填写正整数。";
 const reading=v=>"端到端速度 "+v.toLocaleString("en-US",{maximumFractionDigits:2})+" tok/s/用户";
 return {report,enabled,rate,bind,label,guide,reading}
})();
"""


_CHART_SCRIPT = r"""
(() => {
 const tabs=[...document.querySelectorAll(".metric-tab")];
 const filters=[...document.querySelectorAll(".strategy-filter")];
 const panels=[...document.querySelectorAll(".metric-panel")];
 const extent=document.getElementById("metric-extent");
 const readout=document.getElementById("readout");
 const {batch_sizes:batches,points:records}=requestAxis.report;
 const samples=new Map(records.map(p=>[JSON.stringify([p.strategy_name,p.batch_size]),p]));
 const xSelect=document.getElementById("metric-x");
 const e2e=()=>requestAxis.enabled&&xSelect.value==="e2e";
 const lengthField=requestAxis.enabled?requestAxis.bind(xSelect.parentElement,refresh):null;
 if(xSelect){xSelect.parentElement.hidden=!requestAxis.enabled;xSelect.onchange=refresh}
 for(const panel of panels)panel.dataset.note=panel.querySelector("p").textContent;
 function refresh(){
  pin(null);layout()
 }
 const fmt=v=>v.toLocaleString("en-US",{maximumSignificantDigits:4});
 const tick=v=>v>=1000?fmt(v/1000)+"k":fmt(v);
 const idle="点击圆点查看策略、Batch、时延和可用显存。";
 let pinned=null;
 function setAttrs(n,attrs){
  for(const [key,v] of Object.entries(attrs))n.setAttribute(key,v)
 }
 function mark(parent,tag,attrs,text){
  const n=document.createElementNS(parent.namespaceURI,tag);
  setAttrs(n,attrs);
  if(text!==undefined)n.textContent=text;
  parent.append(n);return n
 }
 function inspect(p){
  readout.textContent=p?.getAttribute("aria-label")||idle;
 }
 function pin(p){
  pinned?.classList.remove("selected");
  pinned=p;p?.classList.add("selected");inspect(p)
 }
 // Route labels in a separate column so lines cannot obscure the strategy names.
 function badges(layer,ends,right,top,bottom,width){
  const gap=25;
  if(ends.length*gap>bottom-top+gap)return;
  ends.sort((a,b)=>a.y-b.y);
  let next=top;
  ends.forEach(e=>{e.target=Math.max(next,e.y);next=e.target+gap});
  next=bottom;
  for(const e of ends.reverse()){
   const y=Math.min(next,e.target);next=y-gap;
   const label=mark(layer,"text",{x:right+19,y:y+4},e.name);
   const natural=label.getComputedTextLength();
   const length=Math.min(natural,width-14);
   if(length<natural){label.setAttribute("textLength",length);label.setAttribute("lengthAdjust","spacingAndGlyphs")}
   mark(layer,"path",{d:"M"+e.x+" "+e.y+" L"+(right+3)+" "+e.y+" L"+(right+12)+" "+y,
    stroke:e.color,fill:"none",opacity:.72,"stroke-dasharray":e2e()?"3 3":"none"});
   mark(layer,"rect",{x:right+12,y:y-10.5,width:length+14,height:21,rx:5,fill:e.color});
   layer.append(label)
  }
 }
 function layout(){
  const panel=panels.find(p=>!p.hidden);
  if(!panel)return;
  const svg=panel.querySelector("svg"),w=svg.clientWidth,h=svg.clientHeight;
  if(!w||!h)return;
  svg.setAttribute("viewBox","0 0 "+w+" "+h);
  const groups=[...svg.querySelectorAll(".strategy-series:not([hidden])")];
  const useRate=e2e(),metric=panel.dataset.metric.toUpperCase();
  if(lengthField)lengthField.hidden=!useRate;
  panel.querySelector("h2").textContent=(useRate?"端到端生成速度":"Batch size")+" – "+metric;
  panel.querySelector("p").textContent=useRate?
   requestAxis.guide()+(metric==="TTFT"?"纵轴为首 Token 时延（ms）。":"纵轴为平均生成间隔（ms/token）。"):panel.dataset.note;
  const coords=new Map();
  for(const group of groups){
   for(const p of group.querySelectorAll(".metric-point")){
    const i=Number(p.dataset.index);
    const sample=samples.get(JSON.stringify([group.dataset.strategy,batches[i]]));
    const v=useRate?requestAxis.rate(sample):i;
    const missing=!Number.isFinite(v)||(useRate&&metric==="ITL"&&sample.decode_oom);
    p.toggleAttribute("hidden",missing);
    if(missing)continue;
    const tip=p.dataset.tip+(useRate?" · "+requestAxis.reading(v):"");
    p.setAttribute("aria-label",tip);
    p.querySelector("title").textContent=tip;
    coords.set(p,v)
   }
  }
  const points=[...coords.keys()];
  const sla=Number(svg.dataset.sla);
  const cap=document.querySelector(".metric-sla");
  cap.hidden=!(sla>0);
  cap.querySelector("span").textContent="SLA ≤ "+fmt(sla)+" ms";
  const peak=points.reduce((v,p)=>Math.max(v,+p.dataset.ms),0);
  const high=Math.max(peak,extent.checked?sla:0)||1;
  const base=10**Math.floor(Math.log10(high/5))/2;
  const ceiling=Math.ceil(high*1.08/(5*base))*base*5;
  const left=w<500?48:66,tagWidth=Math.min(116,w*.22),right=w-tagWidth-16,top=35,bottom=h-50;
  const lo=useRate&&points.length?points.reduce((a,p)=>Math.min(a,coords.get(p)),Infinity):0;
  const hi=useRate?points.reduce((a,p)=>Math.max(a,coords.get(p)),0):batches.length-1;
  const pad=useRate?(hi-lo)*.04||hi*.05:0;
  const origin=Math.max(0,lo-pad),span=hi+pad-origin;
  const x=v=>left+(right-left)*(span?(v-origin)/span:0.5);
  const y=ms=>bottom-(bottom-top)*ms/ceiling;
  const grid=svg.querySelector(".metric-grid"),tags=svg.querySelector(".metric-tags");
  grid.replaceChildren();tags.replaceChildren();
  const label=(a,b,t,anchor="middle")=>mark(grid,"text",{x:a,y:b,class:"tick","text-anchor":anchor},t);
  const line=(a,b,c,d)=>mark(grid,"line",{x1:a,y1:b,x2:c,y2:d,stroke:"#e2e8ee"});
  label(left,16,panel.dataset.metric.toUpperCase()+" (ms)","start");
  label((left+right)/2,h-6,useRate?(w<500?"端到端速度 (tok/s/用户)":requestAxis.label+" (tok/s/用户)"):"Global Batch size");
  for(let i=0;i<=5;i++){
   const v=ceiling*i/5;
   line(left,y(v),right,y(v));label(left-9,y(v)+4,tick(v),"end")
  }
  if(useRate&&points.length){
   const count=Math.max(2,Math.floor((right-left)/80));
   for(let i=0;i<=count;i++){
    const v=origin+i*span/count;
    line(x(v),top,x(v),bottom);label(x(v),bottom+21,tick(v))
   }
  }else if(!useRate){
   const stride=Math.max(1,Math.ceil((batches.length-1)*38/(right-left)));
   batches.forEach((b,i)=>{
    if(i!==batches.length-1&&(i%stride||i+stride>batches.length-1))return;
    line(x(i),top,x(i),bottom);label(x(i),bottom+21,b)
   })
  }
  if(!points.length)label((left+right)/2,h/2,useRate?"没有可配对的有效读数":"此策略没有有效时延");
  const overlay=svg.querySelector(".sla-overlay");
  if(overlay){
   const row=y(sla);
   overlay.toggleAttribute("hidden",sla>ceiling);
   setAttrs(overlay.querySelector("rect"),{x:left,y:top,width:right-left,height:Math.max(0,row-top)});
   setAttrs(overlay.querySelector("line"),{x1:left,y1:row,x2:right,y2:row});
   setAttrs(overlay.querySelector("text"),{x:right,y:Math.max(15,row-6)})
  }
  const ends=[];
  for(const group of groups){
   let d="",previous=-2,end;
   // Retain breaks at missing batches, even when speed runs in reverse order.
   const segments=[];
   for(const p of group.querySelectorAll(".metric-point:not([hidden])")){
    const i=Number(p.dataset.index);
    if(i!==previous+1)segments.push([]);
    segments[segments.length-1].push(p);
    previous=i
   }
   for(const segment of segments){
    if(useRate)segment.sort((a,b)=>coords.get(a)-coords.get(b));
    for(const [j,point] of segment.entries()){
     const a=x(coords.get(point)),b=y(Number(point.dataset.ms));
     d+=(j?"L":"M")+a+" "+b;
     for(const dot of point.querySelectorAll("circle")){dot.setAttribute("cx",a);dot.setAttribute("cy",b)}
     if(!end||a>end.x)end={name:group.dataset.strategy,x:a,y:b,color:group.dataset.color}
    }
   }
   group.querySelector("path").setAttribute("d",d);
   if(end)ends.push(end)
  }
  badges(tags,ends,right,top,bottom,tagWidth)
 }
 for(const btn of filters)btn.onclick=()=>{
  const name=btn.dataset.strategy;
  document.querySelectorAll(".strategy-series,.strategy-matrix [data-strategy]").forEach(n=>n.toggleAttribute("hidden",name!=="*"&&n.dataset.strategy!==name));
  filters.forEach(b=>b.classList.toggle("on",b===btn));
  document.getElementById("matrix-count").textContent=name==="*"?filters.length-1:1;
  pin(null);layout()
 };
 for(const btn of tabs)btn.onclick=()=>{
  panels.forEach(panel=>panel.hidden=panel.dataset.metric!==btn.dataset.metric);
  tabs.forEach(b=>b.classList.toggle("on",b===btn));
  pin(null);layout()
 };
 for(const p of document.querySelectorAll(".metric-point")){
  p.onmouseenter=p.onfocus=()=>inspect(p);
  p.onmouseleave=p.onblur=()=>inspect(pinned);
  p.onclick=()=>pin(p);
  p.onkeydown=e=>{if(e.key==="Enter"||e.key===" "){e.preventDefault();pin(p)}}
 }
 extent.onchange=layout;
 layout();
 new ResizeObserver(layout).observe(document.querySelector(".charts"))
})();
"""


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
            title, note, field = "Batch size – TTFT", "横轴为全局 Batch，纵轴为模型生成首个 Token 的时延。", "ttft_s"
        else:
            title, note, field = (
                "Batch size – ITL",
                "横轴为全局 Batch，纵轴为每个输出 Token 的平均时延，已计入 MTP 产出。",
                "itl_s",
            )
        panels.append(
            f"<section class='chart metric-panel' data-metric='{metric}'{' hidden' if index else ''}>"
            f"<h2>{title}</h2><p>{note}</p>{_trend_svg(report, field, metric.upper())}</section>"
        )
    chart_content = "".join(panels)
    x_control = (
        "<label class='metric-x' hidden>横轴 <select id='metric-x'>"
        "<option value='e2e'>E2E Normalized Interactivity (tok/s/用户)</option>"
        "<option value='batch'>Global Batch size</option></select></label>"
        if len(metrics) > 1
        else ""
    )
    chart_toolbar = (
        "<div class='metric-bar'>" + metric_tabs + x_control + "<div class='metric-sla' hidden><span></span>"
        "<label><input id='metric-extent' type='checkbox'>显示完整 SLA 范围</label></div></div>"
    )
    base_commands = _base_text_generate_commands(report)
    return f"""<!doctype html><html lang='zh-CN'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>
<title>{html.escape(report.model_id)} 策略时延趋势</title><style>
*{{box-sizing:border-box}}body{{margin:0;background:#f4f5f7;color:#1f2430;font:14px/1.5 ui-sans-serif,system-ui,"Segoe UI","PingFang SC","Noto Sans SC",sans-serif}}header,main{{max-width:1360px;margin:14px auto;padding:18px;background:#fff;border:1px solid #e1e5eb;border-radius:14px}}h1{{margin:0;font-size:22px;overflow-wrap:anywhere}}.meta{{color:#6b7280;margin:5px 0 0}}.toolbar{{display:flex;justify-content:space-between;align-items:center;gap:10px}}button{{cursor:pointer;border:1px solid #d5dae3;background:#fff;border-radius:7px;padding:6px 10px;white-space:nowrap;font:13px/1.3 ui-sans-serif,system-ui,sans-serif}}.command-block,.base-commands{{margin-bottom:12px;padding:10px;border:1px solid #e1e5eb;border-radius:10px;background:#f8f9fb}}.command-block>div{{display:flex;align-items:center;justify-content:space-between;gap:8px}}.command-block pre,.base-commands pre{{margin:7px 0 0;overflow:auto;white-space:pre-wrap;overflow-wrap:anywhere;color:#374151;font:12px/1.55 ui-monospace,SFMono-Regular,Menlo,Consolas,monospace}}.base-commands summary{{cursor:pointer;font-weight:650}}.base-commands h4{{margin:10px 0 0}}.base-commands p{{color:#6b7280;font-size:12px}}.table-wrap{{overflow:auto;margin-top:16px}}table{{width:100%;border-collapse:collapse;background:#fff;font-size:13px}}th,td{{padding:8px 10px;border-bottom:1px solid #eef0f4;text-align:right;font-variant-numeric:tabular-nums}}th{{font-size:12px;color:#6b7280;font-weight:650}}.bad{{color:#b42318}}@media(max-width:900px){{body>*{{max-width:calc(100% - 16px)}}.layout{{grid-template-columns:1fr}}.strategy-filters{{max-height:300px}}}}
{FRONTIER_STYLE}{_CHART_STYLE}</style></head><body><header><div class='toolbar'><div><h1>{html.escape(report.model_id)} · 多切分策略时延趋势</h1><p class='meta'>Input length {report.input_length} · Global Batch · {html.escape(report.device)} · {html.escape(report.performance_model)}</p></div><button id='download' data-name='{html.escape(download_name, quote=True)}'>下载 HTML</button></div></header>{FRONTIER_PANEL}<main>{command_block}{base_commands}{chart_toolbar}<div class='layout'><div class='charts'>{chart_content}</div>{_strategy_filters(report)}</div><p class='readout' id='readout'>点击圆点查看策略、Batch、时延和显存。</p>{_table(report)}</main><script>
const copy=document.getElementById('copy-command');if(copy)copy.addEventListener('click',()=>{{const text=document.getElementById('command-text').textContent;navigator.clipboard?.writeText(text).then(()=>copy.textContent='已复制');}});document.getElementById('download').addEventListener('click',e=>{{const blob=new Blob([originalReport],{{type:'text/html;charset=utf-8'}});const a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download=e.currentTarget.dataset.name;a.click();URL.revokeObjectURL(a.href);}});
</script><script type='application/json' id='report-data'>{payload}</script><script>{_INTERACTIVITY_SCRIPT}\n{FRONTIER_SCRIPT}\n{_CHART_SCRIPT}</script></body></html>"""
