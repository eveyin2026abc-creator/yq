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

"""Regression checks for text-generate reports and the offline wheel."""

import json
import re
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

from cli.inference import text_generate
from cli.inference.reports.comparison import strategies_from_args
from cli.main import main
from cli.registry.argparse_adapter import build_argparser
from cli.registry.modules.text_generate import STRATEGY_SPEC
from tests.helpers.cli_runner import run_cli_main

MODEL = "tests/assets/model_config/qwen3_dense_0_6b"


def check_output(field, actual, expected):
    assert actual == expected, f"{field}: expected {expected!r}, got {actual!r}"


def run_report(path, *options):
    argv = [
        "inference",
        "text-generate",
        MODEL,
        "--num-hidden-layers-override",
        "1",
        "--html-file",
        str(path),
        *options,
    ]
    sibling = path.with_suffix(".json")
    before = sibling.read_bytes() if sibling.exists() else None
    result = run_cli_main(main, argv, prog="msmodeling")
    assert result.returncode == 0, f"expected CLI exit 0, got {result.returncode}: {result.stderr}"
    after = sibling.read_bytes() if sibling.exists() else None
    assert after == before, f"{sibling}: expected {before!r}, got {after!r}"
    html = path.read_text(encoding="utf-8")
    match = re.search(r"""id=["']report-data["']>(.*?)</script>""", html, re.DOTALL)
    assert match is not None, f"expected embedded report-data in {path}, got {html[:120]!r}"
    return json.loads(match.group(1))


@pytest.mark.parametrize(
    "model_args",
    [
        ("MODEL", "--num-queries", "1", "2"),
        ("--num-queries", "1", "2", "MODEL"),
        ("--num-queries", "1", "2", "--model-id", "MODEL"),
    ],
)
def test_arg_parse_with_model_before_or_after_batches_preserves_model_and_batch_order(model_args):
    args = text_generate.arg_parse(["--query-length", "1", *model_args, "--html-file", "report.html"])
    check_output("model and batches", (args.model_id, args.num_query_sweep), ("MODEL", [1, 2]))


@pytest.mark.parametrize(
    "options, message",
    [
        (("--num-queries", "1", "abc"), "--num-queries"),
        (("--num-queries", "0"), "--num-queries"),
        (("--num-queries", "-2"), "--num-queries"),
        (("--num-queries", "1", "2"), "--html-file"),
        (("--num-queries", "1", "--html-port", "8771"), "--html-file"),
        (("--num-queries", "1", "--html-file", "bad.json"), ".html"),
    ],
)
def test_text_generate_with_invalid_report_options_exits_two_and_names_argument(options, message):
    result = run_cli_main(main, ["inference", "text-generate", MODEL, "--query-length", "1", *options])
    assert result.returncode == 2, f"expected usage error 2, got {result.returncode}: {result.stderr}"
    assert message in result.stderr.rstrip().rpartition("\n")[2], (
        f"expected {message} in CLI error, got {result.stderr!r}"
    )


@pytest.mark.parametrize(("phase", "query", "context"), [("prefill", 16, 0), ("decode", 1, 64)])
def test_text_generate_with_batch_sweep_exports_phase_lengths_and_batches(tmp_path, phase, query, context):
    report = run_report(
        tmp_path / "trend.html",
        "--num-queries",
        "1",
        "2",
        "--device",
        "TEST_DEVICE",
        "--" + phase,
        "--query-length",
        str(query),
        "--context-length",
        str(context),
    )
    check_output(
        "phase and lengths",
        (report["phase"], report["query_length"], report["context_length"]),
        (phase, query, context),
    )
    check_output("batch order", [point["batch_size"] for point in report["points"]], [1, 2])


def test_arg_parse_with_single_batch_keeps_scalar_and_disables_export_by_default():
    args = text_generate.arg_parse([MODEL, "--num-queries", "4", "--query-length", "8"])
    check_output(
        "single batch defaults",
        (args.num_queries, args.num_query_sweep, args.html_file, args.html_port),
        (4, [4], None, None),
    )


@pytest.mark.parametrize(
    ("options", "expected"),
    [
        (("--strategy", "A:tp=1", "--strategy", "B:tp=2,devices=2"), [("A", 1, 0, None), ("B", 2, 0, None)]),
        (("--strategy", "tp-size=4,ep-size=2"), [("TP4-EP2", 4, 0, None)]),
        (("--strategy", "tp=4,mtp=2,accept=1.8"), [("TP4-MTP2", 4, 2, 1.8)]),
    ],
)
def test_strategies_from_args_with_named_or_implicit_strategy_returns_only_requested_configs(options, expected):
    args = build_argparser(STRATEGY_SPEC).parse_args([MODEL, *options])
    specs = strategies_from_args(args)
    actual = [(s.name, s.num_devices, s.num_mtp_tokens, s.acceptance_length) for s in specs]
    check_output("strategy settings", actual, expected)


@pytest.mark.parametrize("source", ["inline", "file"])
def test_text_generate_with_strategy_exports_requested_batches_and_sla(tmp_path, source):
    options = ["--strategy", "tp=1", "--batch-sizes", "1,2"]
    if source == "file":
        config = tmp_path / "strategy.json"
        config.write_text('{"strategies":[{"tp":1}]}', encoding="utf-8")
        options = ["--strategy-file", str(config), "--num-queries", "1", "2"]
    payload = run_report(
        tmp_path / "strategy.html",
        *options,
        "--input-length",
        "16",
        "--device",
        "TEST_DEVICE",
        "--ttft-limit",
        "10000",
        "--tpot-limit",
        "50",
    )
    check_output("SLA (ms)", (payload["ttft_sla_ms"], payload["itl_sla_ms"]), (10000, 50))
    points = [(p["strategy_name"], p["batch_size"], p["error"]) for p in payload["points"]]
    check_output("strategy batches", points, [("TP1", 1, None), ("TP1", 2, None)])


def test_text_generate_with_duplicate_devices_exports_each_device_once_in_order(tmp_path):
    path = tmp_path / "multi.html"
    payload = run_report(
        path,
        "--devices",
        "TEST_DEVICE",
        "ATLAS_950_486T_96G",
        "--device",
        "TEST_DEVICE",
        "--input-length",
        "16",
        "--strategy",
        "tp=1",
        "--num-queries",
        "2",
    )
    expected = ["TEST_DEVICE", "ATLAS_950_486T_96G"]
    check_output("device order", payload["devices"], expected)


def test_text_generate_with_two_batches_writes_separate_operator_workbooks(tmp_path):
    from openpyxl import load_workbook

    run_report(
        tmp_path / "report.html",
        "--device",
        "TEST_DEVICE",
        "--prefill",
        "--query-length",
        "16",
        "--num-queries",
        "1",
        "2",
        "--export-op-efficiency",
        str(tmp_path / "ops.xlsx"),
    )
    check_output("workbooks", sorted(p.name for p in tmp_path.glob("*.xlsx")), ["ops.batch1.xlsx", "ops.batch2.xlsx"])
    for batch in (1, 2):
        workbook = load_workbook(tmp_path / f"ops.batch{batch}.xlsx", read_only=True)
        try:
            rows = iter(workbook["全量算子"].values)
            header = next(rows)
            check_output(f"batch {batch} columns", header[5:8], ("Duration(us)", "Input Shapes", "Output Shapes"))
            durations = [row[5] for row in rows]
            assert sum(durations) > 0, f"batch {batch}: expected positive total duration, got {sum(durations)}"
        finally:
            workbook.close()


def test_text_generate_with_sweep_exports_one_trace_per_batch(tmp_path):
    run_report(
        tmp_path / "report.html",
        "--device",
        "TEST_DEVICE",
        "--prefill",
        "--query-length",
        "16",
        "--num-queries",
        "1",
        "2",
        "--chrome-trace-file",
        str(tmp_path / "trace.json"),
    )
    check_output(
        "traces", sorted(p.name for p in tmp_path.glob("trace*.json")), ["trace.batch1.json", "trace.batch2.json"]
    )


def test_text_generate_preview_serves_only_requested_html_over_http(tmp_path, monkeypatch):
    import http.server
    import threading
    from urllib.error import HTTPError
    from urllib.request import urlopen

    (tmp_path / "private.txt").write_text("private", encoding="utf-8")
    page = tmp_path / "my report.html"

    responses = {}

    class LocalServer(http.server.ThreadingHTTPServer):
        def __init__(self, address, handler):
            super().__init__((address[0], 0), handler)

        def serve_forever(self, poll_interval=0.5):
            worker = threading.Thread(target=super().serve_forever, kwargs={"poll_interval": 0.01})
            worker.start()
            try:
                base = f"http://127.0.0.1:{self.server_port}"
                with urlopen(base + "/my%20report.html", timeout=5) as response:
                    responses["report"] = response.read()
                with pytest.raises(HTTPError) as error:
                    urlopen(base + "/private.txt", timeout=5)
                responses["private"] = error.value.code
                error.value.close()
            finally:
                self.shutdown()
                worker.join(timeout=5)
            raise KeyboardInterrupt

    monkeypatch.setattr(http.server, "ThreadingHTTPServer", LocalServer)
    run_report(
        page, "--device", "TEST_DEVICE", "--prefill", "--query-length", "8", "--num-queries", "1", "--html-port", "8771"
    )
    check_output("private file HTTP status", responses["private"], 404)
    expected = page.read_bytes()
    assert responses["report"] == expected, f"expected HTML {expected[:80]!r}, got {responses['report'][:80]!r}"


def test_wheel_outside_source_tree_generates_decode_report(tmp_path, monkeypatch):
    build = pytest.importorskip("hatchling.build")
    monkeypatch.chdir(Path(__file__).resolve().parents[3])
    wheel = tmp_path / build.build_wheel(str(tmp_path))
    installed = tmp_path / "installed"
    with zipfile.ZipFile(wheel) as archive:
        archive.extractall(installed)
    check = """
import sys
sys.path.insert(0, sys.argv.pop(1))
from cli.main import main
sys.exit(main())
"""
    result = subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            check,
            str(installed),
            "inference",
            "text-generate",
            str(Path(MODEL).resolve()),
            "--device",
            "TEST_DEVICE",
            "--num-hidden-layers-override",
            "1",
            "--num-queries",
            "1",
            "--query-length",
            "1",
            "--context-length",
            "32",
            "--decode",
            "--html-file",
            "decode.html",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, f"expected exit 0, got {result.returncode}: {result.stderr}"
    html = (tmp_path / "decode.html").read_text(encoding="utf-8")
    assert "整网执行时延" in html, f"expected 整网执行时延 in wheel output, got {html[:160]!r}"
