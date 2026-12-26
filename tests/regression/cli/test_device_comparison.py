"""Multi-device HTML reports reuse existing sweep metrics."""

import json
from types import SimpleNamespace

import pandas as pd
import pytest

from serving_cast.service.device_comparison import render_comparison
from serving_cast.service.optimizer_curve_plots import _scatter_rows
from cli.inference.reports import comparison
from cli.main import main
from tests.helpers.cli_runner import run_cli_main
from cli.inference.reports.sweep import StrategyLatencyPoint, StrategyLatencyReport


@pytest.mark.parametrize("phase,latency", [("prefill", 15), ("decode", 3), ("mixed", 3)])
def test_scatter_keeps_returned_samples_and_excludes_oom(phase, latency):
    args = SimpleNamespace(enable_optimize_prefill_decode_ratio=False, disagg=phase != "mixed")
    config = SimpleNamespace(
        ttft_limits=10 if phase == "prefill" else None, tpot_limits=2 if phase == "decode" else None
    )
    frame = pd.DataFrame(
        {
            "parallel": ["TP2"] * 3,
            "concurrency": [2, 4, 8],
            "memory_left_gb": [1, -1, 1],
            "ttft": [15] * 3,
            "tpot": [3] * 3,
            "token/s": [99, 100, float("inf")],
        }
    )
    result = SimpleNamespace(get_summary_df=lambda: frame, data_config=config)
    assert list(_scatter_rows([result], args, "A")) == [
        dict(device="A", phase=phase, strategy="TP2", batch=2, latency=latency, throughput=99)
    ]


def test_scatter_ratio_reuses_decode_curve():
    frame = pd.DataFrame({"parallel_d": ["TP2"] * 2, "concurrency_d": [4, 4], "tpot_d": [8, 8]})
    args = SimpleNamespace(enable_optimize_prefill_decode_ratio=True)
    assert list(_scatter_rows([SimpleNamespace(get_summary_df=lambda: frame)], args, "B")) == [
        dict(device="B", phase="ratio", strategy="TP2", batch=4, latency=8, throughput=500)
    ]


def test_multi_device_report(monkeypatch, tmp_path):
    seen = []

    def fake_report(device, **kwargs):
        seen.append(device)
        return StrategyLatencyReport(
            "MODEL",
            device,
            1024,
            [2],
            kwargs["strategies"],
            [
                StrategyLatencyPoint(
                    "TP2",
                    2,
                    2,
                    ttft_s=0.1,
                    itl_s=0.003,
                    decode_step_s=0.006,
                    average_tokens_per_step=2,
                    prefill_oom=device == "TEST_DEVICE",
                )
            ],
            command=kwargs["command"],
        )

    monkeypatch.setattr(comparison, "run_strategy_comparison", fake_report)
    path = tmp_path / "out" / "report.html"
    result = run_cli_main(
        main,
        [
            "inference",
            "text-generate",
            "MODEL",
            "--devices",
            "TEST_DEVICE",
            "ATLAS_950_486T_96G",
            "--device",
            "TEST_DEVICE",
            "--strategy",
            "tp=2",
            "--num-queries",
            "2",
            "--html-file",
            str(path),
        ],
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    assert seen == payload["devices"] == ["TEST_DEVICE", "ATLAS_950_486T_96G"]
    assert [p["latency"] for p in payload["points"]] == [100, 3, 100, 3]
    assert [p["oom"] for p in payload["points"]] == [True, False, False, False]
    assert payload["points"][1]["step"] == 6
    assert payload["points"][1]["tokens"] == 2
    assert path.read_text(encoding="utf-8") == render_comparison(payload)


def test_report_embeds_untrusted_text_as_data():
    injected = "</script><script>alert(1)</script>"
    html = render_comparison({"model": injected})
    assert injected not in html
    assert "__REPORT__" not in html
    assert "<script src" not in html
    assert json.loads(html.split('id="report-data">', 1)[1].split("</script>", 1)[0])["model"] == injected


def test_optimizer_line_control_preserves_sparse_samples():
    points = [
        dict(device="A", phase="decode", strategy="TP2", batch=b, latency=ms, throughput=tps)
        for b, ms, tps in [(2, 5, 400), (8, 4, 2000)]
    ]
    payload = dict(kind="optimizer", devices=["A"], points=points)
    page = render_comparison(payload)
    assert 'type="checkbox" id="connect" checked' in page
    assert "显示连线" in page
    embedded = page.split('id="report-data">', 1)[1].split("</script>", 1)[0]
    assert json.loads(embedded) == payload
