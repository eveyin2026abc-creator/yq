"""Multi-device HTML reports reuse existing sweep metrics."""

import json
from types import SimpleNamespace

import pandas as pd
import pytest

from serving_cast.service.device_comparison import render_comparison
from serving_cast.service.optimizer_curve_plots import _scatter_rows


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
