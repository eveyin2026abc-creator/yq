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
import subprocess
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from cli.inference import text_generate
from cli.inference.reports import comparison
from cli.main import main
from cli.registry.modules import MODULE_SPECS
from tests.helpers.cli_runner import run_cli_main


@pytest.mark.parametrize(
    "model_args",
    [
        ["MODEL", "--num-queries", "1", "2"],
        ["--num-queries", "1", "2", "MODEL"],
        ["--num-queries", "1", "2", "--model-id", "MODEL"],
        ["--query-length", "1", "--num-queries", "1", "2", "MODEL"],
    ],
)
def test_batch_model_position(model_args):
    argv = [*model_args, "--html-file", "report.html"]
    if "--query-length" not in argv:
        argv.extend(["--query-length", "1"])
    original = argv.copy()
    args = text_generate.arg_parse(argv)
    assert argv == original
    assert args.model_id == "MODEL"
    assert args.num_query_sweep == [1, 2]


@pytest.mark.parametrize("bad", ["abc", "0", "-2"])
def test_invalid_batch_is_a_cli_error(bad):
    result = run_cli_main(
        main, ["inference", "text-generate", "MODEL", "--query-length", "1", "--num-queries", "1", bad]
    )
    assert result.returncode == 2
    assert "--num-queries" in result.stderr
    assert "Traceback" not in result.stderr


def test_reports_are_part_of_text_generate():
    result = run_cli_main(main, ["inference", "--help"], prog="msmodeling")
    assert result.returncode == 0
    assert "text-generate" in result.stdout
    assert "latency-trend" not in result.stdout
    assert "latency_trend" not in MODULE_SPECS


def test_strategy_file_and_inline_flags_share_one_output_path(tmp_path, monkeypatch):
    from cli.inference.reports.sweep import StrategyLatencyPoint, StrategyLatencyReport

    recorded = []

    def fake_comparison(**options):
        recorded.append(options)
        return StrategyLatencyReport(
            "MODEL",
            options["device"],
            4096,
            [1, 2],
            options["strategies"],
            [StrategyLatencyPoint("TP1", n, n, ttft_s=0.1, itl_s=0.002) for n in (1, 2)],
            command=options["command"],
        )

    monkeypatch.setattr(comparison, "run_strategy_comparison", fake_comparison)
    strategy_file = tmp_path / "strategies.json"
    strategy_file.write_text(json.dumps({"strategies": [{"tp": 1}]}), encoding="utf-8")
    for i, args in enumerate(
        [
            ["MODEL", "--batch-sizes", "1,2", "--strategy", "tp=1"],
            ["--num-queries", "1", "2", "MODEL", "--strategy-file", str(strategy_file)],
        ]
    ):
        path = tmp_path / f"trend{i}.html"
        result = run_cli_main(main, ["inference", "text-generate", *args, "--html-file", str(path)])
        assert result.returncode == 0, result.stderr
        payload = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        assert result.stdout.count("Wrote ") == 2
        assert payload["command"].startswith("msmodeling inference text-generate")
        assert payload["batch_sizes"] == [1, 2]
        assert path.is_file()
    assert recorded[0]["strategies"] == recorded[1]["strategies"]
    assert recorded[0]["batch_sizes"] == recorded[1]["batch_sizes"] == [1, 2]


def test_trace_is_restored_if_batch_fails():
    user = SimpleNamespace(chrome_trace="trace.json")
    runner = SimpleNamespace(perf_models=[])
    with pytest.raises(RuntimeError, match="batch failed"):
        with text_generate._BatchOutputs(runner, user, True, None, None, None) as outputs:
            outputs.before_batch(2)
            assert user.chrome_trace == "trace.batch2.json"
            outputs.before_batch(8)
            assert user.chrome_trace == "trace.batch8.json"
            raise RuntimeError("batch failed")
    assert user.chrome_trace == "trace.json"


def test_wheel_exposes_text_generate_reports_outside_source_tree(tmp_path, monkeypatch):
    build = pytest.importorskip("hatchling.build")
    monkeypatch.chdir(Path(__file__).resolve().parents[3])
    wheel = tmp_path / build.build_wheel(str(tmp_path))
    installed = tmp_path / "installed"
    with zipfile.ZipFile(wheel) as archive:
        assert "cli/inference/reports/latency.py" in archive.namelist()
        assert not any(name.startswith(("tools/latency_trend/", "latency_trend/")) for name in archive.namelist())
        assert "serving_cast/service/device_comparison.html" in archive.namelist()
        archive.extractall(installed)

    # Isolated mode ignores source PYTHONPATH and the current directory.
    check = """
import sys
from pathlib import Path
root = Path(sys.argv[1])
sys.path.insert(0, str(root))
from cli.main import main
from cli.inference import text_generate
assert Path(text_generate.__file__).is_relative_to(root)
text_generate.arg_parse(["MODEL", "--query-length", "1", "--num-queries", "1"])
assert "cli.inference.reports" not in sys.modules
from cli.inference.reports import comparison, latency, output, strategy, sweep
for module in (comparison, latency, output, strategy, sweep):
    assert Path(module.__file__).is_relative_to(root)
sys.argv = ['msmodeling', 'inference', 'text-generate', '--help']
sys.exit(main())
"""
    result = subprocess.run(
        [sys.executable, "-I", "-c", check, str(installed)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "--html-file" in result.stdout
