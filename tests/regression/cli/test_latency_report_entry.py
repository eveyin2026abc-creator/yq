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

"""Regression checks for the latency CLI entry points and offline wheel."""

import json
import subprocess
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from cli.inference import latency_trend, text_generate
from cli.main import main
from cli.registry.modules import get_spec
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


def test_registered_legacy_command_and_shared_output(tmp_path, monkeypatch):
    from tools.latency_trend.report import BoundShare, LatencyReport, SweepPoint

    assert get_spec("latency_trend").validators
    recorded = []

    def fake_sweep(config):
        recorded.append(config)
        point = SweepPoint(batch_size=1, latency_s=0.01, classified=BoundShare(), components=BoundShare())
        return LatencyReport("MODEL", "TEST_DEVICE", "decode", 1, 4096, 1, "DISABLED", "analytic", [point])

    monkeypatch.setattr(latency_trend, "run_sweep", fake_sweep)
    for i, args in enumerate([["MODEL", "--batch-sizes", "1,2"], ["--num-queries", "1", "2", "MODEL"]]):
        path = tmp_path / f"trend{i}.html"
        result = run_cli_main(main, ["inference", "latency-trend", *args, "--output", str(path)])
        assert result.returncode == 0, result.stderr
        payload = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        assert result.stdout.count("Wrote ") == 2
        assert payload["network_summary"] in result.stdout
        assert path.is_file()
    assert recorded[0] == recorded[1]
    assert recorded[0].batch_sizes == [1, 2]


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


def test_wheel_exposes_latency_cli_outside_source_tree(tmp_path, monkeypatch):
    build = pytest.importorskip("hatchling.build")
    monkeypatch.chdir(Path(__file__).resolve().parents[3])
    wheel = tmp_path / build.build_wheel(str(tmp_path))
    installed = tmp_path / "installed"
    with zipfile.ZipFile(wheel) as archive:
        assert "tools/latency_trend/cli.py" in archive.namelist()
        assert "serving_cast/service/device_comparison.html" in archive.namelist()
        archive.extractall(installed)

    # Isolated mode ignores source PYTHONPATH and the current directory.
    check = """
import sys
from pathlib import Path
root = Path(sys.argv[1])
sys.path.insert(0, str(root))
from cli.main import main
from tools.latency_trend import cli
assert Path(cli.__file__).is_relative_to(root)
sys.argv = ['msmodeling', 'inference', 'latency-trend', '--help']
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
