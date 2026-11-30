# -------------------------------------------------------------------------
# This file is part of the MindStudio project.
# Copyright (c) 2025-2026 Huawei Technologies Co.,Ltd.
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

import io
import re
import sys
import time
from unittest import TestCase
from unittest.mock import MagicMock, Mock, patch


import pytest

from serving_cast.service.optimizer_summary import SHOW_COLUMNS
from tests.helpers.cli_runner import run_module_main

THROUGHPUT_OPTIMIZER_MODULE = "cli.inference.throughput_optimizer"
LENGTH_DISTRIBUTION_PATH = "serving_cast/example/length_distribution.yaml"

# Match current PD titles and legacy Aggregation / Disaggregation (Prefill|Decode) titles across branches.
AGG_TABLE_TITLE_RE = r"Top\s+\d+\s+(?:PD\s+Aggregated|Aggregation)\s+Configurations\s*:?"
DISAGG_PREFILL_TITLE_RE = (
    r"Top\s+\d+\s+(?:PD\s+Disaggregated\s+Prefill|Disaggregation\s+\(Prefill\))\s+Configurations\s*:?"
)
DISAGG_DECODE_TITLE_RE = (
    r"Top\s+\d+\s+(?:PD\s+Disaggregated\s+Decode|Disaggregation\s+\(Decode\))\s+Configurations\s*:?"
)


class TestThroughputOptimizer(TestCase):
    """Performance analysis script system test class"""

    def test_arg_parse_reserved_memory_default_is_ten(self):
        from cli.inference import throughput_optimizer as throughput_optimizer_module

        argv = [
            "throughput_optimizer",
            "--input-length=1",
            "--output-length=1",
            "Qwen/Qwen3-32B",
        ]

        with patch.object(sys, "argv", argv):
            args = throughput_optimizer_module.arg_parse()

        self.assertEqual(args.reserved_memory_gb, 10.0)

    def test_arg_parse_max_batched_tokens_defaults_to_none(self):
        from cli.inference import throughput_optimizer as throughput_optimizer_module

        argv = [
            "throughput_optimizer",
            "--input-length=1",
            "--output-length=1",
            "Qwen/Qwen3-32B",
        ]

        with patch.object(sys, "argv", argv):
            args = throughput_optimizer_module.arg_parse()

        self.assertIsNone(args.max_batched_tokens)

    def test_arg_parse_num_mtp_token_sizes_defaults_to_empty_list(self):
        from cli.inference import throughput_optimizer as throughput_optimizer_module

        argv = [
            "throughput_optimizer",
            "--input-length=1",
            "--output-length=1",
            "Qwen/Qwen3-32B",
        ]

        with patch.object(sys, "argv", argv):
            args = throughput_optimizer_module.arg_parse()

        self.assertEqual(args.num_mtp_tokens, 0)
        self.assertEqual(args.num_mtp_token_sizes, [])

    def test_num_mtp_token_candidates_validate_acceptance_rate_length(self):
        # RFC §3.7 (gap #2.1): spec.validators now fires in parse_module_args()
        # before main() runs. The error goes to stderr via parser.error()
        # (argparse-style), not via logger.error(). The inline check in main()
        # is preserved as fallback but never reached.
        args = [
            "--input-length=1",
            "--output-length=1",
            "Qwen/Qwen3-32B",
            "--device=TEST_DEVICE",
            "--num-devices=1",
            "--num-mtp-tokens",
            "0",
            "6",
        ]

        result = self._run_throughput_optimizer(args, check=False)

        self.assertNotEqual(result.returncode, 0)
        # Registry validator mtp_tokens_vs_acceptance_rate fires via
        # parser.error() with a message of the form:
        #   "num_mtp_tokens(6) must be ≤ len(mtp_acceptance_rate)+1 (5)"
        # Assert on the concrete candidate value (6), the limit (5 = len(default rates)+1),
        # and the relational operator — not just the field name.
        self.assertIn("num_mtp_tokens(6)", result.stderr)
        self.assertIn("len(mtp_acceptance_rate)+1 (5)", result.stderr)

    def test_pd_instance_device_arguments_require_pd_ratio_mode(self):
        args = [
            "--input-length=1",
            "--output-length=1",
            "Qwen/Qwen3-32B",
            "--device=TEST_DEVICE",
            "--num-devices=1",
            "--disagg",
            "--prefill-devices-per-instance=1",
            "--decode-devices-per-instance=1",
        ]

        with self.assertLogs("cli.inference.throughput_optimizer", "ERROR") as logs:
            result = self._run_throughput_optimizer(args, check=False)

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("require --enable-optimize-prefill-decode-ratio", "\n".join(logs.output))

    def test_arg_parse_performance_model_defaults_to_analytic(self):
        from cli.inference import throughput_optimizer as throughput_optimizer_module

        argv = [
            "throughput_optimizer",
            "--input-length=1",
            "--output-length=1",
            "Qwen/Qwen3-32B",
        ]

        with patch.object(sys, "argv", argv):
            args = throughput_optimizer_module.arg_parse()

        self.assertEqual(args.performance_model, ["analytic"])

    def test_arg_parse_accepts_analytic_calibration_options(self):
        from cli.inference import throughput_optimizer as throughput_optimizer_module

        argv = [
            "throughput_optimizer",
            "--input-length=1",
            "--output-length=1",
            "--analytic-calibration-profile=profile.sqlite",
            "--analytic-calibration-stack=cann8.5",
            "--performance-model=calibrated",
            "Qwen/Qwen3-32B",
        ]

        with patch.object(sys, "argv", argv):
            args = throughput_optimizer_module.arg_parse()

        self.assertEqual(args.analytic_calibration_profile, "profile.sqlite")
        self.assertEqual(args.analytic_calibration_stack, "cann8.5")
        self.assertEqual(args.performance_model, ["calibrated"])

    def test_arg_parse_profiling_without_database_errors(self):
        argv = [
            "--input-length=1",
            "--output-length=1",
            "Qwen/Qwen3-32B",
            "--performance-model=profiling",
        ]

        result = self._run_throughput_optimizer(argv, check=False)

        self.assertEqual(result.returncode, 2)
        self.assertIn("--profiling-database", result.stderr)

    def test_arg_parse_performance_model_is_list(self):
        from cli.inference import throughput_optimizer as throughput_optimizer_module

        argv = [
            "throughput_optimizer",
            "--input-length=1",
            "--output-length=1",
            "--performance-model=profiling",
            "--profiling-database=/tmp/fake_db",
            "Qwen/Qwen3-32B",
        ]

        with patch.object(sys, "argv", argv):
            args = throughput_optimizer_module.arg_parse()

        self.assertEqual(args.performance_model, ["profiling"])

    def test_arg_parse_performance_model_appends_when_repeated(self):
        from cli.inference import throughput_optimizer as throughput_optimizer_module

        argv = [
            "throughput_optimizer",
            "--input-length=1",
            "--output-length=1",
            "--performance-model=analytic",
            "--performance-model=profiling",
            "--profiling-database=/tmp/fake_db",
            "Qwen/Qwen3-32B",
        ]

        with patch.object(sys, "argv", argv):
            args = throughput_optimizer_module.arg_parse()

        self.assertEqual(args.performance_model, ["analytic", "profiling"])

    def test_arg_parse_performance_model_rejects_invalid_choice(self):
        """--performance-model should reject unsupported values."""
        argv = [
            "--input-length=1",
            "--output-length=1",
            "--performance-model=invalid",
            "Qwen/Qwen3-32B",
        ]

        result = self._run_throughput_optimizer(argv, check=False)

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("invalid choice", result.stderr)

    def _run_throughput_optimizer(self, args, check=True):
        """Run throughput_optimizer's main() in-process so coverage sees the core path."""
        result = run_module_main(THROUGHPUT_OPTIMIZER_MODULE, args)
        if check and result.returncode != 0:
            raise RuntimeError(f"throughput_optimizer failed (rc={result.returncode}): {result.stderr}")
        return result

    def _validate_table_structure(self, output_text, required_columns, table_start_pattern):
        """Validate the overall table structure and format"""
        # Check for required sections
        required_sections = [
            "Input Configuration:",
            "Overall Best Configuration:",
        ]

        for section in required_sections:
            self.assertIsNotNone(
                re.search(section, output_text),
                f"Required section '{section}' not found in output",
            )

        # Check for table header columns
        header_line = None

        for line in output_text.split("\n"):
            if all(col in line for col in required_columns):
                header_line = line
                break

        self.assertIsNotNone(header_line, "Table header with required columns not found")

        # Check for table borders (prettytable format)
        border_pattern = r"\+-+\+"
        borders = re.findall(border_pattern, output_text)
        self.assertGreaterEqual(len(borders), 2, "Table borders not found or incomplete")

        # Check for data rows in table format
        data_row_pattern = r"\|\s*\d+\s*\|.*\|"
        data_rows = re.findall(data_row_pattern, output_text)
        self.assertGreaterEqual(len(data_rows), 1, "Table data rows not found")

        # Check for the specific table format
        self.assertIsNotNone(
            re.search(table_start_pattern, output_text),
            "Configurations table title not found",
        )

        # Throughput column may embed ANSI escape codes around the numeric cell.
        throughput_pattern = r"\|\s*\d+\s*\|[^\|\n]*\d+(?:\.\d+)?[^\|\n]*\|"
        throughput_matches = re.findall(throughput_pattern, output_text)
        self.assertGreaterEqual(len(throughput_matches), 1, "Throughput values not found in table")

    @pytest.mark.nightly
    def test_aggregation_functionality_with_output_validation(self):
        """Test aggregation functionality with comprehensive output validation"""
        args = [
            "--input-length=3500",
            "--output-length=1500",
            "Qwen/Qwen3-32B",
            "--device=TEST_DEVICE",
            "--num-devices=8",
            "--tpot-limits=50",
            "--compile",
        ]

        # Execute command
        result = self._run_throughput_optimizer(args, check=False)

        # Basic execution check
        if result.returncode != 0:
            self.fail(f"Script execution failed with return code {result.returncode}: {result.stderr}")

        # Combine stdout and stderr for analysis
        full_output = result.stdout + result.stderr

        # Validate table structure
        required_columns = SHOW_COLUMNS
        table_start_pattern = AGG_TABLE_TITLE_RE
        self._validate_table_structure(full_output, required_columns, table_start_pattern)

    def test_disaggregation_prefill_only_with_output_validation(self):
        """Test disaggregation prefill only functionality with comprehensive output validation"""
        args = [
            "--input-length=1024",
            "--output-length=1024",
            "Qwen/Qwen3-32B",
            "--device=TEST_DEVICE",
            "--num-devices=8",
            "--ttft-limits=1000",
            "--compile",
            "--disagg",
        ]

        # Execute command
        result = self._run_throughput_optimizer(args, check=False)

        # Basic execution check
        if result.returncode != 0:
            self.fail(f"Script execution failed with return code {result.returncode}: {result.stderr}")

        # Combine stdout and stderr for analysis
        full_output = result.stdout + result.stderr
        # Validate table structure
        local_columns = SHOW_COLUMNS.copy()
        local_columns.remove("TPOT (ms)")
        table_start_pattern = DISAGG_PREFILL_TITLE_RE
        self._validate_table_structure(full_output, local_columns, table_start_pattern)

    def test_disaggregation_decode_only_with_output_validation(self):
        """Test disaggregation decode only functionality with comprehensive output validation"""
        args = [
            "--input-length=1024",
            "--output-length=1024",
            "Qwen/Qwen3-32B",
            "--device=TEST_DEVICE",
            "--num-devices=8",
            "--tpot-limits=50",
            "--compile",
            "--disagg",
            "--tp-sizes",
            "2",
            "4",
            "--batch-range",
            "1",
            "8",
        ]

        # Execute command
        result = self._run_throughput_optimizer(args, check=False)

        # Basic execution check
        if result.returncode != 0:
            self.fail(f"Script execution failed with return code {result.returncode}: {result.stderr}")

        # Combine stdout and stderr for analysis
        full_output = result.stdout + result.stderr
        # Validate table structure
        local_columns = SHOW_COLUMNS.copy()
        local_columns.remove("TTFT (ms)")
        table_start_pattern = DISAGG_DECODE_TITLE_RE
        self._validate_table_structure(full_output, local_columns, table_start_pattern)

    def test_prefix_cache_hit_rate_rejects_invalid_value(self):
        args = [
            "--input-length=20",
            "--output-length=128",
            "Qwen/Qwen3-32B",
            "--device=TEST_DEVICE",
            "--num-devices=8",
            "--prefix-cache-hit-rate=1.0",
        ]

        result = self._run_throughput_optimizer(args, check=False)

        self.assertNotEqual(result.returncode, 0)
        # Registry-generated range message (argparse_adapter _float_type).
        self.assertIn("out of range; must be < 1", result.stderr)

    def test_prefix_cache_hit_rate_aggregation_valid(self):
        args = [
            "--input-length=64",
            "--output-length=16",
            "Qwen/Qwen3-32B",
            "--device=TEST_DEVICE",
            "--num-devices=1",
            "--jobs=1",
            "--tpot-limits=1000",
            "--batch-range",
            "1",
            "2",
            "--prefix-cache-hit-rate=0.5",
        ]

        result = self._run_throughput_optimizer(args, check=False)
        self.assertEqual(result.returncode, 0, msg=result.stderr)

    def test_prefix_cache_hit_rate_disaggregation_prefill_valid(self):
        args = [
            "--input-length=64",
            "--output-length=16",
            "Qwen/Qwen3-32B",
            "--device=TEST_DEVICE",
            "--num-devices=1",
            "--jobs=1",
            "--ttft-limits=1000",
            "--batch-range",
            "1",
            "2",
            "--prefix-cache-hit-rate=0.5",
            "--disagg",
        ]

        result = self._run_throughput_optimizer(args, check=False)
        self.assertEqual(result.returncode, 0, msg=result.stderr)

    def test_prefix_cache_hit_rate_disaggregation_decode_valid(self):
        args = [
            "--input-length=64",
            "--output-length=16",
            "Qwen/Qwen3-32B",
            "--device=TEST_DEVICE",
            "--num-devices=1",
            "--jobs=1",
            "--tpot-limits=1000",
            "--batch-range",
            "1",
            "2",
            "--prefix-cache-hit-rate=0.5",
            "--disagg",
        ]

        result = self._run_throughput_optimizer(args, check=False)
        self.assertEqual(result.returncode, 0, msg=result.stderr)

    def test_prefix_cache_hit_rate_allows_chunked_prefill_when_effective_input_exceeds_max_batched_tokens(
        self,
    ):
        args = [
            "--input-length=200",
            "--output-length=16",
            "Qwen/Qwen3-32B",
            "--device=TEST_DEVICE",
            "--num-devices=1",
            "--jobs=1",
            "--tpot-limits=1000",
            "--batch-range",
            "1",
            "2",
            "--prefix-cache-hit-rate=0.5",
            "--max-batched-tokens=99",
        ]

        result = self._run_throughput_optimizer(args, check=False)
        self.assertEqual(result.returncode, 0, msg=result.stderr)

    @pytest.mark.nightly
    def test_deepseek_model_pd_ratio_with_output_validation(self):
        """Test deepseek model PD ratio with comprehensive output validation"""
        args = [
            "--input-length=3500",
            "--output-length=1500",
            "deepseek-ai/DeepSeek-V3.1",
            "--enable-optimize-prefill-decode-ratio",
            "--prefill-devices-per-instance=32",
            "--decode-devices-per-instance=32",
            "--compile",
            "--quantize-linear-action=W8A8_DYNAMIC",
            "--quantize-attention-action=INT8",
            "--device=TEST_DEVICE",
            "--jobs=10",
            "--ttft-limits=7000",
            "--tpot-limits=200",
        ]

        result = self._run_throughput_optimizer(args)

        if result.returncode != 0:
            self.fail(f"Script execution failed with return code {result.returncode}: {result.stderr}")

        full_output = result.stdout + result.stderr
        local_columns = [
            "Top",
            "PD Ratio",
            "Balanced QPS (req/s)",
            "P QPS/Instance",
            "D QPS/Instance",
            "TTFT (ms)",
            "TPOT (ms)",
            "P Parallel",
            "D Parallel",
            "P Devices/Instance",
            "D Devices/Instance",
            "P Batch Size",
            "D Batch Size",
            "P Concurrency",
            "D Concurrency",
        ]
        table_start_pattern = r"\s*Top\s+\d+\s+PD Ratio Configurations:"
        self._validate_table_structure(full_output, local_columns, table_start_pattern)

    def test_arg_parse_accepts_input_length_distribution_file(self):
        from cli.inference import throughput_optimizer as throughput_optimizer_module

        argv = [
            "throughput_optimizer",
            f"--input-length={LENGTH_DISTRIBUTION_PATH}",
            "--output-length=1",
            "test-model",
        ]

        with patch.object(sys, "argv", argv):
            args = throughput_optimizer_module.arg_parse()

        # Compare with forward slashes: resolve() normalizes to OS-native
        # separators (backslash on Windows).
        self.assertEqual(
            str(args.input_length).replace("\\", "/"),
            LENGTH_DISTRIBUTION_PATH.replace("\\", "/"),
        )
        self.assertFalse(hasattr(args, "length_distribution"))

    def test_arg_parse_rejects_invalid_input_length(self):
        from cli.inference import throughput_optimizer as throughput_optimizer_module

        argv = [
            "throughput_optimizer",
            "--input-length=not-a-length-or-file",
            "--output-length=1",
            "test-model",
        ]

        with patch.object(sys, "argv", argv):
            with self.assertRaises(SystemExit):
                throughput_optimizer_module.arg_parse()

    def test_arg_parse_rejects_missing_input_length(self):
        from cli.inference import throughput_optimizer as throughput_optimizer_module

        argv = [
            "throughput_optimizer",
            "--output-length=1",
            "test-model",
        ]

        with patch.object(sys, "argv", argv):
            with self.assertRaises(SystemExit):
                throughput_optimizer_module.arg_parse()

    def test_main_length_distribution_mode_rejects_decode_only_disagg(self):
        from cli.inference import throughput_optimizer as throughput_optimizer_module

        class DummyArgs:
            log_level = "error"
            model_id = "test-model"
            device = ["TEST_DEVICE"]
            num_devices = 1
            input_length = LENGTH_DISTRIBUTION_PATH
            word_embedding_tp = None
            output_length = 16
            prefix_cache_hit_rate = 0.5
            max_batched_tokens = 8192
            num_mtp_tokens = 0
            num_mtp_token_sizes = []
            mtp_acceptance_rate = [0.9, 0.6, 0.4, 0.2]
            ttft_limits = None
            tpot_limits = 50
            disagg = True
            enable_optimize_prefill_decode_ratio = False
            compilation_config = None

        mock_tasks = Mock()
        mock_tasks.run_disagg.return_value = []

        with (
            patch.object(throughput_optimizer_module, "arg_parse", return_value=DummyArgs()),
            patch.object(
                throughput_optimizer_module,
                "check_device_targets",
                return_value=DummyArgs.device,
            ),
            patch("serving_cast.parallel_runner.ParallelRunner", return_value=mock_tasks),
        ):
            self.assertEqual(throughput_optimizer_module.main(), 1)
            mock_tasks.run_disagg.assert_not_called()

    def test_main_loads_length_distribution_into_runtime_args(self):
        from cli.inference import throughput_optimizer as throughput_optimizer_module
        from serving_cast.service.utils import LengthBin, LengthDistribution

        class DummyArgs:
            log_level = "error"
            model_id = "test-model"
            device = ["TEST_DEVICE"]
            num_devices = 1
            input_length = LENGTH_DISTRIBUTION_PATH
            word_embedding_tp = None
            output_length = 16
            prefix_cache_hit_rate = 0.0
            max_batched_tokens = 8192
            num_mtp_tokens = 0
            num_mtp_token_sizes = []
            mtp_acceptance_rate = [0.9, 0.6, 0.4, 0.2]
            ttft_limits = 1000
            tpot_limits = None
            disagg = True
            enable_optimize_prefill_decode_ratio = False
            compilation_config = None

        loaded_distribution = LengthDistribution(
            bins=[
                LengthBin(min_tokens=0, max_tokens=500, weight=0.6),
                LengthBin(min_tokens=500, max_tokens=1500, weight=0.4),
            ]
        )
        mock_tasks = Mock()
        mock_tasks.run_disagg.return_value = []

        with (
            patch.object(throughput_optimizer_module, "arg_parse", return_value=DummyArgs()),
            patch.object(
                throughput_optimizer_module,
                "check_device_targets",
                return_value=DummyArgs.device,
            ),
            patch.object(
                throughput_optimizer_module,
                "load_length_distribution",
                return_value=loaded_distribution,
            ) as mock_load_distribution,
            patch("serving_cast.parallel_runner.ParallelRunner", return_value=mock_tasks) as mock_parallel_runner,
        ):
            self.assertEqual(throughput_optimizer_module.main(), None)
            mock_load_distribution.assert_called_once_with(LENGTH_DISTRIBUTION_PATH)
            self.assertEqual(mock_parallel_runner.call_args.args[0].input_length, LENGTH_DISTRIBUTION_PATH)
            self.assertFalse(hasattr(mock_parallel_runner.call_args.args[0], "length_distribution"))
            mock_tasks.run_disagg.assert_called_once_with()

    def test_main_length_distribution_auto_max_batched_tokens_preserves_runtime_none(self):
        from cli.inference import throughput_optimizer as throughput_optimizer_module
        from serving_cast.service.utils import LengthBin, LengthDistribution

        class DummyArgs:
            log_level = "error"
            model_id = "test-model"
            device = ["TEST_DEVICE"]
            num_devices = 1
            input_length = LENGTH_DISTRIBUTION_PATH
            word_embedding_tp = None
            output_length = 16
            prefix_cache_hit_rate = 0.0
            max_batched_tokens = None
            num_mtp_tokens = 0
            num_mtp_token_sizes = []
            mtp_acceptance_rate = [0.9, 0.6, 0.4, 0.2]
            ttft_limits = 1000
            tpot_limits = None
            disagg = True
            enable_optimize_prefill_decode_ratio = False
            compilation_config = None

        loaded_distribution = LengthDistribution(
            bins=[
                LengthBin(min_tokens=0, max_tokens=500, weight=0.6),
                LengthBin(min_tokens=500, max_tokens=1500, weight=0.4),
            ]
        )
        mock_tasks = Mock()
        mock_tasks.run_disagg.return_value = []

        with (
            patch.object(throughput_optimizer_module, "arg_parse", return_value=DummyArgs()),
            patch.object(
                throughput_optimizer_module,
                "check_device_targets",
                return_value=DummyArgs.device,
            ),
            patch.object(
                throughput_optimizer_module,
                "load_length_distribution",
                return_value=loaded_distribution,
            ),
            patch("serving_cast.parallel_runner.ParallelRunner", return_value=mock_tasks) as mock_parallel_runner,
        ):
            self.assertEqual(throughput_optimizer_module.main(), None)
            self.assertIsNone(mock_parallel_runner.call_args.args[0].max_batched_tokens)
            mock_tasks.run_disagg.assert_called_once_with()

    def test_main_rejects_invalid_length_distribution_input(self):
        from cli.inference import throughput_optimizer as throughput_optimizer_module

        class DummyArgs:
            log_level = "error"
            model_id = "test-model"
            device = ["TEST_DEVICE"]
            num_devices = 1
            input_length = LENGTH_DISTRIBUTION_PATH
            word_embedding_tp = None
            output_length = 16
            prefix_cache_hit_rate = 0.0
            max_batched_tokens = 8192
            num_mtp_tokens = 0
            num_mtp_token_sizes = []
            mtp_acceptance_rate = [0.9, 0.6, 0.4, 0.2]
            ttft_limits = 1000
            tpot_limits = None
            disagg = True
            enable_optimize_prefill_decode_ratio = False
            compilation_config = None

        mock_tasks = Mock()
        mock_tasks.run_disagg.return_value = []

        with (
            patch.object(throughput_optimizer_module, "arg_parse", return_value=DummyArgs()),
            patch.object(
                throughput_optimizer_module,
                "check_device_targets",
                return_value=DummyArgs.device,
            ),
            patch.object(
                throughput_optimizer_module,
                "load_length_distribution",
                side_effect=ValueError("bad distribution"),
            ),
            patch("serving_cast.parallel_runner.ParallelRunner", return_value=mock_tasks),
        ):
            self.assertEqual(throughput_optimizer_module.main(), 1)
            mock_tasks.run_disagg.assert_not_called()


class TestCapacityPlanningArgSemantics(TestCase):
    """--target-qps makes --num-devices an output, not an input.

    The device count default of 1 is indistinguishable from an explicit
    ``--num-devices 1``, so the registry derives "was it provided" from the
    parser's explicitly-provided set and clears it in capacity-planning auto mode.
    """

    @staticmethod
    def _parse_args(extra: list[str]):
        from cli.inference import throughput_optimizer as throughput_optimizer_module

        argv = [
            "throughput_optimizer",
            "Qwen/Qwen3-32B",
            "--device=TEST_DEVICE",
            "--input-length=1024",
            "--output-length=512",
            *extra,
        ]
        with patch.object(sys, "argv", argv):
            return throughput_optimizer_module.arg_parse()

    def test_max_concurrency_accepts_positive_integer_and_defaults_to_none(self):
        self.assertEqual(self._parse_args(["--max-concurrency=10"]).max_concurrency, 10)
        self.assertIsNone(self._parse_args([]).max_concurrency)

    def test_max_concurrency_rejects_non_positive_and_non_integer_values(self):
        for value in ("0", "-1", "1.5"):
            stderr = io.StringIO()
            with patch.object(sys, "stderr", stderr), self.assertRaises(SystemExit):
                self._parse_args([f"--max-concurrency={value}"])
            self.assertNotIn("unrecognized arguments", stderr.getvalue())

    def test_target_qps_without_num_devices_enables_auto_mode(self):
        args = self._parse_args(["--target-qps=1000"])
        self.assertIsNone(args.num_devices)

    def test_target_qps_defers_parallel_candidate_bound_check(self):
        """Auto mode must not bound --tp-sizes by the placeholder default of 1."""
        args = self._parse_args(["--target-qps=1000", "--tp-sizes", "8"])
        self.assertIsNone(args.num_devices)
        self.assertEqual(args.tp_sizes, [8])

    def test_target_qps_with_explicit_num_devices_pins_device_count(self):
        args = self._parse_args(["--target-qps=1000", "--num-devices=16"])
        self.assertEqual(args.num_devices, 16)

    def test_target_qps_with_explicit_single_device_is_not_auto_mode(self):
        args = self._parse_args(["--target-qps=1000", "--num-devices=1"])
        self.assertEqual(args.num_devices, 1)

    def test_target_qps_rejects_non_positive_values(self):
        for value in ("0", "-1"):
            with self.assertRaises(SystemExit):
                self._parse_args([f"--target-qps={value}"])

    def test_target_qps_accepts_positive_values_at_or_below_one(self):
        """Regression: exclusive_min=True turned the bound into "> 1.0".

        Low-throughput decode instances legitimately need targets below one
        request per second (the E2E harness reconstructs 0.014 req/s), so the
        parameter must accept any positive value.
        """
        for value in ("0.014", "0.5", "1", "1.0"):
            self.assertAlmostEqual(self._parse_args([f"--target-qps={value}"]).target_qps, float(value))

    def test_num_devices_default_is_unchanged_without_target_qps(self):
        args = self._parse_args([])
        self.assertEqual(args.num_devices, 1)

    def test_num_devices_upper_bound_still_enforced_without_target_qps(self):
        with self.assertRaises(SystemExit):
            self._parse_args(["--num-devices=4", "--tp-sizes", "8"])

    def test_arg_parse_stores_search_combination_warning_when_exceeding_limit(self):
        # 4 devices with tp/ep/moe-dp {1,2,4} yields 8 combos per MTP size (24 total),
        # which exceeds --max-search-combinations=1, so arg_parse stores the warning.
        args = self._parse_args(
            [
                "--num-devices=4",
                "--tp-sizes",
                "1",
                "2",
                "4",
                "--ep-sizes",
                "1",
                "2",
                "4",
                "--moe-dp-sizes",
                "1",
                "2",
                "4",
                "--max-search-combinations=1",
            ]
        )
        self.assertTrue(args.search_combination_warning_emitted)
        self.assertIn("Large number of parallel search combinations", args.search_combination_warning)
        # tp/ep each resolve to 3 candidates (1, 2, 4), so the warning reflects them.
        self.assertIn("TP:3", args.search_combination_warning)
        self.assertIn("EP:3", args.search_combination_warning)

    def test_arg_parse_does_not_store_warning_within_limit(self):
        args = self._parse_args(
            [
                "--num-devices=4",
                "--tp-sizes",
                "1",
                "2",
                "4",
                "--ep-sizes",
                "1",
                "2",
                "4",
                "--moe-dp-sizes",
                "1",
                "2",
                "4",
                "--max-search-combinations=100",
            ]
        )
        self.assertFalse(args.search_combination_warning_emitted)
        self.assertIsNone(args.search_combination_warning)

    def test_main_emits_search_combination_warning_after_logging_is_configured(self):
        """The stored warning must be emitted via logger.warning after configure_logging.

        arg_parse stores the message; main() emits it through the module logger
        (logger.warning) only after configure_logging has run, so the warning
        respects --log-level. Heavy downstream work is stubbed so the test only
        exercises the deferred-warning path. The warning is captured by patching
        ``logging.getLogger`` (main() rebinds its local ``logger`` from
        ``logging.getLogger(__name__)``, so patching the module attribute would be
        bypassed).
        """
        from cli.inference import throughput_optimizer as throughput_optimizer_module

        class _Args:
            model_id = "Qwen/Qwen3-32B"
            compilation_config = None
            speculative_method = None
            search_combination_warning_emitted = True
            search_combination_warning = "Large number of parallel search combinations (24 = TP:4 ...)."
            device = ["TEST_DEVICE"]
            num_devices = 4
            input_length = 1024
            output_length = 512
            disagg = False
            enable_optimize_prefill_decode_ratio = False
            ttft_limits = None
            tpot_limits = None
            num_mtp_tokens = 1
            num_mtp_token_sizes = []
            mtp_acceptance_rate = [0.5, 0.5, 0.5]
            prefill_devices_per_instance = None
            decode_devices_per_instance = None
            target_qps = None

        # Shared call-order log: the mocked configure_logging and logger.warning
        # both record into it, so the assertion does not depend on mock ordering.
        order = []

        def _configure(*_a, **_k):
            order.append("configure")

        def _warn(*_a, **_k):
            order.append("warning")

        mock_logger = MagicMock()
        mock_logger.warning.side_effect = _warn

        with (
            patch.object(throughput_optimizer_module, "arg_parse", return_value=_Args()),
            patch.object(throughput_optimizer_module, "print_logo"),
            patch.object(throughput_optimizer_module, "configure_logging", side_effect=_configure) as configure,
            patch.object(throughput_optimizer_module, "apply_compilation_config"),
            patch.object(throughput_optimizer_module, "check_device_targets", return_value=["TEST_DEVICE"]),
            patch.object(throughput_optimizer_module, "run_multi_device_loop", return_value=[]),
            patch.object(throughput_optimizer_module, "render_cross_hardware_summary"),
            patch("logging.getLogger", return_value=mock_logger),
        ):
            throughput_optimizer_module.main()

        # configure_logging ran, and it ran *before* the warning was emitted.
        configure.assert_called_once()
        self.assertEqual(order, ["configure", "warning"], "configure_logging must run before the warning")
        # The notice is passed as logger.warning("%s", message): message is the
        # second positional argument (not a format string), so assert on [1][1].
        self.assertIn("Large number of parallel search combinations", mock_logger.warning.call_args[0][1])

    def test_search_combination_warning_respects_log_level(self):
        """A logger.warning for the notice passes at WARNING, is dropped at ERROR.

        configure_logging applies the root level via force=True; the module logger
        inherits that level, so isEnabledFor(WARNING) reflects the real gating.
        This avoids force=True wiping the capture handler (which would make any
        caplog-based assertion vacuous) and leaks no handler/level state.
        """
        import logging

        from cli.utils import configure_logging

        module_logger = logging.getLogger(THROUGHPUT_OPTIMIZER_MODULE)
        root = logging.getLogger()
        saved_handlers = list(root.handlers)
        saved_level = root.level
        try:
            configure_logging("warning")
            self.assertTrue(module_logger.isEnabledFor(logging.WARNING), "warning must pass at WARNING level")
            configure_logging("error")
            self.assertFalse(module_logger.isEnabledFor(logging.WARNING), "warning must be suppressed at ERROR level")
        finally:
            # force=True removes/closes handlers and rewrites the root level;
            # restore the original so pytest's capture handler and other tests
            # are not affected by this test's real configure_logging calls.
            for handler in root.handlers:
                if handler not in saved_handlers:
                    root.removeHandler(handler)
                    handler.close()
            root.handlers[:] = saved_handlers
            root.setLevel(saved_level)

    def test_main_wires_log_level_into_configure_logging(self):
        """main() must honor --log-level by routing it through cli.utils.configure_logging.

        Before the fix the entry point called configure_std_logging (no force),
        so a library that had already configured the root logger made --log-level
        a no-op. It now calls configure_logging(args.log_level), which applies the
        level via force=True.
        """
        from cli.inference import throughput_optimizer as throughput_optimizer_module

        class _Args:
            log_level = "warning"
            model_id = "Qwen/Qwen3-32B"
            compilation_config = None
            device = ["TEST_DEVICE"]
            num_devices = 4
            input_length = 1024
            output_length = 512
            disagg = False
            enable_optimize_prefill_decode_ratio = False
            ttft_limits = None
            tpot_limits = None
            num_mtp_tokens = 1
            num_mtp_token_sizes = []
            mtp_acceptance_rate = [0.5, 0.5, 0.5]
            prefill_devices_per_instance = None
            decode_devices_per_instance = None
            target_qps = None

        with (
            patch.object(throughput_optimizer_module, "arg_parse", return_value=_Args()),
            patch.object(throughput_optimizer_module, "print_logo"),
            patch.object(throughput_optimizer_module, "configure_logging") as mock_configure,
            patch.object(throughput_optimizer_module, "apply_compilation_config"),
            patch.object(throughput_optimizer_module, "check_device_targets", return_value=["TEST_DEVICE"]),
            patch.object(throughput_optimizer_module, "run_multi_device_loop", return_value=[]),
            patch.object(throughput_optimizer_module, "render_cross_hardware_summary"),
        ):
            throughput_optimizer_module.main()

        mock_configure.assert_called_once_with("warning")


class TestCapacityPlanningModeSelection(TestCase):
    """--target-qps mode dispatch: disagg requires exactly one phase SLO limit."""

    def _dispatch(self, extra: list[str]):
        """Run run_capacity_planning with CapacityPlanner stubbed out.

        Returns:
            tuple[int, CapacityPlanConfig | None]: exit code and the config the
            planner was constructed with (None when dispatch returned early).
        """
        import logging

        from cli.inference import throughput_optimizer as throughput_optimizer_module

        args = TestCapacityPlanningArgSemantics._parse_args(extra)
        with (
            patch("serving_cast.service.capacity_planner.CapacityPlanner") as planner_cls,
            patch("serving_cast.service.capacity_planner.render_capacity_planning_result"),
        ):
            code = throughput_optimizer_module.run_capacity_planning(
                args, time.time(), logging.getLogger(THROUGHPUT_OPTIMIZER_MODULE)
            )
        config = planner_cls.call_args.args[0] if planner_cls.call_args else None
        return code, config

    def test_disagg_prefill_only_selects_disagg_prefill(self):
        code, config = self._dispatch(["--target-qps=500", "--disagg", "--ttft-limit=500"])
        self.assertEqual(code, 0)
        self.assertEqual(config.mode, "disagg_prefill")

    def test_disagg_decode_only_selects_disagg_decode(self):
        code, config = self._dispatch(["--target-qps=500", "--disagg", "--tpot-limit=50"])
        self.assertEqual(code, 0)
        self.assertEqual(config.mode, "disagg_decode")

    def test_disagg_with_both_slo_limits_is_rejected(self):
        """Otherwise the same command would silently simulate run_agg()."""
        import logging

        from cli.inference import throughput_optimizer as throughput_optimizer_module

        args = TestCapacityPlanningArgSemantics._parse_args(
            ["--target-qps=500", "--disagg", "--ttft-limit=500", "--tpot-limit=50"]
        )
        with self.assertLogs("cli.inference.throughput_optimizer", "ERROR") as logs:
            code = throughput_optimizer_module.run_capacity_planning(
                args, time.time(), logging.getLogger(THROUGHPUT_OPTIMIZER_MODULE)
            )
        self.assertEqual(code, 1)
        self.assertIn("exactly one of --ttft-limit or --tpot-limit", "\n".join(logs.output))

    def test_disagg_without_slo_limits_is_rejected(self):
        import logging

        from cli.inference import throughput_optimizer as throughput_optimizer_module

        args = TestCapacityPlanningArgSemantics._parse_args(["--target-qps=500", "--disagg"])
        with self.assertLogs("cli.inference.throughput_optimizer", "ERROR"):
            code = throughput_optimizer_module.run_capacity_planning(
                args, time.time(), logging.getLogger(THROUGHPUT_OPTIMIZER_MODULE)
            )
        self.assertEqual(code, 1)

    def test_aggregation_mode_keeps_auto_device_count(self):
        code, config = self._dispatch(["--target-qps=1000", "--ttft-limit=500", "--tpot-limit=50"])
        self.assertEqual(code, 0)
        self.assertEqual(config.mode, "aggregation")
        self.assertIsNone(config.num_devices)


class TestCapacityPlanningAutoModeCli(TestCase):
    """Auto mode must survive the device-count gate it cannot satisfy itself.

    ``--target-qps`` without ``--num-devices`` clears the device count, so
    ``main()`` previously compared the comm grid against ``None`` and crashed
    before ``CapacityPlanner`` could derive the budgets.
    """

    def test_main_reaches_capacity_planning_without_num_devices(self):
        from cli.inference import throughput_optimizer as throughput_optimizer_module

        argv = [
            "throughput_optimizer",
            "Qwen/Qwen3-32B",
            "--device=TEST_DEVICE",
            "--input-length=1024",
            "--output-length=512",
            "--ttft-limit=500",
            "--target-qps=1",
        ]
        with (
            patch.object(sys, "argv", argv),
            patch.object(throughput_optimizer_module, "print_logo"),
            patch.object(throughput_optimizer_module, "configure_logging"),
            patch.object(throughput_optimizer_module, "run_capacity_planning", return_value=0) as mock_capacity,
        ):
            self.assertEqual(throughput_optimizer_module.main(), 0)

        mock_capacity.assert_called_once()
        self.assertIsNone(mock_capacity.call_args.args[0].num_devices)
