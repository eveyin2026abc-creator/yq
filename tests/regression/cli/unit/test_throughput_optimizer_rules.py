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


"""Throughput optimizer parsing and candidate-generation contracts."""

import sys
from unittest import TestCase
from unittest.mock import patch

import pytest

from serving_cast.service.utils import build_pp_search_candidates
from tests.helpers.model_assets import vendored_model_config_path


class TestThroughputOptimizerDraftSpecCli(TestCase):
    """RFC G2/G3: Dflash / DSpark CLI wiring for throughput_optimizer."""

    def _parse(self, extra: list[str]):
        from cli.inference import throughput_optimizer as mod

        argv = [
            "throughput_optimizer",
            "--input-length=1",
            "--output-length=1",
            "Qwen/Qwen3-32B",
            "--device=TEST_DEVICE",
            "--num-devices=8",
            *extra,
        ]
        with patch.object(sys, "argv", argv):
            return mod.arg_parse()

    def _parse_model(self, model_id: str, extra: list[str]):
        from cli.inference import throughput_optimizer as mod

        argv = [
            "throughput_optimizer",
            "--input-length=1",
            "--output-length=1",
            model_id,
            "--device=TEST_DEVICE",
            "--num-devices=8",
            *extra,
        ]
        with patch.object(sys, "argv", argv):
            return mod.arg_parse()

    def test_defaults_keep_draft_disabled(self):
        args = self._parse([])
        self.assertIsNone(args.speculative_method)
        self.assertIsNone(args.num_speculative_tokens)
        self.assertEqual(args.num_mtp_tokens, 0)

    def test_dflash_resolves_block_and_clamps_acceptance(self):
        args = self._parse(
            [
                "--speculative-method=dflash",
                "--num-speculative-tokens=15",
                "--acceptance-length=99",
                "--num-draft-layers=2",
            ]
        )
        self.assertEqual(args.speculative_method, "dflash")
        self.assertEqual(args.num_speculative_tokens, 15)
        self.assertEqual(args.draft_block_size, 16)
        self.assertEqual(args.acceptance_length, 15.0)  # clamp to B-1
        self.assertEqual(args.num_draft_layers, 2)
        self.assertEqual(args.num_mtp_tokens, 0)
        self.assertEqual(args.num_mtp_token_sizes, [15])  # N candidates in search slot

    def test_dspark_resolves_block_and_clamps_acceptance_to_n(self):
        args = self._parse(
            [
                "--speculative-method=dspark",
                "--num-speculative-tokens=7",
                "--acceptance-length=99",
                "--dspark-markov-rank=128",
                "--dspark-markov-head=gated",
            ]
        )
        self.assertEqual(args.speculative_method, "dspark")
        self.assertEqual(args.num_speculative_tokens, 7)
        self.assertEqual(args.draft_block_size, 8)
        self.assertEqual(args.acceptance_length, 7.0)  # clamp to n (= B-1)
        self.assertEqual(args.dspark_markov_rank, 128)
        self.assertEqual(args.dspark_markov_head, "gated")
        self.assertEqual(args.num_mtp_tokens, 0)

    def test_g3_dependent_without_method_fails(self):
        with self.assertRaises(SystemExit):
            self._parse(["--num-speculative-tokens=15"])

    def test_g3_acceptance_without_method_fails(self):
        with self.assertRaises(SystemExit):
            self._parse(["--acceptance-length=3"])

    def test_g3_shared_draft_without_method_fails(self):
        with self.assertRaises(SystemExit):
            self._parse(["--num-draft-layers=4"])

    def test_g3_markov_requires_dspark_method(self):
        with self.assertRaises(SystemExit):
            self._parse(["--speculative-method=dflash", "--dspark-markov-rank=128"])

    def test_g2_dflash_and_mtp_mutually_exclusive(self):
        with self.assertRaises(SystemExit):
            self._parse(["--speculative-method=dflash", "--num-mtp-tokens", "2"])

    def test_g2_dspark_and_mtp_candidate_mutually_exclusive(self):
        with self.assertRaises(SystemExit):
            self._parse(["--speculative-method=dspark", "--num-mtp-tokens", "0", "2"])

    def test_dspark_cannot_mix_legacy_mtp_zero(self):
        with self.assertRaises(SystemExit):
            self._parse(["--speculative-method=dspark", "--num-speculative-tokens=7", "--num-mtp-tokens", "0"])

    def test_builtin_num_speculative_tokens_maps_to_block_eight(self):
        args = self._parse(["--speculative-method=dflash"])
        self.assertEqual(args.num_speculative_tokens, 7)
        self.assertEqual(args.draft_block_size, 8)

    def test_deepseek_v41_native_dspark_default_is_five_proposals(self):
        from tensor_cast.transformers.utils import AutoModelConfigLoader

        model_config = AutoModelConfigLoader().load_config(
            vendored_model_config_path("deepseek-ai/DeepSeek-V4.1-Flash")
        )
        with patch.object(AutoModelConfigLoader, "load_config", return_value=model_config):
            args = self._parse_model("DeepSeek-V4.1-Flash", ["--speculative-method=dspark"])
        self.assertEqual(args.num_speculative_tokens, 5)
        self.assertEqual(args.draft_block_size, 6)
        self.assertFalse(args.num_speculative_tokens_explicit)

    def test_mtp_new_entry_single_n(self):
        args = self._parse(["--speculative-method=mtp", "--num-speculative-tokens=2", "--acceptance-length=1.5"])
        self.assertEqual(args.speculative_method, "mtp")
        self.assertEqual(args.num_speculative_tokens, 2)
        self.assertEqual(args.num_speculative_token_sizes, [2])
        self.assertEqual(args.num_mtp_token_sizes, [2])

    def test_mtp_new_entry_multi_n_search(self):
        args = self._parse(
            ["--speculative-method=mtp", "--num-speculative-tokens", "1", "2", "--acceptance-length=1.5"]
        )
        self.assertEqual(args.speculative_method, "mtp")
        self.assertEqual(args.num_speculative_token_sizes, [1, 2])
        self.assertEqual(args.num_mtp_token_sizes, [1, 2])

    def test_dflash_multi_n_search(self):
        args = self._parse(
            ["--speculative-method=dflash", "--num-speculative-tokens", "3", "7", "--acceptance-length=5"]
        )
        self.assertEqual(args.speculative_method, "dflash")
        self.assertEqual(args.num_speculative_token_sizes, [3, 7])
        self.assertEqual(args.num_mtp_token_sizes, [3, 7])

    def test_zero_candidates_with_method_fails(self):
        with self.assertRaises(SystemExit):
            self._parse(["--speculative-method=dflash", "--num-speculative-tokens", "0"])
        with self.assertRaises(SystemExit):
            self._parse(["--speculative-method=dflash", "--num-speculative-tokens", "0", "0"])
        with self.assertRaises(SystemExit):
            self._parse(["--speculative-method=dflash", "--num-speculative-tokens", "0", "3", "7"])
        with self.assertRaises(SystemExit):
            self._parse(["--speculative-method=mtp", "--num-speculative-tokens", "0", "1", "2"])

    def test_mtp_with_draft_layers_fails(self):
        with self.assertRaises(SystemExit):
            self._parse(["--speculative-method=mtp", "--num-speculative-tokens=2", "--num-draft-layers=4"])

    def test_mtp_method_requires_num_speculative_tokens(self):
        with self.assertRaises(SystemExit):
            self._parse(["--speculative-method=mtp"])

    def test_mtp_cannot_mix_legacy_num_mtp_tokens(self):
        with self.assertRaises(SystemExit):
            self._parse(["--speculative-method=mtp", "--num-speculative-tokens=2", "--num-mtp-tokens", "2"])

    def test_mtp_cannot_mix_legacy_acceptance_rate(self):
        with self.assertRaises(SystemExit):
            self._parse(
                [
                    "--speculative-method=mtp",
                    "--num-speculative-tokens=2",
                    "--mtp-acceptance-rate",
                    "0.9",
                    "0.6",
                ]
            )

    def test_legacy_mtp_cannot_mix_acceptance_length(self):
        with self.assertRaises(SystemExit):
            self._parse(["--num-mtp-tokens", "2", "--acceptance-length=1.5"])


class TestPPCandidateGeneration:
    """Unit tests for stage-local PP candidate generation (Task 3)."""

    @staticmethod
    def _candidates(**overrides):
        kwargs = {
            "num_devices": 32,
            "tp_sizes": [1],
            "pp_sizes": [2],
            "num_hidden_layers": 80,
            "ep_sizes": [1],
            "moe_dp_sizes": [1],
        }
        kwargs.update(overrides)
        return build_pp_search_candidates(**kwargs)

    def test_pp_search_defaults_to_one(self):
        from cli.inference import throughput_optimizer as module

        argv = [
            "throughput_optimizer",
            "--input-length=1",
            "--output-length=1",
            "Qwen/Qwen3-32B",
        ]
        with patch.object(sys, "argv", argv):
            args = module.arg_parse()
        assert args.pp_sizes is None

    def test_pp_candidates_derive_data_parallel_size_from_tp_and_pp(self):
        configs = self._candidates(
            tp_sizes=[8],
            pp_sizes=[1, 2, 4],
        )
        assert [c.dp_size for c in configs] == [4, 2, 1]

    @pytest.mark.parametrize(
        "overrides",
        (
            {"num_devices": 8, "tp_sizes": [4], "pp_sizes": [3]},
            {
                "num_devices": 8,
                "tp_sizes": [1],
                "pp_sizes": [100],
                "num_hidden_layers": 4,
            },
            {
                "num_devices": 8,
                "tp_sizes": None,
                "pp_sizes": [16],
                "ep_sizes": None,
            },
        ),
    )
    def test_invalid_pp_candidates_are_filtered(self, overrides):
        if max(overrides["pp_sizes"]) > overrides.get("num_devices", 32):
            with pytest.raises(ValueError, match="larger than 'num_devices'"):
                self._candidates(**overrides)
        else:
            assert self._candidates(**overrides) == []

    def test_moe_tp_uses_stage_local_devices(self):
        # Stage-local arithmetic: moe_tp = (num_devices / pp) / (ep * moe_dp).
        # With EP=1 (expert parallelism off) moe_tp > 1 stays meaningful, so
        # moe_dp=2 keeps exercising the stage-local division (issue #456).
        configs = self._candidates(
            num_devices=16,
            tp_sizes=[2],
            pp_sizes=[2],
            ep_sizes=[1],
            moe_dp_sizes=[2],
        )
        assert len(configs) == 1
        assert configs[0].moe_tp_size == 4
        assert configs[0].dp_size == 4

    def test_ep_domain_broken_candidates_filtered(self):
        """Issue #456: EP > 1 requires EP * MOE-DP == TP * DP.

        num_devices=16, pp=2 -> stage=8, tp=2 -> dp=4, so the vLLM-valid EP is
        8. EP=2 previously produced an inconsistent moe_tp=4 candidate
        (EP groups holding only a fraction of the token world) and is now
        filtered at candidate generation instead of failing in torch.compile.
        """
        configs = self._candidates(
            num_devices=16,
            tp_sizes=[2],
            pp_sizes=[2],
            ep_sizes=[2],
            enforce_ep_domain=True,
        )
        assert configs == []

    @pytest.mark.parametrize(
        ("pp_size", "partition"),
        ((4, "20,20,20"), (2, "10,10")),
    )
    def test_invalid_partition_raises(self, pp_size, partition):
        with pytest.raises(ValueError, match="partition"):
            self._candidates(
                pp_sizes=[pp_size],
                pp_layer_partitions=[partition],
            )

    def test_valid_partition_produces_candidate(self):
        configs = self._candidates(
            pp_sizes=[2],
            pp_layer_partitions=["40,40"],
        )
        assert len(configs) == 1
        assert configs[0].layer_partition == (40, 40)

    def test_pp1_preserves_no_partition_field(self):
        configs = build_pp_search_candidates(num_devices=8, tp_sizes=[2], pp_sizes=[1], num_hidden_layers=80)
        assert len(configs) == 1
        assert configs[0].pp_size == 1
        assert configs[0].layer_partition is None

    def test_ep_default_matches_legacy_num_devices(self):
        """PP=1 without --ep-sizes must default EP to num_devices (legacy), not 1."""
        configs = build_pp_search_candidates(num_devices=8, tp_sizes=[1], pp_sizes=None, num_hidden_layers=80)
        ep_sizes_used = {c.ep_size for c in configs}
        assert 8 in ep_sizes_used

    def test_multiple_pp_sizes_with_matching_partitions(self):
        configs = build_pp_search_candidates(
            num_devices=32,
            tp_sizes=[1],
            pp_sizes=[2, 4],
            pp_layer_partitions=["40,40", "20,20,20,20"],
            num_hidden_layers=80,
            ep_sizes=[1],
            moe_dp_sizes=[1],
        )
        pp2 = [c for c in configs if c.pp_size == 2]
        pp4 = [c for c in configs if c.pp_size == 4]
        assert len(pp2) == 1
        assert pp2[0].layer_partition == (40, 40)
        assert len(pp4) == 1
        assert pp4[0].layer_partition == (20, 20, 20, 20)

    def test_pp1_and_pp2_with_pp2_partition(self):
        configs = build_pp_search_candidates(
            num_devices=32,
            tp_sizes=[1],
            pp_sizes=[1, 2],
            pp_layer_partitions=["40,40"],
            num_hidden_layers=80,
            ep_sizes=[1],
            moe_dp_sizes=[1],
        )
        pp1 = [c for c in configs if c.pp_size == 1]
        pp2 = [c for c in configs if c.pp_size == 2]
        assert len(pp1) == 1
        assert pp1[0].layer_partition is None
        assert len(pp2) == 1
        assert pp2[0].layer_partition == (40, 40)

    def test_pp_gt1_with_mtp_allowed(self):
        """PP>1 with non-zero MTP produces valid candidates (gate removed)."""
        configs = build_pp_search_candidates(
            num_devices=32,
            tp_sizes=[1],
            pp_sizes=[2],
            num_hidden_layers=80,
            ep_sizes=[1],
            moe_dp_sizes=[1],
            num_mtp_tokens=4,
        )
        assert len(configs) == 1
        assert configs[0].pp_size == 2
        assert configs[0].num_mtp_tokens == 4

    def test_mixed_pp1_pp2_with_mtp_keeps_both(self):
        """Both PP=1 and PP=2 produce candidates with non-zero MTP."""
        configs = build_pp_search_candidates(
            num_devices=32,
            tp_sizes=[1],
            pp_sizes=[1, 2],
            num_hidden_layers=80,
            ep_sizes=[1],
            moe_dp_sizes=[1],
            num_mtp_tokens=4,
        )
        assert len(configs) > 0
        pp1 = [c for c in configs if c.pp_size == 1]
        pp2 = [c for c in configs if c.pp_size == 2]
        assert len(pp1) == 1
        assert pp1[0].num_mtp_tokens == 4
        assert len(pp2) == 1
        assert pp2[0].num_mtp_tokens == 4

    def test_pp2_with_mtp_zero_and_nonzero_keeps_both(self):
        """PP=2 retains both MTP=0 and MTP=4 candidates."""
        configs = build_pp_search_candidates(
            num_devices=32,
            tp_sizes=[1],
            pp_sizes=[2],
            num_hidden_layers=80,
            ep_sizes=[1],
            moe_dp_sizes=[1],
            num_mtp_token_sizes=[0, 4],
        )
        assert len(configs) > 0
        mtp_values = sorted(c.num_mtp_tokens for c in configs)
        assert mtp_values == [0, 4]

    def test_mtp_candidate_survives_when_other_pp_fails_divisibility(self):
        """PP=4 has valid base divisibility and produces an MTP candidate;
        PP=3 fails divisibility and produces none.
        """
        configs = build_pp_search_candidates(
            num_devices=32,
            tp_sizes=[4],
            pp_sizes=[3, 4],
            num_hidden_layers=80,
            ep_sizes=[1],
            moe_dp_sizes=[1],
            num_mtp_tokens=4,
        )
        assert len(configs) == 1
        assert configs[0].pp_size == 4
        assert configs[0].num_mtp_tokens == 4

    def test_mtp_candidate_survives_when_another_pp_exceeds_layer_count(self):
        """PP=2 stays within num_hidden_layers and produces an MTP candidate;
        PP=128 exceeds num_hidden_layers and produces none.
        """
        configs = build_pp_search_candidates(
            num_devices=256,
            tp_sizes=[1],
            pp_sizes=[2, 128],
            num_hidden_layers=80,
            ep_sizes=[1],
            moe_dp_sizes=[1],
            num_mtp_tokens=4,
        )
        assert len(configs) == 1
        assert configs[0].pp_size == 2
        assert configs[0].num_mtp_tokens == 4

    def test_pp_gt1_with_mtp_zero_allowed(self):
        configs = build_pp_search_candidates(
            num_devices=32,
            tp_sizes=[1],
            pp_sizes=[2],
            num_hidden_layers=80,
            ep_sizes=[1],
            moe_dp_sizes=[1],
            num_mtp_tokens=0,
        )
        assert len(configs) == 1
        assert configs[0].num_mtp_tokens == 0

    def test_pp_only_search_uses_stage_local_tp_ep_defaults(self):
        configs = build_pp_search_candidates(
            num_devices=32,
            tp_sizes=None,
            pp_sizes=[2],
            ep_sizes=None,
            num_hidden_layers=80,
            moe_dp_sizes=[1],
        )
        assert len(configs) >= 1
        assert all(c.pp_size == 2 for c in configs)
        assert all(c.dp_size == 1 for c in configs)

    def test_ep_domain_mismatch_candidates_filtered(self):
        """Issue #456: TP=2 x DP=4 x EP=4 (EP != TP x DP) must not be generated.

        num_devices=32, pp=4 -> stage=8 devices, tp=2 -> dp=4. The vLLM-valid
        EP is tp * dp = 8; EP=4 previously passed stage-local divisibility
        (8 % 4 == 0) and crashed torch.compile with a residual broadcast error
        under SP + dispatch_ffn_combine.
        """
        configs = self._candidates(
            num_devices=32,
            tp_sizes=[2],
            pp_sizes=[4],
            ep_sizes=[4, 8, 16, 32],
            moe_dp_sizes=[1],
            enforce_ep_domain=True,
        )
        ep_sizes_used = {c.ep_size for c in configs}
        assert ep_sizes_used == {8}
        assert all(c.moe_tp_size == 1 for c in configs)
        assert all(c.dp_size == 4 for c in configs)

    def test_ep_domain_filter_off_by_default(self):
        """Without SP / dispatch_ffn_combine, moe_tp > 1 with EP stays searchable.

        cli/registry/validators.py accepts moe_tp x moe_dp x ep == num_devices
        regardless of TP x DP, so the EP token-domain filter must be opt-in
        (review note on PR #894 by ChenHuiwen).
        """
        configs = self._candidates(
            num_devices=32,
            tp_sizes=[2],
            pp_sizes=[4],
            ep_sizes=[4, 8],
            moe_dp_sizes=[1],
        )
        ep_sizes_used = {c.ep_size for c in configs}
        assert ep_sizes_used == {4, 8}
        target = next(c for c in configs if c.ep_size == 4)
        assert target.moe_tp_size == 2

    def test_ep_domain_conservation_keeps_moe_dp_replication(self):
        """EP x MOE-DP == TP x DP with MOE-DP > 1 stays a valid candidate."""
        configs = self._candidates(
            num_devices=32,
            tp_sizes=[2],
            pp_sizes=[4],
            ep_sizes=[4],
            moe_dp_sizes=[2],
            enforce_ep_domain=True,
        )
        assert len(configs) == 1
        assert configs[0].ep_size == 4
        assert configs[0].moe_dp_size == 2
        assert configs[0].moe_tp_size == 1
        assert configs[0].dp_size == 4

    def test_ep_domain_check_skipped_without_ep(self):
        """EP=1 candidates are unaffected by the EP-domain constraint."""
        configs = self._candidates(
            num_devices=32,
            tp_sizes=[2],
            pp_sizes=[4],
            ep_sizes=[1],
            moe_dp_sizes=[1],
            enforce_ep_domain=True,
        )
        assert len(configs) == 1
        assert configs[0].ep_size == 1
        assert configs[0].moe_tp_size == 8

    def test_ep_search_all_powers_of_two_yields_only_valid_domain(self):
        """`--ep-sizes` with no values searches powers of two; only EP = TP x DP survives above EP=1."""
        configs = self._candidates(
            num_devices=32,
            tp_sizes=[2],
            pp_sizes=[4],
            ep_sizes=[],
            moe_dp_sizes=[1],
            enforce_ep_domain=True,
        )
        ep_sizes_used = {c.ep_size for c in configs}
        # EP=1 (expert parallelism off) is unconstrained; EP>1 must equal TP x DP.
        assert ep_sizes_used == {1, 8}

    def test_is_valid_ep_domain_unit(self):
        from serving_cast.service.utils import is_valid_ep_domain

        # Issue #456 repro: TP=2, DP=4, EP=4, MOE-DP=1 is domain-broken.
        assert not is_valid_ep_domain(ep=4, moe_dp=1, tp=2, dp=4)
        # vLLM semantics: EP = TP x DP.
        assert is_valid_ep_domain(ep=8, moe_dp=1, tp=2, dp=4)
        # Expert replication across MOE-DP sub-groups conserves the token domain.
        assert is_valid_ep_domain(ep=4, moe_dp=2, tp=2, dp=4)
        # EP disabled: no constraint.
        assert is_valid_ep_domain(ep=1, moe_dp=2, tp=2, dp=4)
        assert is_valid_ep_domain(ep=1, moe_dp=1, tp=8, dp=1)


@pytest.mark.parametrize("error_type", [OSError, ValueError, AttributeError])
def test_dspark_config_load_error_uses_generic_speculative_defaults(error_type):
    from tensor_cast.transformers.utils import AutoModelConfigLoader

    with patch.object(AutoModelConfigLoader, "load_config", side_effect=error_type("unavailable config")) as load:
        args = TestThroughputOptimizerDraftSpecCli()._parse(["--speculative-method=dspark"])
    load.assert_called_once()
    assert args.num_speculative_tokens == 7
    assert args.draft_block_size == 8
    assert not args.num_speculative_tokens_explicit


class TestDsparkAdaptiveCli(TestCase):
    base = [
        "tests/assets/model_config/qwen3_dense_0_6b",
        "--speculative-method",
        "dspark",
        "--num-speculative-tokens",
        "3",
        "--input-length",
        "8",
        "--output-length",
        "5",
    ]
    adaptive = ["--dspark-adaptive-verification", "--dspark-acceptance-rates", "0.9", "0.8", "0.1"]
    batch_range = ["--batch-range", "1", "2"]

    def _parse(self, extra):
        from cli.inference.throughput_optimizer import arg_parse

        with patch.object(sys, "argv", ["throughput_optimizer", *self.base, *extra]):
            return arg_parse()

    def test_default_acceptance_is_not_explicit_conflict(self):
        args = self._parse(self.adaptive + self.batch_range)
        self.assertTrue(args.dspark_adaptive_verification)
        self.assertEqual(args.dspark_acceptance_rates, [0.9, 0.8, 0.1])
        self.assertEqual(args.dspark_adaptive_max_evaluations, 32)

    def test_conflicting_and_invalid_inputs(self):
        for extra in (
            ["--acceptance-length", "2"],
            ["--num-speculative-tokens", "2", "3"],
            ["--dspark-acceptance-rates", "0.9", "0.8"],
            ["--dspark-acceptance-rates", "0.9", "1.2", "0.1"],
        ):
            with self.subTest(extra=extra), self.assertRaises(SystemExit):
                self._parse(self.adaptive + self.batch_range + extra)

    def test_fixed_acceptance_does_not_enable_adaptive(self):
        args = self._parse(["--acceptance-length", "2"])
        self.assertFalse(args.dspark_adaptive_verification)
        self.assertIsNone(args.dspark_acceptance_rates)

    def test_adaptive_rates_require_flag(self):
        with self.assertRaises(SystemExit):
            self._parse(["--dspark-acceptance-rates", "0.9", "0.8", "0.1", *self.batch_range])

    def test_validator_web_ui_string_and_non_scalar_lengths(self):
        from cli.registry.validators import dspark_adaptive_verification

        valid = {
            "speculative-method": "dspark",
            "num-speculative-tokens": [3],
            "dspark-adaptive-verification": True,
            "dspark-acceptance-rates": "0.9, 0.8, 0.1",
            "batch-range": [1, 2],
        }
        self.assertIsNone(dspark_adaptive_verification(valid, {"dspark-acceptance-rates"}))
        self.assertIn(
            "length",
            dspark_adaptive_verification({**valid, "dspark-acceptance-rates": "0.9, 0.8"}, set()),
        )
        for bad_n in (None, [], [True], [False], [0], [-1], [2.5], ["abc"]):
            with self.subTest(bad_n=bad_n):
                self.assertIsNotNone(dspark_adaptive_verification({**valid, "num-speculative-tokens": bad_n}, set()))
        for param, length in (("input-length", [8]), ("input-length", [8, 16]), ("output-length", [5, 10])):
            with self.subTest(param=param, length=length):
                self.assertEqual(
                    dspark_adaptive_verification({**valid, param: length}, set()),
                    "Adaptive verification currently requires scalar text lengths",
                )
