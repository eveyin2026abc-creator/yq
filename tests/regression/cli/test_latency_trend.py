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

"""Latency trend aggregation and HTML report."""

from __future__ import annotations


from tensor_cast.performance_model.bound_analyzer import COMPUTE_BOUND_MMA, MEMORY_BOUND

from cli.inference.reports.latency import (
    BoundShare,
    LatencyReport,
    OperatorSample,
    SweepPoint,
)


def _sample(name: str, latency_s: float, memory_s: float, mma_s: float) -> OperatorSample:
    return OperatorSample(name, latency_s, 2, BoundShare(memory_s=memory_s, mma_s=mma_s))


def _point(batch: int, memory_s: float, mma_s: float) -> SweepPoint:
    share = BoundShare(memory_s=memory_s, mma_s=mma_s)
    return SweepPoint(
        batch_size=batch,
        latency_s=memory_s + mma_s,
        classified=share,
        components=share,
        operators=(
            _sample("aten.mm", mma_s, 0.0, mma_s),
            _sample("aten.add", memory_s, memory_s, 0.0),
        ),
    )


def _report() -> LatencyReport:
    return LatencyReport(
        model_id="Qwen/Qwen3-0.6B",
        device="TEST_DEVICE",
        phase="decode",
        query_length=1,
        context_length=4096,
        tp_size=1,
        quantize_linear="DISABLED",
        performance_model="analytic",
        points=[_point(1, 0.004, 0.001), _point(8, 0.001, 0.006)],
        top_k=10,
    )


def test_bound_follows_is_compute_bound() -> None:
    tied = BoundShare(memory_s=0.004, mma_s=0.004, communication_s=0.010)
    compute = BoundShare(memory_s=0.004, mma_s=0.005, communication_s=0.020)
    gp = BoundShare(memory_s=0.001, mma_s=0.002, gp_s=0.003)

    assert tied.dominant() == MEMORY_BOUND
    assert compute.dominant() == COMPUTE_BOUND_MMA
    assert gp.dominant() == COMPUTE_BOUND_MMA
    point = SweepPoint(
        batch_size=1,
        latency_s=0.029,
        classified=BoundShare(communication_s=0.020),
        components=compute,
    )
    assert point.bound == COMPUTE_BOUND_MMA


def test_network_bound_switches_from_memory_to_compute() -> None:
    report = _report()

    assert report.points[0].bound == MEMORY_BOUND
    assert report.points[1].bound == COMPUTE_BOUND_MMA
    transitions = report.network_transitions()
    assert len(transitions) == 1
    assert transitions[0].batch_size == 8
    assert transitions[0].previous == MEMORY_BOUND
    assert transitions[0].current == COMPUTE_BOUND_MMA
    assert report.top_operators() == ["aten.mm", "aten.add"]


def test_operator_selection_keeps_ten_percent_share_or_top_ten() -> None:
    def point(values: tuple[tuple[str, float], ...]) -> SweepPoint:
        operators = tuple(OperatorSample(name, latency, 1, BoundShare(memory_s=latency)) for name, latency in values)
        return SweepPoint(
            batch_size=1,
            latency_s=1.0,
            classified=BoundShare(memory_s=1.0),
            components=BoundShare(memory_s=1.0),
            operators=operators,
        )

    report = _report()
    report.points = [point(tuple((f"op{index}", 0.10) for index in range(12)))]
    assert len(report.top_operators()) == 12

    mixed = (("a", 0.20), ("b", 0.20), ("c", 0.20)) + tuple((f"t{index}", 0.01) for index in range(10))
    report.points = [point(mixed)]
    selected = report.top_operators()
    assert selected[:3] == ["a", "b", "c"]
    assert len(selected) == 10

    # A shape can be 10% of a small batch and still sit outside the total ranking.
    report.points = [
        point((("heavy", 0.50),) + tuple((f"t{index}", 0.04) for index in range(12))),
        SweepPoint(
            batch_size=2,
            latency_s=0.10,
            classified=BoundShare(memory_s=0.10),
            components=BoundShare(memory_s=0.10),
            operators=(OperatorSample("spike", 0.02, 1, BoundShare(memory_s=0.02)),),
        ),
    ]
    selected = report.top_operators()
    assert "spike" in selected
    assert len(selected) >= 10
