"""Tests for the analysis module."""

from __future__ import annotations

import pytest

from test_time_compute_infrastructure.analysis import (
    BenchmarkResult,
    compute_cost,
    compute_scaling_curve,
    cost_benefit_analysis,
    generate_report,
    run_benchmark,
)
from test_time_compute_infrastructure.mock_llm import ModelSize
from test_time_compute_infrastructure.strategies import StrategyName


class TestCostModel:
    """Verify cost computation."""

    def test_small_model_cheaper_than_large(self) -> None:
        cost_small = compute_cost(ModelSize.SMALL, 10)
        cost_large = compute_cost(ModelSize.LARGE, 10)
        assert cost_small < cost_large

    def test_cost_scales_linearly(self) -> None:
        c1 = compute_cost(ModelSize.SMALL, 1)
        c10 = compute_cost(ModelSize.SMALL, 10)
        assert abs(c10 - c1 * 10) < 1e-9


class TestBenchmarkRunner:
    """Verify benchmark execution."""

    def test_run_benchmark_returns_result(self) -> None:
        result = run_benchmark(StrategyName.BASELINE, ModelSize.SMALL, n_runs=2)
        assert isinstance(result, BenchmarkResult)
        assert result.aggregate.n_evaluations > 0

    def test_run_benchmark_all_scenarios_scored(self) -> None:
        result = run_benchmark(StrategyName.BASELINE, ModelSize.SMALL, n_runs=2)
        assert len(result.scenario_scores) == 6


class TestCostBenefitAnalysis:
    """Verify cost-benefit computation."""

    def test_cost_benefit_sorted_by_efficiency(self) -> None:
        r1 = run_benchmark(StrategyName.BASELINE, ModelSize.SMALL, n_runs=2)
        r2 = run_benchmark(StrategyName.BASELINE, ModelSize.LARGE, n_runs=2)
        points = cost_benefit_analysis([r1, r2])
        assert len(points) == 2
        # Should be sorted by cost efficiency descending
        assert points[0].cost_efficiency >= points[1].cost_efficiency


class TestScalingCurve:
    """Verify scaling curve computation."""

    def test_scaling_curve_returns_points(self) -> None:
        curve = compute_scaling_curve(
            StrategyName.BEST_OF_N,
            ModelSize.SMALL,
            sample_counts=[1, 2, 4],
            n_runs=2,
        )
        assert len(curve) == 3
        assert curve[0].n_samples == 1
        assert curve[2].n_samples == 4

    def test_scaling_curve_rejects_invalid_strategy(self) -> None:
        with pytest.raises(ValueError, match="only supported"):
            compute_scaling_curve(StrategyName.BASELINE, ModelSize.SMALL)


class TestReportGeneration:
    """Verify report output."""

    def test_report_is_nonempty_string(self) -> None:
        r = run_benchmark(StrategyName.BASELINE, ModelSize.SMALL, n_runs=2)
        text = generate_report([r])
        assert len(text) > 100
        assert "Benchmark Report" in text

    def test_report_with_scaling_curves(self) -> None:
        r = run_benchmark(StrategyName.BASELINE, ModelSize.SMALL, n_runs=2)
        from test_time_compute_infrastructure.analysis import ScalingPoint

        curves = {
            "test": [
                ScalingPoint(n_samples=1, mean_composite=0.5, std_composite=0.1),
                ScalingPoint(n_samples=4, mean_composite=0.7, std_composite=0.08),
            ]
        }
        text = generate_report([r], scaling_curves=curves)
        assert "Scaling Curves" in text
