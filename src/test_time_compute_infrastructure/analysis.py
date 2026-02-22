"""Cost-benefit analysis and scaling curve computation.

Provides functions to compare strategies on a cost-vs-accuracy basis,
compute scaling curves (accuracy as a function of compute budget),
and summarize findings into structured reports.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from test_time_compute_infrastructure.mock_llm import ModelSize
from test_time_compute_infrastructure.scenarios import Scenario, list_scenarios
from test_time_compute_infrastructure.scoring import (
    AggregateScores,
    ScoreCard,
    aggregate_scores,
    score_strategy_result,
)
from test_time_compute_infrastructure.strategies import (
    StrategyName,
    run_strategy,
)

# ---------------------------------------------------------------------------
# Cost model
# ---------------------------------------------------------------------------

# Relative cost per inference call by model size
_COST_PER_CALL: dict[ModelSize, float] = {
    ModelSize.SMALL: 0.003,  # $0.003 per 3B call (hypothetical)
    ModelSize.LARGE: 0.06,  # $0.06 per 70B call (hypothetical)
}


@dataclass(frozen=True)
class CostBenefitPoint:
    """A single point on the cost-benefit curve.

    Attributes:
        strategy: Strategy name.
        model_size: Model used.
        mean_composite: Mean composite score.
        std_composite: Standard deviation of composite score.
        mean_latency_ms: Mean total latency.
        total_cost: Estimated cost per evaluation.
        cost_efficiency: Composite score per dollar.
        n_calls: Average number of LLM calls per evaluation.
    """

    strategy: StrategyName
    model_size: ModelSize
    mean_composite: float
    std_composite: float
    mean_latency_ms: float
    total_cost: float
    cost_efficiency: float
    n_calls: float


def compute_cost(model_size: ModelSize, n_calls: int) -> float:
    """Compute the estimated dollar cost for a given number of LLM calls."""
    return _COST_PER_CALL[model_size] * n_calls


# ---------------------------------------------------------------------------
# Benchmark runner
# ---------------------------------------------------------------------------


@dataclass
class BenchmarkResult:
    """Full benchmark result for one (strategy, model) configuration.

    Attributes:
        strategy: Strategy used.
        model_size: Model size.
        scenario_scores: Per-scenario score cards.
        aggregate: Aggregated scores across all scenarios.
        total_cost: Estimated total cost.
        avg_calls: Average number of LLM calls per scenario.
    """

    strategy: StrategyName
    model_size: ModelSize
    scenario_scores: dict[str, ScoreCard]
    aggregate: AggregateScores
    total_cost: float
    avg_calls: float


def run_benchmark(
    strategy_name: StrategyName,
    model_size: ModelSize,
    scenarios: list[Scenario] | None = None,
    n_runs: int = 10,
    **strategy_kwargs: object,
) -> BenchmarkResult:
    """Run a strategy across all scenarios multiple times and aggregate.

    Args:
        strategy_name: Which strategy to evaluate.
        model_size: Which model size to simulate.
        scenarios: Scenarios to evaluate (defaults to all registered).
        n_runs: Number of evaluation runs per scenario (for variance estimation).
        **strategy_kwargs: Extra arguments passed to the strategy function.

    Returns:
        BenchmarkResult with per-scenario and aggregate scores.
    """
    if scenarios is None:
        scenarios = list_scenarios()

    all_cards: list[ScoreCard] = []
    scenario_best: dict[str, ScoreCard] = {}
    total_calls = 0

    for scenario in scenarios:
        scenario_cards: list[ScoreCard] = []
        for _ in range(n_runs):
            result = run_strategy(strategy_name, scenario, model_size, **strategy_kwargs)
            card = score_strategy_result(result, scenario)
            scenario_cards.append(card)
            total_calls += result.total_samples

        # Store the mean card for this scenario
        aggregate_scores(scenario_cards)
        best_card = max(scenario_cards, key=lambda c: c.composite_score)
        scenario_best[scenario.scenario_id] = best_card
        all_cards.extend(scenario_cards)

    overall = aggregate_scores(all_cards)
    n_total = len(scenarios) * n_runs
    avg_calls = total_calls / max(n_total, 1)
    cost = compute_cost(model_size, total_calls) / max(n_total, 1)

    return BenchmarkResult(
        strategy=strategy_name,
        model_size=model_size,
        scenario_scores=scenario_best,
        aggregate=overall,
        total_cost=round(cost, 6),
        avg_calls=round(avg_calls, 1),
    )


# ---------------------------------------------------------------------------
# Cost-benefit analysis
# ---------------------------------------------------------------------------


def cost_benefit_analysis(
    results: list[BenchmarkResult],
) -> list[CostBenefitPoint]:
    """Compute cost-benefit points for a set of benchmark results.

    Args:
        results: List of BenchmarkResult from different configurations.

    Returns:
        List of CostBenefitPoint sorted by cost efficiency (descending).
    """
    points: list[CostBenefitPoint] = []
    for r in results:
        efficiency = r.aggregate.mean_composite / max(r.total_cost, 1e-9)
        points.append(
            CostBenefitPoint(
                strategy=r.strategy,
                model_size=r.model_size,
                mean_composite=r.aggregate.mean_composite,
                std_composite=r.aggregate.std_composite,
                mean_latency_ms=r.aggregate.mean_latency_ms,
                total_cost=r.total_cost,
                cost_efficiency=round(efficiency, 2),
                n_calls=r.avg_calls,
            )
        )
    return sorted(points, key=lambda p: p.cost_efficiency, reverse=True)


# ---------------------------------------------------------------------------
# Scaling curves
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ScalingPoint:
    """A single point on a scaling curve.

    Attributes:
        n_samples: Number of samples (compute budget).
        mean_composite: Mean composite score at this budget.
        std_composite: Standard deviation.
    """

    n_samples: int
    mean_composite: float
    std_composite: float


def compute_scaling_curve(
    strategy_name: StrategyName,
    model_size: ModelSize,
    sample_counts: list[int] | None = None,
    n_runs: int = 5,
) -> list[ScalingPoint]:
    """Compute how accuracy scales with compute budget for best-of-N or majority vote.

    Only applicable to strategies that accept an n_samples parameter.

    Args:
        strategy_name: Must be BEST_OF_N or MAJORITY_VOTE.
        model_size: Model size to simulate.
        sample_counts: List of N values to evaluate.
        n_runs: Runs per sample count for variance estimation.

    Returns:
        List of ScalingPoint ordered by n_samples.
    """
    if sample_counts is None:
        sample_counts = [1, 2, 4, 8, 16, 32]

    if strategy_name not in (StrategyName.BEST_OF_N, StrategyName.MAJORITY_VOTE):
        msg = f"Scaling curves only supported for BEST_OF_N and MAJORITY_VOTE, got {strategy_name}"
        raise ValueError(msg)

    points: list[ScalingPoint] = []
    scenarios = list_scenarios()

    for n in sample_counts:
        all_composites: list[float] = []
        for scenario in scenarios:
            for _ in range(n_runs):
                result = run_strategy(strategy_name, scenario, model_size, n_samples=n)
                card = score_strategy_result(result, scenario)
                all_composites.append(card.composite_score)

        points.append(
            ScalingPoint(
                n_samples=n,
                mean_composite=round(float(np.mean(all_composites)), 4),
                std_composite=round(float(np.std(all_composites)), 4),
            )
        )

    return points


# ---------------------------------------------------------------------------
# Report generation
# ---------------------------------------------------------------------------


def generate_report(
    results: list[BenchmarkResult],
    scaling_curves: dict[str, list[ScalingPoint]] | None = None,
) -> str:
    """Generate a plain-text summary report from benchmark results.

    Args:
        results: List of benchmark results to summarize.
        scaling_curves: Optional scaling curve data keyed by label.

    Returns:
        Formatted report string.
    """
    lines: list[str] = []
    lines.append("=" * 72)
    lines.append("Test-Time Compute Infrastructure -- Benchmark Report")
    lines.append("=" * 72)
    lines.append("")

    # Summary table
    lines.append("Configuration Summary")
    lines.append("-" * 72)
    header = (
        f"{'Strategy':<20} {'Model':<6} {'Accuracy':>8} {'Depth':>8} "
        f"{'Complete':>8} {'Composite':>10} {'Cost($)':>8} {'Calls':>6}"
    )
    lines.append(header)
    lines.append("-" * 72)

    for r in sorted(results, key=lambda x: x.aggregate.mean_composite, reverse=True):
        line = (
            f"{r.strategy.value:<20} {r.model_size.value:<6} "
            f"{r.aggregate.mean_accuracy:>8.4f} {r.aggregate.mean_depth:>8.4f} "
            f"{r.aggregate.mean_completeness:>8.4f} {r.aggregate.mean_composite:>10.4f} "
            f"{r.total_cost:>8.4f} {r.avg_calls:>6.1f}"
        )
        lines.append(line)

    lines.append("")

    # Cost-benefit ranking
    cb_points = cost_benefit_analysis(results)
    lines.append("Cost-Benefit Ranking (composite score per dollar)")
    lines.append("-" * 72)
    for i, pt in enumerate(cb_points, 1):
        lines.append(
            f"  {i}. {pt.strategy.value} ({pt.model_size.value}) -- "
            f"efficiency: {pt.cost_efficiency:.1f}, "
            f"composite: {pt.mean_composite:.4f}, "
            f"cost: ${pt.total_cost:.4f}"
        )
    lines.append("")

    # Scaling curves
    if scaling_curves:
        lines.append("Scaling Curves")
        lines.append("-" * 72)
        for label, curve in scaling_curves.items():
            lines.append(f"  {label}:")
            for pt in curve:
                bar_len = int(pt.mean_composite * 40)
                bar = "#" * bar_len
                lines.append(
                    f"    N={pt.n_samples:>3}: {pt.mean_composite:.4f} "
                    f"(+/- {pt.std_composite:.4f}) |{bar}"
                )
            lines.append("")

    # Key finding
    if results:
        best_small = max(
            (r for r in results if r.model_size == ModelSize.SMALL),
            key=lambda r: r.aggregate.mean_composite,
            default=None,
        )
        best_large = max(
            (r for r in results if r.model_size == ModelSize.LARGE),
            key=lambda r: r.aggregate.mean_composite,
            default=None,
        )
        if best_small and best_large:
            gap = best_large.aggregate.mean_composite - best_small.aggregate.mean_composite
            cost_ratio = best_large.total_cost / max(best_small.total_cost, 1e-9)
            lines.append("Key Finding")
            lines.append("-" * 72)
            lines.append(
                f"  Best 3B config ({best_small.strategy.value}) vs "
                f"70B baseline ({best_large.strategy.value}):"
            )
            lines.append(f"    Composite gap: {gap:+.4f}")
            lines.append(f"    Cost ratio: {cost_ratio:.1f}x")
            lines.append(
                f"    The 3B + {best_small.strategy.value} strategy achieves "
                f"{best_small.aggregate.mean_composite:.1%} of the composite score "
                f"at {1 / max(cost_ratio, 1e-9):.1%} of the cost."
            )

    lines.append("")
    lines.append("=" * 72)
    return "\n".join(lines)
