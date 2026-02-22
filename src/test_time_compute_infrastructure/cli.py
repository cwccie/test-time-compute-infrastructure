"""Click CLI for the test-time compute benchmark.

Commands:
    ttc-bench run       -- Run the full benchmark suite
    ttc-bench analyze   -- Analyze pre-computed results from a JSON fixture
    ttc-bench report    -- Generate a summary report
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Any

import click

from test_time_compute_infrastructure.analysis import (
    BenchmarkResult,
    compute_scaling_curve,
    generate_report,
    run_benchmark,
)
from test_time_compute_infrastructure.mock_llm import ModelSize
from test_time_compute_infrastructure.strategies import StrategyName

logger = logging.getLogger(__name__)


def _configure_logging(verbose: bool) -> None:
    """Set up logging based on verbosity flag."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        stream=sys.stderr,
    )


def _strategy_from_str(name: str) -> StrategyName:
    """Convert a CLI strategy string to a StrategyName enum."""
    normalized = name.lower().replace("_", "-")
    for sn in StrategyName:
        if sn.value == normalized:
            return sn
    valid = ", ".join(s.value for s in StrategyName)
    msg = f"Unknown strategy '{name}'. Valid options: {valid}"
    raise click.BadParameter(msg)


def _serialize_benchmark(result: BenchmarkResult) -> dict[str, Any]:
    """Serialize a BenchmarkResult to a JSON-compatible dict."""
    return {
        "strategy": result.strategy.value,
        "model_size": result.model_size.value,
        "aggregate": {
            "mean_accuracy": result.aggregate.mean_accuracy,
            "mean_depth": result.aggregate.mean_depth,
            "mean_completeness": result.aggregate.mean_completeness,
            "mean_keyword_recall": result.aggregate.mean_keyword_recall,
            "mean_composite": result.aggregate.mean_composite,
            "std_composite": result.aggregate.std_composite,
            "mean_latency_ms": result.aggregate.mean_latency_ms,
            "n_evaluations": result.aggregate.n_evaluations,
        },
        "total_cost": result.total_cost,
        "avg_calls": result.avg_calls,
        "scenario_scores": {
            sid: {
                "accuracy": sc.accuracy,
                "reasoning_depth": sc.reasoning_depth,
                "completeness": sc.completeness,
                "keyword_recall": sc.keyword_recall,
                "latency_ms": sc.latency_ms,
                "composite_score": sc.composite_score,
            }
            for sid, sc in result.scenario_scores.items()
        },
    }


@click.group()
@click.version_option(package_name="test-time-compute-infrastructure")
def main() -> None:
    """Test-Time Compute Infrastructure benchmark CLI."""


@main.command()
@click.option(
    "--strategy",
    default=None,
    help="Run a specific strategy (default: all).",
)
@click.option(
    "--samples",
    default=8,
    type=int,
    help="Number of samples for sampling-based strategies.",
)
@click.option(
    "--runs",
    default=10,
    type=int,
    help="Number of evaluation runs per scenario.",
)
@click.option(
    "--output",
    default=None,
    type=click.Path(),
    help="Write JSON results to this file.",
)
@click.option("--verbose", is_flag=True, help="Enable debug logging.")
def run(
    strategy: str | None,
    samples: int,
    runs: int,
    output: str | None,
    verbose: bool,
) -> None:
    """Run the benchmark suite."""
    _configure_logging(verbose)

    strategies_to_run = [_strategy_from_str(strategy)] if strategy else list(StrategyName)

    configs: list[tuple[StrategyName, ModelSize, dict[str, Any]]] = []
    for sn in strategies_to_run:
        # 3B model with strategy
        kwargs: dict[str, Any] = {}
        if sn in (StrategyName.BEST_OF_N, StrategyName.MAJORITY_VOTE):
            kwargs["n_samples"] = samples
        configs.append((sn, ModelSize.SMALL, kwargs))

        # 70B baseline only for BASELINE strategy
        if sn == StrategyName.BASELINE:
            configs.append((sn, ModelSize.LARGE, {}))

    results: list[BenchmarkResult] = []
    for sn, ms, kwargs in configs:
        label = f"{sn.value} ({ms.value})"
        logger.info("Running %s with %d runs per scenario...", label, runs)
        result = run_benchmark(sn, ms, n_runs=runs, **kwargs)
        results.append(result)
        logger.info(
            "  -> composite=%.4f, cost=$%.4f, calls=%.1f",
            result.aggregate.mean_composite,
            result.total_cost,
            result.avg_calls,
        )

    # Serialize
    serialized = [_serialize_benchmark(r) for r in results]

    if output:
        out_path = Path(output)
        out_path.write_text(json.dumps(serialized, indent=2))
        logger.info("Results written to %s", out_path)
    else:
        click.echo(json.dumps(serialized, indent=2))


@main.command()
@click.option(
    "--results",
    required=True,
    type=click.Path(exists=True),
    help="Path to JSON results file.",
)
@click.option("--verbose", is_flag=True, help="Enable debug logging.")
def analyze(results: str, verbose: bool) -> None:
    """Analyze pre-computed benchmark results."""
    _configure_logging(verbose)

    results_path = Path(results)
    data = json.loads(results_path.read_text())

    click.echo(f"Loaded {len(data)} benchmark configurations from {results_path}")
    click.echo("")

    for entry in data:
        agg = entry["aggregate"]
        click.echo(
            f"  {entry['strategy']} ({entry['model_size']}): "
            f"composite={agg['mean_composite']:.4f}, "
            f"accuracy={agg['mean_accuracy']:.4f}, "
            f"cost=${entry['total_cost']:.4f}"
        )

    # Find best 3B and 70B
    small_entries = [e for e in data if e["model_size"] == "3B"]
    large_entries = [e for e in data if e["model_size"] == "70B"]

    if small_entries and large_entries:
        best_small = max(small_entries, key=lambda e: e["aggregate"]["mean_composite"])
        best_large = max(large_entries, key=lambda e: e["aggregate"]["mean_composite"])
        gap = best_large["aggregate"]["mean_composite"] - best_small["aggregate"]["mean_composite"]
        click.echo("")
        click.echo(f"Gap between best 3B ({best_small['strategy']}) and 70B baseline: {gap:+.4f}")


@main.command()
@click.option(
    "--output",
    default=None,
    type=click.Path(),
    help="Write report to this file (default: stdout).",
)
@click.option(
    "--runs",
    default=5,
    type=int,
    help="Number of evaluation runs per scenario.",
)
@click.option(
    "--scaling/--no-scaling",
    default=True,
    help="Include scaling curve analysis.",
)
@click.option("--verbose", is_flag=True, help="Enable debug logging.")
def report(output: str | None, runs: int, scaling: bool, verbose: bool) -> None:
    """Generate a comprehensive benchmark report."""
    _configure_logging(verbose)

    # Run all configurations
    logger.info("Running benchmarks for report generation...")
    results: list[BenchmarkResult] = []

    # 70B baseline
    logger.info("  70B baseline...")
    results.append(run_benchmark(StrategyName.BASELINE, ModelSize.LARGE, n_runs=runs))

    # 3B with each strategy
    for sn in StrategyName:
        kwargs: dict[str, Any] = {}
        if sn in (StrategyName.BEST_OF_N, StrategyName.MAJORITY_VOTE):
            kwargs["n_samples"] = 8
        logger.info("  3B + %s...", sn.value)
        results.append(run_benchmark(sn, ModelSize.SMALL, n_runs=runs, **kwargs))

    # Optional scaling curves
    scaling_curves: dict[str, list[Any]] | None = None
    if scaling:
        logger.info("Computing scaling curves...")
        scaling_curves = {}
        for sn in (StrategyName.BEST_OF_N, StrategyName.MAJORITY_VOTE):
            label = f"3B + {sn.value}"
            logger.info("  %s...", label)
            curve = compute_scaling_curve(sn, ModelSize.SMALL, n_runs=3)
            scaling_curves[label] = curve

    report_text = generate_report(results, scaling_curves)

    if output:
        out_path = Path(output)
        out_path.write_text(report_text)
        logger.info("Report written to %s", out_path)
    else:
        click.echo(report_text)
