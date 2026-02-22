"""Multi-dimensional scoring engine.

Evaluates mock LLM responses against ground-truth scenario data
across four dimensions: accuracy, reasoning depth, solution
completeness, and time-to-answer.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from test_time_compute_infrastructure.mock_llm import ModelResponse
    from test_time_compute_infrastructure.scenarios import Scenario
    from test_time_compute_infrastructure.strategies import StrategyResult


@dataclass(frozen=True)
class ScoreCard:
    """Evaluation scores for a single response.

    All scores are in [0, 1] except latency_ms which is absolute.

    Attributes:
        accuracy: How correctly the root cause was identified.
        reasoning_depth: Quality and completeness of diagnostic reasoning.
        completeness: How thorough the proposed solution is.
        keyword_recall: Fraction of expected keywords present.
        latency_ms: Total inference time.
        composite_score: Weighted aggregate of the four quality dimensions.
    """

    accuracy: float
    reasoning_depth: float
    completeness: float
    keyword_recall: float
    latency_ms: float
    composite_score: float


# Default dimension weights (sum to 1.0)
DEFAULT_WEIGHTS: dict[str, float] = {
    "accuracy": 0.35,
    "reasoning_depth": 0.25,
    "completeness": 0.25,
    "keyword_recall": 0.15,
}


def _keyword_recall(response: ModelResponse, scenario: Scenario) -> float:
    """Compute keyword recall: fraction of scenario keywords found in the response."""
    if not scenario.keywords:
        return 1.0
    found = sum(1 for kw in scenario.keywords if kw.lower() in response.text.lower())
    return found / len(scenario.keywords)


def _reasoning_depth_score(response: ModelResponse, scenario: Scenario) -> float:
    """Score reasoning depth based on how many diagnostic steps were articulated."""
    total_steps = len(scenario.diagnostic_steps)
    if total_steps == 0:
        return 1.0
    return min(response.reasoning_steps / total_steps, 1.0)


def _accuracy_score(response: ModelResponse, scenario: Scenario) -> float:
    """Score accuracy based on whether the root cause appears in the response."""
    # Check for key phrases from the root cause in the response text
    root_lower = scenario.root_cause.lower()
    resp_lower = response.text.lower()

    # Tokenize root cause into significant phrases (3+ word chunks)
    words = root_lower.split()
    if len(words) <= 3:
        return 1.0 if root_lower in resp_lower else response.confidence * 0.5

    # Check for overlapping trigrams
    trigrams = [" ".join(words[i : i + 3]) for i in range(len(words) - 2)]
    matches = sum(1 for tri in trigrams if tri in resp_lower)
    trigram_recall = matches / max(len(trigrams), 1)

    # Blend trigram match with model confidence
    return 0.6 * trigram_recall + 0.4 * response.confidence


def _completeness_score(response: ModelResponse, scenario: Scenario) -> float:
    """Score solution completeness by checking for solution keywords."""
    sol_lower = scenario.solution.lower()
    resp_lower = response.text.lower()

    sol_words = set(sol_lower.split())
    # Filter to significant words (length > 3)
    significant = {w for w in sol_words if len(w) > 3}
    if not significant:
        return 1.0

    found = sum(1 for w in significant if w in resp_lower)
    return found / len(significant)


def score_response(
    response: ModelResponse,
    scenario: Scenario,
    weights: dict[str, float] | None = None,
) -> ScoreCard:
    """Score a single model response against a scenario.

    Args:
        response: The model's generated response.
        scenario: The ground-truth scenario.
        weights: Optional custom weights for the composite score.

    Returns:
        A ScoreCard with per-dimension and composite scores.
    """
    w = weights or DEFAULT_WEIGHTS

    accuracy = _accuracy_score(response, scenario)
    depth = _reasoning_depth_score(response, scenario)
    completeness = _completeness_score(response, scenario)
    kw_recall = _keyword_recall(response, scenario)

    composite = (
        w["accuracy"] * accuracy
        + w["reasoning_depth"] * depth
        + w["completeness"] * completeness
        + w["keyword_recall"] * kw_recall
    )

    return ScoreCard(
        accuracy=round(accuracy, 4),
        reasoning_depth=round(depth, 4),
        completeness=round(completeness, 4),
        keyword_recall=round(kw_recall, 4),
        latency_ms=round(response.latency_ms, 2),
        composite_score=round(composite, 4),
    )


def score_strategy_result(
    result: StrategyResult,
    scenario: Scenario,
    weights: dict[str, float] | None = None,
) -> ScoreCard:
    """Score a strategy result (convenience wrapper)."""
    return score_response(result.response, scenario, weights)


@dataclass(frozen=True)
class AggregateScores:
    """Aggregated scores across multiple evaluations.

    Attributes:
        mean_accuracy: Mean accuracy across all evaluations.
        mean_depth: Mean reasoning depth.
        mean_completeness: Mean completeness.
        mean_keyword_recall: Mean keyword recall.
        mean_composite: Mean composite score.
        std_composite: Standard deviation of composite score.
        mean_latency_ms: Mean total latency.
        n_evaluations: Number of evaluations aggregated.
    """

    mean_accuracy: float
    mean_depth: float
    mean_completeness: float
    mean_keyword_recall: float
    mean_composite: float
    std_composite: float
    mean_latency_ms: float
    n_evaluations: int


def aggregate_scores(cards: list[ScoreCard]) -> AggregateScores:
    """Compute aggregate statistics over a list of ScoreCards.

    Args:
        cards: List of individual ScoreCard results.

    Returns:
        AggregateScores with means and standard deviation.

    Raises:
        ValueError: If the card list is empty.
    """
    if not cards:
        msg = "Cannot aggregate an empty list of score cards"
        raise ValueError(msg)

    accuracies = [c.accuracy for c in cards]
    depths = [c.reasoning_depth for c in cards]
    completions = [c.completeness for c in cards]
    kw_recalls = [c.keyword_recall for c in cards]
    composites = [c.composite_score for c in cards]
    latencies = [c.latency_ms for c in cards]

    return AggregateScores(
        mean_accuracy=round(float(np.mean(accuracies)), 4),
        mean_depth=round(float(np.mean(depths)), 4),
        mean_completeness=round(float(np.mean(completions)), 4),
        mean_keyword_recall=round(float(np.mean(kw_recalls)), 4),
        mean_composite=round(float(np.mean(composites)), 4),
        std_composite=round(float(np.std(composites)), 4),
        mean_latency_ms=round(float(np.mean(latencies)), 2),
        n_evaluations=len(cards),
    )
