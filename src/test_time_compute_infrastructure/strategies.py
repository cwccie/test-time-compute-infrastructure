"""Test-time compute strategies.

Each strategy takes a scenario and model size, applies a specific
inference-time technique, and returns an enhanced ModelResponse.
The strategies orchestrate multiple calls to the mock LLM backend
to improve response quality beyond a single-shot baseline.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum
from typing import TYPE_CHECKING

from test_time_compute_infrastructure.mock_llm import (
    ModelResponse,
    ModelSize,
    generate_batch,
    generate_response,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from test_time_compute_infrastructure.scenarios import Scenario


class StrategyName(Enum):
    """Supported test-time compute strategies."""

    BASELINE = "baseline"
    BEST_OF_N = "best-of-n"
    MAJORITY_VOTE = "majority-vote"
    SELF_REFINE = "self-refine"
    CHAIN_OF_THOUGHT = "chain-of-thought"
    TREE_OF_THOUGHT = "tree-of-thought"
    COMPOSITE = "composite"


@dataclass
class StrategyResult:
    """Result of applying a test-time compute strategy.

    Attributes:
        strategy: Which strategy was used.
        response: The final (best) response.
        total_samples: Total number of LLM calls made.
        total_latency_ms: Sum of all inference latencies.
        metadata: Strategy-specific metadata.
    """

    strategy: StrategyName
    response: ModelResponse
    total_samples: int
    total_latency_ms: float
    metadata: dict[str, object] | None = None


# ---------------------------------------------------------------------------
# Strategy implementations
# ---------------------------------------------------------------------------


def baseline(
    scenario: Scenario,
    model_size: ModelSize,
) -> StrategyResult:
    """Single-shot baseline -- no test-time compute augmentation."""
    resp = generate_response(scenario, model_size, sample_index=0)
    return StrategyResult(
        strategy=StrategyName.BASELINE,
        response=resp,
        total_samples=1,
        total_latency_ms=resp.latency_ms,
    )


def best_of_n(
    scenario: Scenario,
    model_size: ModelSize,
    n_samples: int = 8,
) -> StrategyResult:
    """Generate N samples and return the one with the highest confidence.

    This exploits variance in generation quality: with enough samples,
    at least one is likely to exceed the mean quality significantly.
    """
    responses = generate_batch(scenario, model_size, n_samples)
    best = max(responses, key=lambda r: r.confidence)
    total_latency = sum(r.latency_ms for r in responses)
    return StrategyResult(
        strategy=StrategyName.BEST_OF_N,
        response=best,
        total_samples=n_samples,
        total_latency_ms=total_latency,
        metadata={"n_samples": n_samples, "best_confidence": best.confidence},
    )


def majority_vote(
    scenario: Scenario,
    model_size: ModelSize,
    n_samples: int = 8,
) -> StrategyResult:
    """Generate N samples and select the most common diagnostic conclusion.

    Responses are clustered by whether they correctly identify the root
    cause (presence of ground-truth keywords). The majority cluster's
    best response is returned.
    """
    responses = generate_batch(scenario, model_size, n_samples)

    # Partition into "correct" (found root cause keywords) and "incorrect"
    correct: list[ModelResponse] = []
    incorrect: list[ModelResponse] = []
    for resp in responses:
        if len(resp.keywords_found) >= len(scenario.keywords) * 0.4:
            correct.append(resp)
        else:
            incorrect.append(resp)

    # Majority wins
    if len(correct) >= len(incorrect):
        winning_pool = correct if correct else responses
    else:
        winning_pool = incorrect

    best = max(winning_pool, key=lambda r: r.confidence)
    # Boost confidence by vote fraction
    vote_fraction = len(correct) / max(len(responses), 1)
    boosted = replace(best, confidence=min(best.confidence + vote_fraction * 0.1, 1.0))

    total_latency = sum(r.latency_ms for r in responses)
    return StrategyResult(
        strategy=StrategyName.MAJORITY_VOTE,
        response=boosted,
        total_samples=n_samples,
        total_latency_ms=total_latency,
        metadata={
            "n_samples": n_samples,
            "correct_votes": len(correct),
            "incorrect_votes": len(incorrect),
            "vote_fraction": vote_fraction,
        },
    )


def self_refine(
    scenario: Scenario,
    model_size: ModelSize,
    rounds: int = 2,
) -> StrategyResult:
    """Generate, critique, and refine the response over multiple rounds.

    Each refinement round adds a quality boost, simulating the model
    improving its answer after reviewing its own critique.
    """
    boost_per_round = 0.12
    total_latency = 0.0
    total_samples = 0

    # Initial generation
    current = generate_response(scenario, model_size, sample_index=0)
    total_latency += current.latency_ms
    total_samples += 1

    for round_idx in range(rounds):
        # Critique pass (counts as one LLM call)
        critique = generate_response(
            scenario,
            model_size,
            sample_index=1000 + round_idx,
            quality_boost=boost_per_round * (round_idx + 1),
        )
        total_latency += critique.latency_ms
        total_samples += 1

        # Refinement pass
        refined = generate_response(
            scenario,
            model_size,
            sample_index=2000 + round_idx,
            quality_boost=boost_per_round * (round_idx + 1),
        )
        total_latency += refined.latency_ms
        total_samples += 1

        # Keep the better of current and refined
        if refined.confidence > current.confidence:
            current = refined

    return StrategyResult(
        strategy=StrategyName.SELF_REFINE,
        response=current,
        total_samples=total_samples,
        total_latency_ms=total_latency,
        metadata={"rounds": rounds, "boost_per_round": boost_per_round},
    )


def chain_of_thought(
    scenario: Scenario,
    model_size: ModelSize,
) -> StrategyResult:
    """Prepend structured reasoning before answering.

    Simulated by adding a quality boost that represents the benefit
    of explicit step-by-step reasoning. Costs only marginally more
    than baseline (longer output, same single call).
    """
    boost = 0.15
    resp = generate_response(scenario, model_size, sample_index=0, quality_boost=boost)
    # CoT adds ~20% latency for longer generation
    adjusted_latency = resp.latency_ms * 1.2
    adjusted = replace(resp, latency_ms=adjusted_latency)
    return StrategyResult(
        strategy=StrategyName.CHAIN_OF_THOUGHT,
        response=adjusted,
        total_samples=1,
        total_latency_ms=adjusted_latency,
        metadata={"quality_boost": boost},
    )


def tree_of_thought(
    scenario: Scenario,
    model_size: ModelSize,
    branching_factor: int = 3,
    depth: int = 2,
) -> StrategyResult:
    """Explore multiple reasoning paths, evaluate, prune, and converge.

    At each depth level, we generate `branching_factor` candidates,
    score them, keep the best, and continue. The final answer benefits
    from having explored a tree of possibilities.
    """
    total_latency = 0.0
    total_samples = 0
    boost_per_level = 0.10

    candidates: list[ModelResponse] = []

    for level in range(depth):
        level_responses: list[ModelResponse] = []
        for branch in range(branching_factor):
            idx = level * 100 + branch
            resp = generate_response(
                scenario,
                model_size,
                sample_index=idx,
                quality_boost=boost_per_level * (level + 1),
            )
            level_responses.append(resp)
            total_latency += resp.latency_ms
            total_samples += 1

        # Prune: keep the best candidate from this level
        best_at_level = max(level_responses, key=lambda r: r.confidence)
        candidates.append(best_at_level)

    # Final selection from all level winners
    best = max(candidates, key=lambda r: r.confidence)
    return StrategyResult(
        strategy=StrategyName.TREE_OF_THOUGHT,
        response=best,
        total_samples=total_samples,
        total_latency_ms=total_latency,
        metadata={
            "branching_factor": branching_factor,
            "depth": depth,
            "candidates_evaluated": total_samples,
        },
    )


def composite(
    scenario: Scenario,
    model_size: ModelSize,
    n_vote_samples: int = 5,
    refine_rounds: int = 1,
) -> StrategyResult:
    """Combine chain-of-thought + majority voting + self-refinement.

    Pipeline:
    1. Chain-of-thought boost on all samples
    2. Majority vote to select consensus
    3. Self-refinement on the winner
    """
    cot_boost = 0.15
    refine_boost = 0.10
    total_latency = 0.0
    total_samples = 0

    # Phase 1: CoT-boosted sampling
    responses = generate_batch(scenario, model_size, n_vote_samples, quality_boost=cot_boost)
    total_latency += sum(r.latency_ms for r in responses) * 1.2  # CoT overhead
    total_samples += n_vote_samples

    # Phase 2: Majority vote selection
    correct = [r for r in responses if len(r.keywords_found) >= len(scenario.keywords) * 0.4]
    pool = correct if correct else responses
    winner = max(pool, key=lambda r: r.confidence)

    # Phase 3: Self-refinement on the winner
    for round_idx in range(refine_rounds):
        refined = generate_response(
            scenario,
            model_size,
            sample_index=5000 + round_idx,
            quality_boost=cot_boost + refine_boost * (round_idx + 1),
        )
        total_latency += refined.latency_ms * 2  # critique + refine
        total_samples += 2
        if refined.confidence > winner.confidence:
            winner = refined

    return StrategyResult(
        strategy=StrategyName.COMPOSITE,
        response=winner,
        total_samples=total_samples,
        total_latency_ms=total_latency,
        metadata={
            "n_vote_samples": n_vote_samples,
            "refine_rounds": refine_rounds,
            "cot_boost": cot_boost,
            "refine_boost": refine_boost,
        },
    )


# ---------------------------------------------------------------------------
# Strategy dispatch
# ---------------------------------------------------------------------------

_STRATEGY_REGISTRY: dict[StrategyName, Callable[..., StrategyResult]] = {
    StrategyName.BASELINE: baseline,
    StrategyName.BEST_OF_N: best_of_n,
    StrategyName.MAJORITY_VOTE: majority_vote,
    StrategyName.SELF_REFINE: self_refine,
    StrategyName.CHAIN_OF_THOUGHT: chain_of_thought,
    StrategyName.TREE_OF_THOUGHT: tree_of_thought,
    StrategyName.COMPOSITE: composite,
}


def run_strategy(
    name: StrategyName,
    scenario: Scenario,
    model_size: ModelSize,
    **kwargs: object,
) -> StrategyResult:
    """Dispatch to a named strategy with optional parameters."""
    fn = _STRATEGY_REGISTRY[name]
    return fn(scenario, model_size, **kwargs)


def list_strategies() -> list[StrategyName]:
    """Return all available strategy names."""
    return list(_STRATEGY_REGISTRY.keys())
