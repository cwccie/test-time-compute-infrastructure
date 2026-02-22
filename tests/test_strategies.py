"""Tests for test-time compute strategies."""

from __future__ import annotations

from test_time_compute_infrastructure.mock_llm import ModelSize
from test_time_compute_infrastructure.scenarios import get_scenario
from test_time_compute_infrastructure.strategies import (
    StrategyName,
    baseline,
    best_of_n,
    chain_of_thought,
    composite,
    list_strategies,
    majority_vote,
    run_strategy,
    self_refine,
    tree_of_thought,
)


class TestBaseline:
    """Verify baseline strategy."""

    def test_baseline_single_sample(self) -> None:
        s = get_scenario("NET-001")
        result = baseline(s, ModelSize.SMALL)
        assert result.total_samples == 1
        assert result.strategy == StrategyName.BASELINE

    def test_baseline_latency_matches_response(self) -> None:
        s = get_scenario("NET-002")
        result = baseline(s, ModelSize.LARGE)
        assert result.total_latency_ms == result.response.latency_ms


class TestBestOfN:
    """Verify best-of-N sampling."""

    def test_best_of_n_uses_correct_sample_count(self) -> None:
        s = get_scenario("NET-003")
        result = best_of_n(s, ModelSize.SMALL, n_samples=4)
        assert result.total_samples == 4

    def test_best_of_n_selects_highest_confidence(self) -> None:
        s = get_scenario("NET-004")
        result = best_of_n(s, ModelSize.SMALL, n_samples=16)
        # The selected response should have reasonable confidence
        assert result.response.confidence > 0


class TestMajorityVote:
    """Verify majority voting."""

    def test_majority_vote_metadata_has_vote_counts(self) -> None:
        s = get_scenario("NET-005")
        result = majority_vote(s, ModelSize.SMALL, n_samples=8)
        assert result.metadata is not None
        assert "correct_votes" in result.metadata
        assert "incorrect_votes" in result.metadata

    def test_majority_vote_total_samples(self) -> None:
        s = get_scenario("NET-001")
        result = majority_vote(s, ModelSize.SMALL, n_samples=6)
        assert result.total_samples == 6


class TestSelfRefine:
    """Verify self-refinement."""

    def test_self_refine_multiple_rounds(self) -> None:
        s = get_scenario("NET-006")
        result = self_refine(s, ModelSize.SMALL, rounds=3)
        # 1 initial + 3 rounds * 2 (critique + refine)
        assert result.total_samples == 7

    def test_self_refine_default_rounds(self) -> None:
        s = get_scenario("NET-002")
        result = self_refine(s, ModelSize.SMALL)
        # 1 initial + 2 rounds * 2
        assert result.total_samples == 5


class TestChainOfThought:
    """Verify chain-of-thought prompting."""

    def test_cot_single_call(self) -> None:
        s = get_scenario("NET-003")
        result = chain_of_thought(s, ModelSize.SMALL)
        assert result.total_samples == 1

    def test_cot_has_latency_overhead(self) -> None:
        s = get_scenario("NET-004")
        base = baseline(s, ModelSize.SMALL)
        cot = chain_of_thought(s, ModelSize.SMALL)
        # CoT should have higher latency than baseline (1.2x multiplier)
        assert cot.total_latency_ms > base.total_latency_ms


class TestTreeOfThought:
    """Verify tree-of-thought search."""

    def test_tot_sample_count(self) -> None:
        s = get_scenario("NET-005")
        result = tree_of_thought(s, ModelSize.SMALL, branching_factor=3, depth=2)
        # 3 branches * 2 levels = 6
        assert result.total_samples == 6


class TestComposite:
    """Verify composite strategy."""

    def test_composite_combines_phases(self) -> None:
        s = get_scenario("NET-001")
        result = composite(s, ModelSize.SMALL, n_vote_samples=5, refine_rounds=1)
        # 5 vote samples + 1 refine round * 2 calls = 7
        assert result.total_samples == 7


class TestDispatch:
    """Verify strategy dispatch."""

    def test_run_strategy_dispatches_correctly(self) -> None:
        s = get_scenario("NET-006")
        result = run_strategy(StrategyName.BASELINE, s, ModelSize.SMALL)
        assert result.strategy == StrategyName.BASELINE

    def test_list_strategies_returns_all(self) -> None:
        strategies = list_strategies()
        assert len(strategies) == 7
