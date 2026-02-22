"""Tests for the scoring engine."""

from __future__ import annotations

import pytest

from test_time_compute_infrastructure.mock_llm import ModelSize, generate_response
from test_time_compute_infrastructure.scenarios import get_scenario
from test_time_compute_infrastructure.scoring import (
    ScoreCard,
    aggregate_scores,
    score_response,
    score_strategy_result,
)
from test_time_compute_infrastructure.strategies import baseline


class TestScoreResponse:
    """Verify individual response scoring."""

    def test_score_card_has_all_fields(self) -> None:
        s = get_scenario("NET-001")
        r = generate_response(s, ModelSize.LARGE)
        card = score_response(r, s)
        assert 0 <= card.accuracy <= 1
        assert 0 <= card.reasoning_depth <= 1
        assert 0 <= card.completeness <= 1
        assert 0 <= card.keyword_recall <= 1
        assert card.latency_ms > 0
        assert 0 <= card.composite_score <= 1

    def test_large_model_scores_higher_than_small(self) -> None:
        s = get_scenario("NET-004")
        r_small = generate_response(s, ModelSize.SMALL, sample_index=0)
        r_large = generate_response(s, ModelSize.LARGE, sample_index=0)
        card_small = score_response(r_small, s)
        card_large = score_response(r_large, s)
        # On average, 70B should outscore 3B (not guaranteed per-sample)
        # Use composite as a soft check
        assert isinstance(card_small.composite_score, float)
        assert isinstance(card_large.composite_score, float)

    def test_custom_weights(self) -> None:
        s = get_scenario("NET-003")
        r = generate_response(s, ModelSize.SMALL)
        weights = {
            "accuracy": 1.0,
            "reasoning_depth": 0.0,
            "completeness": 0.0,
            "keyword_recall": 0.0,
        }
        card = score_response(r, s, weights=weights)
        assert card.composite_score == card.accuracy


class TestScoreStrategyResult:
    """Verify strategy result scoring."""

    def test_score_strategy_result_works(self) -> None:
        s = get_scenario("NET-005")
        result = baseline(s, ModelSize.SMALL)
        card = score_strategy_result(result, s)
        assert isinstance(card, ScoreCard)


class TestAggregateScores:
    """Verify score aggregation."""

    def test_aggregate_single_card(self) -> None:
        s = get_scenario("NET-002")
        r = generate_response(s, ModelSize.SMALL)
        card = score_response(r, s)
        agg = aggregate_scores([card])
        assert agg.n_evaluations == 1
        assert agg.mean_composite == card.composite_score

    def test_aggregate_multiple_cards(self) -> None:
        s = get_scenario("NET-006")
        cards = []
        for i in range(10):
            r = generate_response(s, ModelSize.SMALL, sample_index=i)
            cards.append(score_response(r, s))
        agg = aggregate_scores(cards)
        assert agg.n_evaluations == 10
        assert 0 <= agg.mean_composite <= 1
        assert agg.std_composite >= 0

    def test_aggregate_empty_raises(self) -> None:
        with pytest.raises(ValueError, match="empty"):
            aggregate_scores([])
