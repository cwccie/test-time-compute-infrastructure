"""Tests for the scenario module."""

from __future__ import annotations

from test_time_compute_infrastructure.scenarios import (
    Difficulty,
    format_scenario_prompt,
    get_scenario,
    list_scenarios,
)


class TestScenarioRegistry:
    """Verify the built-in scenario registry."""

    def test_six_scenarios_registered(self) -> None:
        scenarios = list_scenarios()
        assert len(scenarios) == 6

    def test_scenario_ids_are_sequential(self) -> None:
        scenarios = list_scenarios()
        ids = [s.scenario_id for s in scenarios]
        assert ids == ["NET-001", "NET-002", "NET-003", "NET-004", "NET-005", "NET-006"]

    def test_get_scenario_by_id(self) -> None:
        s = get_scenario("NET-001")
        assert s.scenario_id == "NET-001"
        assert "routing loop" in s.title.lower()

    def test_get_scenario_unknown_raises(self) -> None:
        try:
            get_scenario("NET-999")
            raise AssertionError("Expected KeyError")
        except KeyError:
            pass

    def test_all_scenarios_have_diagnostic_steps(self) -> None:
        for s in list_scenarios():
            assert len(s.diagnostic_steps) >= 2, f"{s.scenario_id} has too few steps"

    def test_all_scenarios_have_keywords(self) -> None:
        for s in list_scenarios():
            assert len(s.keywords) >= 3, f"{s.scenario_id} has too few keywords"

    def test_difficulty_distribution(self) -> None:
        scenarios = list_scenarios()
        difficulties = [s.difficulty for s in scenarios]
        assert Difficulty.EASY in difficulties
        assert Difficulty.MEDIUM in difficulties
        assert Difficulty.HARD in difficulties


class TestScenarioPrompt:
    """Verify prompt formatting."""

    def test_prompt_contains_scenario_id(self) -> None:
        s = get_scenario("NET-003")
        prompt = format_scenario_prompt(s)
        assert "NET-003" in prompt

    def test_prompt_contains_description(self) -> None:
        s = get_scenario("NET-002")
        prompt = format_scenario_prompt(s)
        assert "IPsec" in prompt or "VPN" in prompt
