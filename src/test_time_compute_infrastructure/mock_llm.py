"""Mock LLM backends simulating 3B and 70B model behavior.

These backends produce deterministic responses whose quality varies by
model size and scenario difficulty. No actual model inference is performed;
instead, response quality is sampled from calibrated distributions so that
benchmarks are reproducible without GPU hardware.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from enum import Enum

import numpy as np

from test_time_compute_infrastructure.scenarios import Difficulty, Scenario


class ModelSize(Enum):
    """Simulated model parameter count."""

    SMALL = "3B"
    LARGE = "70B"


@dataclass
class ModelResponse:
    """A single response from the mock LLM.

    Attributes:
        text: The generated diagnosis text.
        keywords_found: Keywords from the scenario that appear in the response.
        reasoning_steps: Number of explicit reasoning steps in the response.
        confidence: Self-reported confidence score (0-1).
        latency_ms: Simulated inference latency in milliseconds.
        model_size: Which model produced this response.
        seed: Random seed used for this generation.
    """

    text: str
    keywords_found: list[str] = field(default_factory=list)
    reasoning_steps: int = 0
    confidence: float = 0.0
    latency_ms: float = 0.0
    model_size: ModelSize = ModelSize.SMALL
    seed: int = 0


# ---------------------------------------------------------------------------
# Quality profiles per (model_size, difficulty)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class QualityProfile:
    """Statistical profile for response quality.

    Each attribute is the mean of a truncated normal distribution
    (clipped to [0, 1]) from which per-response scores are sampled.
    """

    accuracy_mean: float
    accuracy_std: float
    depth_mean: float
    depth_std: float
    completeness_mean: float
    completeness_std: float
    keyword_recall_mean: float
    keyword_recall_std: float
    latency_base_ms: float
    latency_jitter_ms: float


_QUALITY_PROFILES: dict[tuple[ModelSize, Difficulty], QualityProfile] = {
    # -- 3B model --
    (ModelSize.SMALL, Difficulty.EASY): QualityProfile(
        accuracy_mean=0.60,
        accuracy_std=0.15,
        depth_mean=0.55,
        depth_std=0.12,
        completeness_mean=0.55,
        completeness_std=0.14,
        keyword_recall_mean=0.50,
        keyword_recall_std=0.15,
        latency_base_ms=120.0,
        latency_jitter_ms=30.0,
    ),
    (ModelSize.SMALL, Difficulty.MEDIUM): QualityProfile(
        accuracy_mean=0.45,
        accuracy_std=0.15,
        depth_mean=0.48,
        depth_std=0.13,
        completeness_mean=0.42,
        completeness_std=0.14,
        keyword_recall_mean=0.40,
        keyword_recall_std=0.15,
        latency_base_ms=150.0,
        latency_jitter_ms=40.0,
    ),
    (ModelSize.SMALL, Difficulty.HARD): QualityProfile(
        accuracy_mean=0.30,
        accuracy_std=0.12,
        depth_mean=0.35,
        depth_std=0.10,
        completeness_mean=0.28,
        completeness_std=0.11,
        keyword_recall_mean=0.25,
        keyword_recall_std=0.12,
        latency_base_ms=180.0,
        latency_jitter_ms=50.0,
    ),
    # -- 70B model --
    (ModelSize.LARGE, Difficulty.EASY): QualityProfile(
        accuracy_mean=0.92,
        accuracy_std=0.06,
        depth_mean=0.90,
        depth_std=0.05,
        completeness_mean=0.88,
        completeness_std=0.07,
        keyword_recall_mean=0.85,
        keyword_recall_std=0.08,
        latency_base_ms=800.0,
        latency_jitter_ms=100.0,
    ),
    (ModelSize.LARGE, Difficulty.MEDIUM): QualityProfile(
        accuracy_mean=0.82,
        accuracy_std=0.08,
        depth_mean=0.85,
        depth_std=0.07,
        completeness_mean=0.80,
        completeness_std=0.09,
        keyword_recall_mean=0.78,
        keyword_recall_std=0.10,
        latency_base_ms=900.0,
        latency_jitter_ms=120.0,
    ),
    (ModelSize.LARGE, Difficulty.HARD): QualityProfile(
        accuracy_mean=0.72,
        accuracy_std=0.10,
        depth_mean=0.78,
        depth_std=0.09,
        completeness_mean=0.70,
        completeness_std=0.11,
        keyword_recall_mean=0.68,
        keyword_recall_std=0.12,
        latency_base_ms=1100.0,
        latency_jitter_ms=150.0,
    ),
}


def get_quality_profile(model_size: ModelSize, difficulty: Difficulty) -> QualityProfile:
    """Look up the quality profile for a model size and difficulty pair."""
    return _QUALITY_PROFILES[(model_size, difficulty)]


# ---------------------------------------------------------------------------
# Response generation
# ---------------------------------------------------------------------------


def _deterministic_seed(scenario_id: str, model_size: ModelSize, sample_index: int) -> int:
    """Produce a deterministic seed from scenario, model, and sample index."""
    raw = f"{scenario_id}:{model_size.value}:{sample_index}"
    return int(hashlib.sha256(raw.encode()).hexdigest()[:8], 16)


def _sample_quality(rng: np.random.Generator, profile: QualityProfile) -> dict[str, float]:
    """Sample quality scores from a profile, clipped to [0, 1]."""
    return {
        "accuracy": float(np.clip(rng.normal(profile.accuracy_mean, profile.accuracy_std), 0, 1)),
        "depth": float(np.clip(rng.normal(profile.depth_mean, profile.depth_std), 0, 1)),
        "completeness": float(
            np.clip(rng.normal(profile.completeness_mean, profile.completeness_std), 0, 1)
        ),
        "keyword_recall": float(
            np.clip(rng.normal(profile.keyword_recall_mean, profile.keyword_recall_std), 0, 1)
        ),
    }


def _select_keywords(
    rng: np.random.Generator,
    keywords: tuple[str, ...],
    recall: float,
) -> list[str]:
    """Select a subset of scenario keywords based on recall probability."""
    return [kw for kw in keywords if rng.random() < recall]


def _build_response_text(
    scenario: Scenario,
    quality: dict[str, float],
    found_keywords: list[str],
    model_size: ModelSize,
) -> str:
    """Construct a synthetic response text reflecting the sampled quality."""
    lines: list[str] = []
    lines.append(f"Diagnosis for {scenario.scenario_id}: {scenario.title}")
    lines.append("")

    # Reasoning depth determines how many diagnostic steps we articulate
    n_steps = max(1, int(quality["depth"] * len(scenario.diagnostic_steps)))
    for step in scenario.diagnostic_steps[:n_steps]:
        lines.append(f"Step: {step.command}")
        lines.append(f"  Expected: {step.expected_output}")
        lines.append(f"  Rationale: {step.explanation}")
        lines.append("")

    # Root cause -- accuracy determines whether we get it right
    if quality["accuracy"] > 0.5:
        lines.append(f"Root cause: {scenario.root_cause}")
    else:
        lines.append("Root cause: Unable to determine with confidence.")

    lines.append("")

    # Solution -- completeness determines how much detail
    if quality["completeness"] > 0.5:
        lines.append(f"Recommended solution: {scenario.solution}")
    else:
        lines.append("Recommended solution: Further investigation needed.")

    if found_keywords:
        lines.append("")
        lines.append(f"Key indicators: {', '.join(found_keywords)}")

    return "\n".join(lines)


def generate_response(
    scenario: Scenario,
    model_size: ModelSize,
    sample_index: int = 0,
    quality_boost: float = 0.0,
) -> ModelResponse:
    """Generate a mock LLM response for a scenario.

    Args:
        scenario: The network troubleshooting scenario.
        model_size: Simulated model size (3B or 70B).
        sample_index: Index for deterministic seed variation.
        quality_boost: Additive boost to all quality means (for strategy effects).

    Returns:
        A ModelResponse with sampled quality metrics.
    """
    seed = _deterministic_seed(scenario.scenario_id, model_size, sample_index)
    rng = np.random.default_rng(seed)
    profile = get_quality_profile(model_size, scenario.difficulty)

    # Apply quality boost (capped at profile mean + boost, still clipped to [0,1])
    boosted = QualityProfile(
        accuracy_mean=min(profile.accuracy_mean + quality_boost, 0.98),
        accuracy_std=profile.accuracy_std,
        depth_mean=min(profile.depth_mean + quality_boost, 0.98),
        depth_std=profile.depth_std,
        completeness_mean=min(profile.completeness_mean + quality_boost, 0.98),
        completeness_std=profile.completeness_std,
        keyword_recall_mean=min(profile.keyword_recall_mean + quality_boost, 0.98),
        keyword_recall_std=profile.keyword_recall_std,
        latency_base_ms=profile.latency_base_ms,
        latency_jitter_ms=profile.latency_jitter_ms,
    )

    quality = _sample_quality(rng, boosted)
    found_keywords = _select_keywords(rng, scenario.keywords, quality["keyword_recall"])
    text = _build_response_text(scenario, quality, found_keywords, model_size)

    n_steps = max(1, int(quality["depth"] * len(scenario.diagnostic_steps)))
    latency = max(10.0, rng.normal(boosted.latency_base_ms, boosted.latency_jitter_ms))

    return ModelResponse(
        text=text,
        keywords_found=found_keywords,
        reasoning_steps=n_steps,
        confidence=quality["accuracy"],
        latency_ms=float(latency),
        model_size=model_size,
        seed=seed,
    )


def generate_batch(
    scenario: Scenario,
    model_size: ModelSize,
    n_samples: int,
    quality_boost: float = 0.0,
) -> list[ModelResponse]:
    """Generate multiple responses for a scenario (for sampling strategies).

    Args:
        scenario: The network troubleshooting scenario.
        model_size: Simulated model size.
        n_samples: Number of independent samples to generate.
        quality_boost: Additive quality boost (for strategy effects).

    Returns:
        List of ModelResponse objects.
    """
    return [
        generate_response(scenario, model_size, sample_index=i, quality_boost=quality_boost)
        for i in range(n_samples)
    ]
