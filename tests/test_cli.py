"""Tests for the CLI module."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from click.testing import CliRunner

from test_time_compute_infrastructure.cli import main


class TestCLIRun:
    """Verify the run command."""

    def test_run_baseline_only(self) -> None:
        runner = CliRunner()
        result = runner.invoke(main, ["run", "--strategy", "baseline", "--runs", "2"])
        assert result.exit_code == 0
        data = json.loads(result.output)
        assert isinstance(data, list)
        assert len(data) >= 1

    def test_run_with_output_file(self) -> None:
        runner = CliRunner()
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            out_path = f.name
        result = runner.invoke(
            main,
            ["run", "--strategy", "best-of-n", "--runs", "2", "--output", out_path],
        )
        assert result.exit_code == 0
        data = json.loads(Path(out_path).read_text())
        assert isinstance(data, list)
        Path(out_path).unlink()


class TestCLIAnalyze:
    """Verify the analyze command."""

    def test_analyze_fixture(self) -> None:
        fixture_path = Path(__file__).parent.parent / "fixtures" / "precomputed_results.json"
        if not fixture_path.exists():
            return  # skip if fixture not available
        runner = CliRunner()
        result = runner.invoke(main, ["analyze", "--results", str(fixture_path)])
        assert result.exit_code == 0
        assert "composite" in result.output.lower()


class TestCLIReport:
    """Verify the report command."""

    def test_report_no_scaling(self) -> None:
        runner = CliRunner()
        result = runner.invoke(main, ["report", "--runs", "2", "--no-scaling"])
        assert result.exit_code == 0
        assert "Benchmark Report" in result.output
