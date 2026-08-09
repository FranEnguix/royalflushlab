"""CLI shell tests: help, version, aliases, argument parsing, exit codes."""

from __future__ import annotations

from typer.testing import CliRunner

from royalflushlab import __version__
from royalflushlab.cli import app

runner = CliRunner()


def test_root_help_exits_zero() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "init" in result.output
    assert "expand" in result.output
    assert "run" in result.output
    assert "start" in result.output
    assert "gen-graph" in result.output
    assert "analyze" in result.output


def test_version_flag_prints_version_and_exits_zero() -> None:
    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0
    assert __version__ in result.output


def test_no_args_shows_help() -> None:
    # Click's no_args_is_help prints usage and exits 2 (missing-command exit),
    # rather than 0; the important behavior is that help text is shown, not a
    # traceback or an "unknown command" error.
    result = runner.invoke(app, [])
    assert "Usage" in result.output


def test_init_command_help_exits_zero() -> None:
    result = runner.invoke(app, ["init", "--help"])
    assert result.exit_code == 0
    assert "--force" in result.output


def test_expand_command_help_exits_zero() -> None:
    result = runner.invoke(app, ["expand", "--help"])
    assert result.exit_code == 0
    assert "--grid" in result.output
    assert "--skip-invalid" in result.output


def test_run_command_help_exits_zero() -> None:
    result = runner.invoke(app, ["run", "--help"])
    assert result.exit_code == 0
    assert "--queue" in result.output


def test_start_command_help_exits_zero() -> None:
    result = runner.invoke(app, ["start", "--help"])
    assert result.exit_code == 0
    assert "--grid" in result.output


def test_gen_graph_command_help_exits_zero() -> None:
    result = runner.invoke(app, ["gen-graph", "--help"])
    assert result.exit_code == 0
    assert "--topology" in result.output
    assert "--num-agents" in result.output


def test_analyze_command_help_exits_zero() -> None:
    result = runner.invoke(app, ["analyze", "--help"])
    assert result.exit_code == 0
    assert "--project" in result.output
    assert "--analysis-seed" in result.output


def test_expand_missing_required_grid_option_fails() -> None:
    result = runner.invoke(app, ["expand"])
    assert result.exit_code != 0


def test_start_missing_required_grid_option_fails() -> None:
    result = runner.invoke(app, ["start"])
    assert result.exit_code != 0


def test_gen_graph_missing_required_options_fails() -> None:
    result = runner.invoke(app, ["gen-graph"])
    assert result.exit_code != 0


def test_analyze_missing_required_project_option_fails() -> None:
    result = runner.invoke(app, ["analyze"])
    assert result.exit_code != 0


def test_invalid_top_level_option_fails() -> None:
    result = runner.invoke(app, ["--not-a-real-option"])
    assert result.exit_code != 0


def test_invalid_subcommand_fails() -> None:
    result = runner.invoke(app, ["not-a-real-command"])
    assert result.exit_code != 0
