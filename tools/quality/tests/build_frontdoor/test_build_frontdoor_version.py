"""The front door reports the code version and the benchmark version, each from its one file."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from kamerton_build import cli


def test_should_name_both_versions_when_the_version_files_are_read(tmp_path: Path) -> None:
    # Given: a checkout's VERSION file and its benchmark definition
    (tmp_path / "VERSION").write_text("0.1.0\n", encoding="utf-8")
    definition = tmp_path / cli.BENCHMARK_DEFINITION
    definition.parent.mkdir(parents=True)
    definition.write_text(json.dumps({"benchmark_version": "v1"}), encoding="utf-8")
    # When: the version text is made
    text = cli.version_text(tmp_path)
    # Then: it names the code version and the benchmark version
    assert text == "kamerton 0.1.0, benchmark v1"


def test_should_print_the_checkout_versions_when_version_is_asked(
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Given: this checkout's front door
    # When: --version is given without a verb
    with pytest.raises(SystemExit) as stopped:
        cli.main(["--version"])
    # Then: it prints this checkout's versions and exits successfully
    assert stopped.value.code == 0
    assert capsys.readouterr().out == cli.version_text(cli.CHECKOUT) + "\n"
