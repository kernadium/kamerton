"""A .NET build leaves a stamp; plan preparation refuses outputs the stamp does not vouch for."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

import pytest
from kamerton_benchmark.forward_session import route_outputs
from kamerton_benchmark.jsonio import BenchmarkError, JsonObject
from kamerton_benchmark.runtime import build_stamp, source_binding
from kamerton_build import dotnet_stamp

if TYPE_CHECKING:
    from kamerton_quality.gate_execution import GateRow

_ENGINE = "dotnet_educational"
_BUILT_TREE = "a" * 40
_OTHER_TREE = "b" * 40
_OUTPUTS: list[JsonObject] = [
    {
        "path": "build/dotnet/bin/Kamerton.Educational.Runner/Release/net11.0/Runner.dll",
        "byte_count": 10,
        "sha256": "1" * 64,
    }
]


def test_should_accept_outputs_when_the_stamp_names_the_current_tree(tmp_path: Path) -> None:
    # Given: a build that stamped its outputs with the tree they were built from.
    build_stamp.write_build_stamp(tmp_path, _ENGINE, _BUILT_TREE, _OUTPUTS)
    # When: plan preparation checks the current build against that same tree.
    # Then: nothing is refused.
    route_outputs.require_current_build(tmp_path, _ENGINE, _BUILT_TREE, _OUTPUTS)


def test_should_refuse_outputs_when_no_stamp_was_written(tmp_path: Path) -> None:
    # Given: outputs of a build that never stamped them (a fresh worktree, or an older build).
    # When: plan preparation checks the build.
    # Then: it asks for a build.
    with pytest.raises(BenchmarkError, match="has no build stamp"):
        route_outputs.require_current_build(tmp_path, _ENGINE, _BUILT_TREE, _OUTPUTS)


def test_should_refuse_outputs_when_the_sources_changed_after_the_build(tmp_path: Path) -> None:
    # Given: outputs stamped with one tree, and sources that now make another tree.
    build_stamp.write_build_stamp(tmp_path, _ENGINE, _BUILT_TREE, _OUTPUTS)
    # When: plan preparation checks the build against the current tree.
    # Then: the stale build is refused.
    with pytest.raises(BenchmarkError, match="built from another source tree"):
        route_outputs.require_current_build(tmp_path, _ENGINE, _OTHER_TREE, _OUTPUTS)


def test_should_refuse_outputs_when_a_file_changed_after_it_was_stamped(tmp_path: Path) -> None:
    # Given: a stamp for one set of outputs, and a runner file whose hash differs now.
    build_stamp.write_build_stamp(tmp_path, _ENGINE, _BUILT_TREE, _OUTPUTS)
    changed = [{**_OUTPUTS[0], "sha256": "2" * 64}]
    # When: plan preparation checks those outputs.
    # Then: the stamp does not vouch for them.
    with pytest.raises(BenchmarkError, match="outputs changed since they were stamped"):
        route_outputs.require_current_build(tmp_path, _ENGINE, _BUILT_TREE, changed)


def test_should_stamp_the_build_when_the_consumed_tree_is_captured(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a build whose consumed-input tree can be captured, and its bound outputs.
    monkeypatch.setattr(
        source_binding,
        "capture_source_binding",
        lambda _root, _engine: {"source_tree": _BUILT_TREE},
    )
    monkeypatch.setattr(route_outputs, "dotnet_outputs", lambda *_args: ([], _OUTPUTS, []))
    # When: the build step records its stamp.
    dotnet_stamp.record_after_build(tmp_path, _ENGINE)
    # Then: the stamp vouches for those outputs and that tree, and for no other tree.
    build_stamp.require_current_stamp(tmp_path, _ENGINE, _BUILT_TREE, _OUTPUTS)
    with pytest.raises(BenchmarkError):
        build_stamp.require_current_stamp(tmp_path, _ENGINE, _OTHER_TREE, _OUTPUTS)


def test_should_leave_no_stamp_when_the_consumed_tree_cannot_be_captured(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Given: an older stamp, and a worktree whose consumed sources are not exactly a Git tree.
    build_stamp.write_build_stamp(tmp_path, _ENGINE, _BUILT_TREE, _OUTPUTS)

    def refuse(_root: Path, _engine: str) -> JsonObject:
        raise BenchmarkError("BENCH_ENGINE_SOURCE", "exact consumed source is unavailable")

    monkeypatch.setattr(source_binding, "capture_source_binding", refuse)
    # When: the build step tries to record its stamp.
    dotnet_stamp.record_after_build(tmp_path, _ENGINE)
    # Then: the older stamp is gone, so it cannot vouch for the new build; the reason is printed.
    assert not build_stamp.stamp_path(tmp_path, _ENGINE).exists()
    assert "exact consumed source is unavailable" in capsys.readouterr().err


def _row(index: int, rows: int, *, gate: str = "build", component: str = _ENGINE) -> GateRow:
    commands = tuple((f"build-{number}",) for number in range(rows))
    row = SimpleNamespace(
        gate=gate,
        index=index,
        component=SimpleNamespace(component_id=component, gates={"build": commands}),
    )
    return cast("GateRow", row)


@pytest.mark.parametrize(
    ("index", "observed_exit"),
    [(0, 1), (1, 1), (1, 2)],
    ids=["first-row-fails", "last-row-fails", "last-row-exits-two"],
)
def test_should_leave_no_stamp_when_a_dotnet_build_row_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, index: int, observed_exit: int
) -> None:
    # Given: an earlier stamp, and a capture that would succeed if it were asked.
    build_stamp.write_build_stamp(tmp_path, _ENGINE, _BUILT_TREE, _OUTPUTS)
    captured: list[str] = []
    monkeypatch.setattr(
        dotnet_stamp,
        "record_after_build",
        lambda _root, engine: captured.append(engine),
    )
    # When: a build row of the engine fails.
    dotnet_stamp.after_row(tmp_path, _row(index, 2), observed_exit)
    # Then: the earlier stamp is gone, none was recorded, and nothing vouches for the outputs.
    assert not build_stamp.stamp_path(tmp_path, _ENGINE).exists()
    assert captured == []
    with pytest.raises(BenchmarkError, match="has no build stamp"):
        build_stamp.require_current_stamp(tmp_path, _ENGINE, _BUILT_TREE, _OUTPUTS)


def test_should_keep_the_stamp_until_the_last_row_when_earlier_build_rows_pass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: an earlier stamp, and a recorder that notes each request.
    build_stamp.write_build_stamp(tmp_path, _ENGINE, _BUILT_TREE, _OUTPUTS)
    recorded: list[str] = []
    monkeypatch.setattr(
        dotnet_stamp, "record_after_build", lambda _root, engine: recorded.append(engine)
    )
    # When: the first of two build rows passes, then the last.
    dotnet_stamp.after_row(tmp_path, _row(0, 2), 0)
    kept = build_stamp.stamp_path(tmp_path, _ENGINE).exists()
    dotnet_stamp.after_row(tmp_path, _row(1, 2), 0)
    # Then: only the last row records a stamp, and the earlier row did not remove the old one.
    assert kept
    assert recorded == [_ENGINE]


def test_should_ignore_rows_that_are_not_dotnet_builds_when_a_row_finishes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: an earlier stamp and a recorder.
    build_stamp.write_build_stamp(tmp_path, _ENGINE, _BUILT_TREE, _OUTPUTS)
    recorded: list[str] = []
    monkeypatch.setattr(
        dotnet_stamp, "record_after_build", lambda _root, engine: recorded.append(engine)
    )
    # When: a failed test row of the engine and a failed build row of another family finish.
    dotnet_stamp.after_row(tmp_path, _row(0, 1, gate="test"), 1)
    dotnet_stamp.after_row(tmp_path, _row(0, 1, component="rust_educational"), 1)
    # Then: the stamp is untouched and nothing was recorded.
    assert build_stamp.stamp_path(tmp_path, _ENGINE).exists()
    assert recorded == []
