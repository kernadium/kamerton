"""Selected execution retains genuine observations without a whole-generation claim."""

from __future__ import annotations

import json
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path
from typing import cast

import pytest
from kamerton_quality import gate_registry
from kamerton_quality.coverage_evidence import coverage_part_replay as replay
from kamerton_quality.coverage_evidence import coverage_raw_reuse as reuse
from kamerton_quality.coverage_execution import coverage_execution as execution
from kamerton_quality.coverage_execution import coverage_execution_parallel as parallel
from kamerton_quality.coverage_execution import coverage_failure, coverage_outer
from kamerton_quality.development import development_runtime

_IDENTITY = development_runtime.RuntimeIdentity(
    "sha256:" + "1" * 64, {"python": "observed"}, "kernel", "driver"
)


@pytest.mark.parametrize(
    "fresh_integrity", (False, True), ids=("carried-integrity", "changed-integrity")
)
def test_should_capture_genuine_part_observations_when_selected_execution_finishes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fresh_integrity: bool
) -> None:
    # Given: The real selected coordinator and raw binder; native process activation is isolated.
    output = tmp_path / "build/part-execution.json"
    raw = tmp_path / parallel._raw_paths()["rust_llvm_cov_json"]
    state = execution._RunState(tmp_path, execution.default_coverage_paths(tmp_path), {}, True)
    commands = tuple(
        {"id": name, "argv": [name], "expected_exit": 0}
        for name in (
            "dotnet_restore_locked",
            "dotnet_build_release",
            "integrity_check_tests",
            "integrity_mutate_checkers",
            "coverage_census",
            "rust_llvm_cov_json",
        )
    )
    original = reuse.CoveragePart("integrity", {}, {}, commands[2:5], {}, {}, "", (), {})
    identity = {"KAMERTON_SOURCE_COMMIT": "a" * 40, "KAMERTON_SOURCE_TREE": "b" * 40}
    monkeypatch.setattr(gate_registry, "validate_quality_registry", lambda *_args: ())
    monkeypatch.setattr(development_runtime, "observe_runtime", lambda *_args: _IDENTITY)
    monkeypatch.setattr(replay, "require_part_policy", lambda _root: None)
    monkeypatch.setattr(replay, "part_inputs", lambda *_args, **_kwargs: {"original": "c" * 64})
    monkeypatch.setattr(reuse, "source_environment", lambda *_args: identity)
    monkeypatch.setattr(parallel, "validate_part", lambda *_args, **_kwargs: {})
    monkeypatch.setattr(coverage_outer, "outer_run_lock", lambda _root: nullcontext())
    monkeypatch.setattr(execution, "_prepare_run", lambda _root: (state, commands))
    journals: list[str] = []
    monkeypatch.setattr(coverage_failure, "recover_round", lambda _root: journals.append("recover"))
    monkeypatch.setattr(
        execution, "_initialize_dotnet_round", lambda *_args: journals.append("begin")
    )
    monkeypatch.setattr(
        coverage_failure,
        "clear_successful_round",
        lambda _root: pytest.fail("selected evidence must remain until retained"),
    )
    boundaries: list[bool] = []
    expected_runtime = json.loads(json.dumps(asdict(_IDENTITY)))

    def launch(_state: object, command: parallel.Command) -> parallel.LaunchResult:
        pending = json.loads(output.read_bytes())
        assert pending["before"] == expected_runtime and pending["after"] is None
        if command["id"] == "rust_llvm_cov_json":
            raw.parent.mkdir(parents=True)
            raw.write_bytes(b"genuinely collected selected bytes")
        return tuple(cast(list[str], command["argv"])), 0

    callbacks = parallel.Callbacks(
        lambda _state, _command, final: boundaries.append(final),
        launch,
        lambda _state, _command, _exit, final: boundaries.append(final),
        lambda _state, command: parallel.bind_selected_raw(tmp_path, command["id"], bindings),
    )
    bindings: dict[str, str] = {}
    monkeypatch.setattr(
        parallel, "_part_callbacks", lambda values: _bound_callbacks(callbacks, values, bindings)
    )
    # When: The affected unit runs through the existing coordinator without an unrelated build.
    errors = parallel.run_selected_parts(
        tmp_path,
        frozenset({"rust_llvm_cov_json"}),
        () if fresh_integrity else ((original, {}),),
        output,
    )
    # Then: Real successful rows and selected raw custody are retained, never a full-run receipt.
    document = json.loads(output.read_bytes())
    selected = commands if fresh_integrity else commands[-1:]
    assert not errors and boundaries == [False] * (2 * len(selected))
    assert journals == (["recover", "begin"] if fresh_integrity else [])
    assert document["schema"] == "kamerton.coverage-part-execution/v1"
    assert document["before"] == document["after"] == expected_runtime
    assert document["commands"] == [
        {"id": row["id"], "argv": row["argv"], "observed_exit": 0} for row in selected
    ]
    assert document["raw_bindings"] == bindings
    assert not (tmp_path / "build/coverage/execution-observations.json").exists()


def _bound_callbacks(
    callbacks: parallel.Callbacks, values: dict[str, str], bindings: dict[str, str]
) -> parallel.Callbacks:
    def bind(state: execution._RunState, command: parallel.Command) -> None:
        parallel.bind_selected_raw(state.root, command["id"], values)
        bindings.update(values)

    return parallel.Callbacks(
        callbacks.prepare,
        callbacks.launch,
        callbacks.finish,
        bind,
    )
