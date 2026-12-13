"""Fresh genuine work may pass with unknown metadata, but cannot become retained proof."""

from __future__ import annotations

import hashlib
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest
from kamerton_quality.coverage_core import coverage_gate
from kamerton_quality.coverage_evidence import coverage_part_replay, coverage_raw_reuse
from kamerton_quality.coverage_execution import coverage_execution
from kamerton_quality.coverage_execution.coverage_execution_commands import default_coverage_paths
from kamerton_quality.development.development_runtime import runtime_projection
from kamerton_quality.gate_registry import RegistryError, load_json_object
from kamerton_quality.language_verification import (
    capture,
    judgment,
    model,
    reporting,
    results,
    session,
    state,
    workflow,
)

from tools.quality.tests.language_verification.retention_support import (
    Producer,
    commit_unrelated_source,
    produce,
)
from tools.quality.tests.native_toolchains.fixture_host_support import fixture_git


def _current_result(
    producer: Producer,
) -> tuple[session.Session, results.Collected, dict[str, object]]:
    directory = Path(producer.part.records["log"]).parent
    current = session.Session(
        cast(coverage_execution._RunState, SimpleNamespace(root=producer.root)),
        producer.runtime,
        {
            "KAMERTON_SOURCE_COMMIT": str(producer.part.attempt["source_commit"]),
            "KAMERTON_SOURCE_TREE": str(producer.part.attempt["source_tree"]),
        },
        (),
        directory.parent,
        (),
    )
    row = results.Collected(
        producer.language,
        directory,
        True,
        producer.part,
        (),
        producer.runtime,
        hashlib.sha256((directory / "ordinary.jsonl").read_bytes()).hexdigest(),
    )
    decision = dict(load_json_object(producer.root / "spec/decisions/COV-001.json"))
    decision["execution"] = {
        **cast(dict[str, object], decision["execution"]),
        "test_reuse": {"approved_duplicate_commands": []},
    }
    return current, row, decision


def test_should_judge_fresh_work_without_storing_reuse_when_own_metadata_is_unrecordable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: Real Git, ordinary pytest and SysMonitor collection with an unknown own version.
    producer = produce(tmp_path, monkeypatch, tool_version="")
    current, row, decision = _current_result(producer)
    # When: The actual all-owner integrity input path and fresh result judge see unknown metadata.
    inputs = coverage_part_replay.collector_inputs(
        producer.root,
        producer.language.components,
        producer.language.component_ids,
        producer.runtime,
        for_reuse=False,
    )
    verdict, entry = results.finish_one(row, {}, current, decision)
    # Then: Actual floors pass without a stored reusable entry or an invented version.
    assert inputs["runtime"] == coverage_gate.sha256_bytes(
        coverage_gate.canonical_json_bytes(
            runtime_projection(producer.runtime, producer.language.component_ids, for_reuse=False)
        )
    )
    assert verdict["status"] == "passed" and verdict["coverage_status"] == "passed"
    assert verdict["retention_unavailable"] == "consumed recorded versions are unavailable"
    assert entry is None and not producer.entry
    with pytest.raises(RegistryError, match="consumed runtime versions are unavailable"):
        coverage_raw_reuse.validate_part(
            producer.part, producer.part.input_digests, root=producer.root
        )


@pytest.mark.parametrize(
    "failure",
    (
        pytest.param("versions", id="registry-qualification-failed"),
        pytest.param("entry", id="pass-entry-persistence-failed"),
    ),
)
def test_should_keep_verdict_failed_when_real_floor_success_is_followed_by_finalization_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    # Given: Genuine successful ordinary/covered observations with complete recorded versions.
    producer = produce(tmp_path, monkeypatch)
    current, row, decision = _current_result(producer)
    reached: list[str] = []

    def refused(*_args: object, **_kwargs: object) -> bool:
        reached.append(failure)
        raise RuntimeError("fixture finalization failed")

    target, name = (
        (results, "_versions_reusable") if failure == "versions" else (reporting, "pass_entry")
    )
    monkeypatch.setattr(target, name, refused)
    # When: The actual result path reaches the named failure AFTER authenticating raw floors.
    verdict, entry = results.finish_one(row, {}, current, decision)
    # Then: A failed finalization cannot leave a stale top-level PASS status.
    assert reached == [failure]
    assert verdict["coverage_status"] == "passed" and verdict["status"] == "failed"
    assert verdict["coverage_error"] == "RuntimeError: fixture finalization failed"
    assert entry is None


def test_should_store_genuine_pass_when_fresh_finalization_completes_successfully(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: Real tiny executions and complete source/runtime/collector records.
    producer = produce(tmp_path, monkeypatch)
    current, row, decision = _current_result(producer)
    # When: The actual fresh result path finishes qualification and pass-entry persistence.
    verdict, entry = results.finish_one(row, {}, current, decision)
    path = row.directory / "fresh-language-state.json"
    state.write_state(path, {"python": entry})
    stored = cast(dict[str, object], state.load_state(path)["language_passes"])
    persisted = cast(dict[str, object], stored["python"])
    # Then: Its stored pass independently revalidates against the same genuine producer.
    assert verdict["status"] == "passed" and entry is not None
    assert state.validate_pass(
        producer.root, producer.language.components, producer.language, persisted, producer.runtime
    ) == (producer.part,)


def test_should_pass_without_retention_when_a_partless_language_has_unknown_own_versions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: A real ordinary log, the existing Mojo admission seam and unknown own metadata.
    producer = produce(tmp_path, monkeypatch)
    current, row, decision = _current_result(producer)
    component = replace(producer.language.components[0], component_id="mojo")
    language = model.Language("mojo", (component,))
    identity = replace(
        producer.runtime, tool_versions={**producer.runtime.tool_versions, "mojo::compiler": ""}
    )
    current = replace(current, runtime=identity)
    row = replace(row, language=language, part=None, after=identity)
    monkeypatch.setattr(
        judgment, "read_mojo_admission", lambda *_args: ({"status": "not_measured"}, ())
    )
    # When: Real finalization follows the part-less path, without any collector to check versions.
    verdict, entry = results.finish_one(row, {}, current, decision)
    # Then: Successful current checks stay successful but no reusable pass is persisted.
    assert verdict["status"] == "passed" and verdict["coverage_status"] == "not_measured"
    assert verdict["retention_unavailable"] == "consumed recorded versions are unavailable"
    assert entry is None and "coverage_error" not in verdict


@pytest.mark.parametrize(
    "fresh",
    (
        pytest.param(True, id="current-borrowed-unknown-metadata"),
        pytest.param(False, id="retained-borrowed-earlier-source"),
    ),
)
def test_should_authenticate_borrowed_part_when_its_actual_producer_is_current_or_retained(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fresh: bool
) -> None:
    # Given: A genuine raw producer, either current/unknown or retained from an earlier commit.
    producer = produce(tmp_path, monkeypatch, tool_version="" if fresh else "known")
    current, row, decision = _current_result(producer)
    if not fresh:
        commit_unrelated_source(producer.root)
        current = replace(
            current,
            source={
                "KAMERTON_SOURCE_COMMIT": fixture_git(producer.root, "rev-parse", "HEAD"),
                "KAMERTON_SOURCE_TREE": fixture_git(producer.root, "rev-parse", "HEAD^{tree}"),
            },
        )
    # Isolate the routing edge after floor/part selection; authenticate the real borrowed raw.
    monkeypatch.setattr(results, "judged_parts", lambda *_args, **_kwargs: (producer.part,))
    row = replace(row, part=None)
    original = results._validate_observed_part
    routed: list[bool] = []

    def validate(
        part: coverage_raw_reuse.CoveragePart, actual: session.Session, *, fresh: bool
    ) -> None:
        routed.append(fresh)
        original(part, actual, fresh=fresh)

    monkeypatch.setattr(results, "_validate_observed_part", validate)
    # When: Finalization uses fresh validation only for actually current borrowed observations.
    verdict, entry = results.finish_one(
        row, {}, current, decision, fresh_parts=(producer.part,) if fresh else ()
    )
    # Then: Real raw/source/context validators accept both lifecycle cases, not their swap.
    assert routed == [fresh] and verdict["status"] == "passed"
    assert "coverage_error" not in verdict
    assert (entry is None) == fresh


@pytest.mark.parametrize(
    "damage",
    (
        pytest.param("runtime", id="different-runtime"),
        pytest.param("tree", id="foreign-source-tree"),
        pytest.param("dirty", id="changed-current-source"),
    ),
)
def test_should_refuse_fresh_context_when_an_unrecordable_part_is_not_this_execution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, damage: str
) -> None:
    # Given: Genuine raw observations with unrecordable own metadata, never reusable by default.
    producer = produce(tmp_path, monkeypatch, tool_version="")
    part, runtime = producer.part, producer.runtime
    if damage == "runtime":
        runtime = replace(runtime, host_kernel="different-kernel")
    elif damage == "tree":
        part = replace(part, attempt={**part.attempt, "source_tree": "0" * 40})
    else:
        (producer.root / "untracked-input.py").write_text("value = 2\n")
    original = {name: Path(name).read_bytes() for name in producer.part.artifacts}
    # When: Even the fresh path must authenticate THIS clean source and exact original runtime.
    with pytest.raises(ValueError, match="fresh coverage part current context differs"):
        coverage_raw_reuse.validate_part(
            part, part.input_digests, root=producer.root, current_runtime=runtime
        )
    # Then: No context repair/relabeling occurs in the original measured producer.
    assert {name: Path(name).read_bytes() for name in producer.part.artifacts} == original


def test_should_preserve_archived_state_when_a_fresh_rebuild_run_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: A genuine prior pass archived intact before an announced rebuild's fresh state path.
    producer = produce(tmp_path, monkeypatch)
    path = producer.root / "build/language-passes.json"
    archived = producer.root / "build/language-passes.pre-rebuild.json"
    state.write_state(path, {"python": producer.entry})
    original = path.read_bytes()
    assert not archived.exists()
    path.rename(archived)
    assert state.load_state(path) == {}
    failing_component = replace(
        producer.language.components[0],
        gates={"test": ((sys.executable, "-c", "raise SystemExit(1)"),)},
    )
    language = model.Language("python", (failing_component,))
    current, _row, _decision = _current_result(producer)
    attempt = producer.root / "build/rebuild-attempt"
    attempt.mkdir()
    current = replace(
        current,
        attempt=attempt,
        state=cast(
            coverage_execution._RunState,
            SimpleNamespace(
                root=producer.root,
                paths=default_coverage_paths(producer.root),
                journal_started=False,
            ),
        ),
    )
    monkeypatch.setattr(session, "require_unchanged", lambda *_args: producer.runtime)
    monkeypatch.setattr(
        capture, "run_part", lambda *_args: (None, ("fixture collector unavailable",))
    )
    document: dict[str, object] = {"quick_globals": ({"status": "passed"},)}
    # When: Real orchestration executes the failing ordinary child and writes to the fresh state.
    status = workflow._execute(current, (language,), "HEAD", path, document)
    kept, refused = state.select_passes(
        producer.root, (producer.language,), state.load_state(path), producer.runtime
    )
    # Then: A later normal invocation cannot silently resume the pre-rebuild PASS table.
    assert status == 1 and document["status"] == "failed"
    assert path.is_file()
    assert '"observed_exit":1' in (attempt / "python/ordinary.jsonl").read_text().replace(" ", "")
    assert kept == {} and refused == {"python": "language has no complete successful pass"}
    assert path.read_bytes() != original and archived.read_bytes() == original
