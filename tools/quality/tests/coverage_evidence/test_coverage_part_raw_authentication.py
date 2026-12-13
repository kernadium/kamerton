"""Part validation replays raw and mutation evidence, not only successful unit-test claims."""

from __future__ import annotations

import hashlib
import json
import subprocess
from dataclasses import asdict, replace
from pathlib import Path

import pytest
from kamerton_quality.checker_controls import checker_controls
from kamerton_quality.coverage_core import coverage_gate
from kamerton_quality.coverage_core.coverage_gate import (
    CoverageError,
    canonical_json_bytes,
    write_canonical_json,
)
from kamerton_quality.coverage_core.coverage_source import CensusFile, CoverageCounts
from kamerton_quality.coverage_evidence import coverage_part_replay as replay
from kamerton_quality.coverage_evidence import coverage_raw_reuse as reuse
from kamerton_quality.coverage_evidence.coverage_raw_bindings import CoverageArtifactError
from kamerton_quality.coverage_execution import coverage_execution_dependencies
from kamerton_quality.coverage_rust import (
    coverage_rust,
    coverage_rust_input,
    coverage_rust_mutations,
)
from kamerton_quality.development import development_selection
from kamerton_quality.development.development_runtime import RuntimeIdentity

from tools.quality.tests.native_toolchains.fixture_host_support import (
    fixture_executable,
    stage_fixture_git,
)

_RUNTIME = RuntimeIdentity("sha256:" + "1" * 64, {"python": "observed"}, "kernel", "driver")


@pytest.mark.parametrize(
    "tamper",
    [
        pytest.param("none", id="none"),
        pytest.param("policy", id="policy"),
        pytest.param("census", id="census"),
        pytest.param("runtime", id="runtime"),
        pytest.param("inputs", id="inputs"),
        pytest.param("part", id="part"),
    ],
)
def test_should_authenticate_current_join_when_caller_supplies_a_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tamper: str
) -> None:
    # Given: The real join authenticator, with runtime/registry observation isolated on this host.
    policy: dict[str, object] = {"execution": {}}
    policy_path = tmp_path / "spec/decisions/COV-001.json"
    policy_path.parent.mkdir(parents=True)
    policy_path.write_bytes(canonical_json_bytes(policy))
    source = CensusFile("source.py", 1, "1" * 64, "shared")
    inputs = {name: {"runtime": "2" * 64} for name in ("python", "tooling", "integrity", "rust")}
    for name in ("python", "tooling", "rust"):
        inputs[name]["collector_policy_sha256"] = hashlib.sha256(
            policy_path.read_bytes()
        ).hexdigest()
    sources = {"python": (source,), "tooling": (source,), "integrity": (), "rust": ()}

    def registered(_root: Path, name: str) -> tuple[dict[str, str], ...]:
        if name not in {"rust", "tooling"}:
            raise ValueError("coverage part has no registered commands")
        return ({"id": "rust_llvm_cov_json" if name == "rust" else "python_quality_coverage_run"},)

    monkeypatch.setattr(replay, "load_coverage_decision", lambda _paths: policy)
    monkeypatch.setattr(replay, "require_part_policy", lambda _root: None)
    monkeypatch.setattr(replay, "load_engine_ids", lambda _path: ("rust_educational",))
    monkeypatch.setattr(replay, "registered_part_commands", registered)
    monkeypatch.setattr(coverage_gate, "build_census", lambda *_args: ((source,), ()))
    monkeypatch.setattr(replay, "validate_quality_registry", lambda *_args: ())
    monkeypatch.setattr(replay, "integrity_inputs", lambda *_args, **_kwargs: {"runtime": "2" * 64})
    monkeypatch.setattr(
        replay, "observe_runtime", lambda *_args: None if tamper == "runtime" else _RUNTIME
    )
    monkeypatch.setattr(
        development_selection,
        "component_input_digests",
        lambda *_args, **_kwargs: {"runtime": "2" * 64},
    )
    # When: One caller-controlled field differs from the actual observed current closure.
    selected_policy = {} if tamper == "policy" else policy
    if tamper == "census":
        sources["python"] = ()
    if tamper == "inputs":
        inputs["rust"] = {"runtime": "3" * 64}
    if tamper == "part":
        del sources["rust"]
    request = reuse.PartJoinRequest(
        tmp_path, inputs, sources, ("rust_educational",), selected_policy
    )
    # Then: The real authenticator rejects substitutes; a matching complete request is accepted.
    if tamper == "none":
        replay.authenticate_join_request(request)
    else:
        with pytest.raises(CoverageArtifactError):
            replay.authenticate_join_request(request)


def _native_part(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> reuse.CoveragePart:
    root = tmp_path / "repository"
    source = root / "src/rust/contracts/src/lib.rs"
    source.parent.mkdir(parents=True)
    source.write_text("pub fn value() {}\n")
    manifest = root / "src/rust/Cargo.toml"
    manifest.write_text("[workspace]\nmembers = []\n")
    census_file = CensusFile(
        "src/rust/contracts/src/lib.rs",
        source.stat().st_size,
        hashlib.sha256(source.read_bytes()).hexdigest(),
        "shared",
    )
    census = coverage_rust.RustCoverageCensus((census_file,), (), (census_file,), ())
    monkeypatch.setattr(replay, "load_coverage_decision", lambda _paths: {})
    monkeypatch.setattr(replay, "load_engine_ids", lambda _path: ("rust_educational",))
    monkeypatch.setattr(coverage_rust_input, "build_census", lambda *_args, **_kwargs: census)
    monkeypatch.setattr(replay, "part_inputs", lambda part, _root, **_kwargs: part.input_digests)
    commands = ({"id": "rust_llvm_cov_json", "argv": ["collector"], "observed_exit": 0},)
    monkeypatch.setattr(
        coverage_execution_dependencies,
        "registered_part_commands",
        lambda *_args, **_kwargs: commands,
    )
    payloads = {
        "before": {
            "schema": "kamerton.coverage-part-execution/v1",
            "before": asdict(_RUNTIME),
            "source_commit": "a" * 40,
            "source_tree": "b" * 40,
        },
        "after": {"after": asdict(_RUNTIME)},
        "observations": {"schema": "kamerton.coverage-part-execution/v1", "commands": commands},
        "raw": coverage_rust_mutations._raw_report(
            manifest,
            (("contracts/src/lib.rs", CoverageCounts(1, 1, 1, 1)),),
            CoverageCounts(1, 1, 1, 1),
        ),
        "log": {"captured_output": "collector completed"},
    }
    records: dict[str, str] = {}
    for role, payload in payloads.items():
        path = tmp_path / f"{role}.json"
        write_canonical_json(path, payload)
        records[role] = path.as_posix()
    raw_hash = hashlib.sha256(Path(records["raw"]).read_bytes()).hexdigest()
    write_canonical_json(
        Path(records["observations"]),
        {
            "schema": "kamerton.coverage-part-execution/v1",
            "commands": commands,
            "raw_bindings": {"build/coverage/rust/llvm-cov.json": raw_hash},
        },
    )
    artifacts = {
        name: hashlib.sha256(Path(name).read_bytes()).hexdigest() for name in records.values()
    }
    part = reuse.CoveragePart(
        "rust",
        {
            "attempt_id": "original",
            "source_commit": "a" * 40,
            "source_tree": "b" * 40,
            "repository_root": root.as_posix(),
        },
        {"input": "c" * 64},
        commands,
        artifacts,
        {},
        "",
        ("rust_llvm_cov_json",),
        records,
    )
    projection = replay.replay_part(part, root)
    return replace(
        part,
        projection=projection,
        projection_sha256=hashlib.sha256(canonical_json_bytes(projection)).hexdigest(),
    )


@pytest.mark.parametrize(
    "tamper",
    [pytest.param("raw", id="carried-raw"), pytest.param("projection", id="canonical-projection")],
)
def test_should_refuse_part_when_raw_or_canonical_projection_is_tampered(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    tamper: str,
) -> None:
    # Given: A part whose real LLVM parser and source census agree before the planted mutation.
    part = _native_part(tmp_path, monkeypatch)
    assert (
        reuse.validate_part(part, part.input_digests, root=tmp_path / "repository")
        == part.projection
    )
    # When: Bytes or counts change, even with their shallow checksum deliberately updated.
    if tamper == "raw":
        raw = Path(part.records["raw"])
        document = json.loads(raw.read_bytes())
        document["data"][0]["files"][0]["filename"] = "not-declared.rs"
        write_canonical_json(raw, document)
        part = replace(
            part,
            artifacts={
                **part.artifacts,
                raw.as_posix(): hashlib.sha256(raw.read_bytes()).hexdigest(),
            },
        )
    else:
        projection = json.loads(canonical_json_bytes(part.projection))
        projection["files"][0]["counts"]["covered_statements"] = 0
        part = replace(
            part,
            projection=projection,
            projection_sha256=hashlib.sha256(canonical_json_bytes(projection)).hexdigest(),
        )
    # Then: Real artifact/source replay refuses; an ordinary suite result cannot authorize it.
    with pytest.raises((CoverageArtifactError, coverage_rust.RustCoverageError)):
        reuse.validate_part(part, part.input_digests, root=tmp_path / "repository")


def _integrity_payloads(root: Path) -> dict[str, object]:
    registry = {
        "checkers": [{"checker_id": "guard", "control_id": "good", "mutation_ids": ["negative"]}]
    }
    policy = {
        "revision": 40,
        "execution": {"environment": {"rust_coverage_child": {"authenticated_local_values": {}}}},
        "evidence": {},
    }
    for relative, payload in (
        ("spec/checker-registry.json", registry),
        ("spec/decisions/COV-001.json", policy),
    ):
        write_canonical_json(root / relative, payload)
    digests = {
        "checker_registry_sha256": hashlib.sha256(canonical_json_bytes(registry)).hexdigest(),
        "cov_001_decision_sha256": hashlib.sha256(canonical_json_bytes(policy)).hexdigest(),
    }
    bound = hashlib.sha256(canonical_json_bytes(digests)).hexdigest()
    common = {"status": "passed"}
    return {
        "census": {"coverage_input_sha256": bound, "input_digests": digests},
        "check": {
            **common,
            "checker_ids": ["guard"],
            "test_file_count": 1,
            "source_budget_controls": {},
            "source_exceptions": {},
        },
        "mutation": {
            **common,
            "executed_control_ids": ["good"],
            "executed_mutation_ids": ["negative"],
            "mutations": {
                "negative": {
                    "argv": ["guard"],
                    "mutation_id": "negative",
                    "observed_exit": 1,
                    "stderr": "negative\n",
                }
            },
        },
    }


def _integrity_part(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> reuse.CoveragePart:
    root = tmp_path / "source"
    root.mkdir()
    payloads = _integrity_payloads(root)
    for arguments in (
        ("init", "-q"),
        ("add", "."),
        (
            "-c",
            "user.name=Fixture",
            "-c",
            "user.email=fixture@example.invalid",
            "commit",
            "-qm",
            "fixture",
        ),
    ):
        subprocess.run(
            (str(fixture_executable()), *arguments), cwd=root, check=True, capture_output=True
        )
        if arguments[0] == "init":
            stage_fixture_git(root)
    commit, tree = subprocess.run(
        (str(fixture_executable()), "rev-parse", "HEAD", "HEAD^{tree}"),
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    for kind in ("check", "mutation"):
        receipt = payloads[kind]
        assert isinstance(receipt, dict)
        receipt.update(checker_controls.integrity_input_fields(root, development=False))
    commands = ({"id": "integrity_check_tests", "argv": ["guard"], "observed_exit": 0},)
    payloads.update(
        before={
            "schema": "kamerton.coverage-part-execution/v1",
            "source_commit": commit,
            "source_tree": tree,
            "before": asdict(_RUNTIME),
        },
        after={"after": asdict(_RUNTIME)},
        observations={
            "schema": "kamerton.coverage-part-execution/v1",
            "commands": commands,
            "raw_bindings": {},
        },
        log={"captured": "guard completed"},
    )
    records: dict[str, str] = {}
    for role, payload in payloads.items():
        path = tmp_path / f"{role}.json"
        write_canonical_json(path, payload)
        records[role] = path.as_posix()
    monkeypatch.setattr(replay, "registered_part_commands", lambda *_args, **_kwargs: commands)
    projection = {"status": "passed"}
    return reuse.CoveragePart(
        "integrity",
        {
            "attempt_id": "original",
            "source_commit": commit,
            "source_tree": tree,
            "repository_root": root.as_posix(),
        },
        {"input": "c" * 64},
        commands,
        {name: hashlib.sha256(Path(name).read_bytes()).hexdigest() for name in records.values()},
        projection,
        hashlib.sha256(canonical_json_bytes(projection)).hexdigest(),
        ("integrity_check_tests",),
        records,
    )


def test_should_refuse_original_mutation_record_when_observation_is_forged(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: Original source objects and authentic matching checker/mutation record fixtures.
    part = _integrity_part(tmp_path, monkeypatch)
    root = Path(part.attempt["repository_root"])
    assert replay.replay_part(part, root) == {"status": "passed"}
    # When: A mutation observation is forged and its shallow checksum is recomputed.
    path = Path(part.records["mutation"])
    document = json.loads(path.read_bytes())
    document["mutations"]["negative"]["stderr"] = "different observation\n"
    write_canonical_json(path, document)
    part = replace(
        part,
        artifacts={
            **part.artifacts,
            path.as_posix(): hashlib.sha256(path.read_bytes()).hexdigest(),
        },
    )
    # Then: The real existing mutation-receipt validator rejects the evidence, not just its hash.
    with pytest.raises(CoverageError, match="was not observed"):
        replay.replay_part(part, root)
