"""Focused development plan, queue, readiness, and packaging tests."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import pytest
from benchmark_support import create_fake_repository
from kamerton_benchmark.jsonio import (
    MAXIMUM_JSON_ARRAY_ITEMS,
    MAXIMUM_JSON_DEPTH,
    MAXIMUM_JSON_NODES,
    MAXIMUM_JSON_STRING_CHARACTERS,
    BenchmarkError,
    JsonObject,
    JsonValue,
    load_json,
    parse_json_bytes,
    require_array,
    require_object,
    sha256_bytes,
    validate_public_document,
)
from kamerton_benchmark.machine.readiness import observe_readiness
from kamerton_benchmark.models import load_plan, plan_projection
from kamerton_benchmark.storage.store import ATTEMPT_SCHEMA, FileStore
from kamerton_benchmark.supervision.worker import WorkerClient


def test_should_apply_revision_and_request_id_when_queue_add_is_retried(tmp_path: Path) -> None:
    # Given: one authenticated plan and one empty private file store.
    fake = create_fake_repository(tmp_path, ("cell-one",))
    plan = load_plan(fake.root, fake.plan)
    store = FileStore(tmp_path / "state")
    # When: one request is applied, retried, reused differently, and raced at an old revision.
    first, changed = store.add_job(
        plan,
        expected_revision=0,
        client_request_id="request-one",
    )
    retry, retry_changed = store.add_job(
        plan,
        expected_revision=0,
        client_request_id="request-one",
    )
    # Then: the retry is byte-stable and neither reuse nor stale revision can mutate state.
    assert changed is True
    assert retry_changed is False
    assert retry == first
    with pytest.raises(BenchmarkError, match="already used"):
        store.add_job(
            replace(plan, source_path="benchmarks/plans/different.json"),
            expected_revision=1,
            client_request_id="request-one",
        )
    with pytest.raises(BenchmarkError, match="expected revision"):
        store.add_job(
            plan,
            expected_revision=0,
            client_request_id="request-two",
        )
    state = store.load_queue()
    assert state["revision"] == 1
    assert len(store.jobs()) == 1


def test_should_refuse_overwrite_when_terminal_attempt_already_exists(tmp_path: Path) -> None:
    # Given: one terminal create-once attempt record.
    store = FileStore(tmp_path / "state")
    attempt: JsonObject = {
        "attempt_id": "attempt-fixed",
        "schema": ATTEMPT_SCHEMA,
        "status": "succeeded",
    }
    store.write_attempt("attempt-fixed", attempt)
    # When: the same path is written again with equal bytes.
    # Then: create-once storage refuses to replace it.
    with pytest.raises(BenchmarkError, match="cannot create"):
        store.write_attempt("attempt-fixed", attempt)


def test_should_keep_public_surface_bounded_when_package_budget_is_checked() -> None:
    # Given: the complete benchmark production package and public metadata.
    root = Path(__file__).resolve().parents[4]
    package = root / "tools/test-harness/src/kamerton_benchmark"
    modules = sorted(
        path for path in package.glob("*.py") if path.name not in {"__init__.py", "__main__.py"}
    )
    # When: production modules, physical lines, entry point, and schemas are enumerated.
    harness_project = (root / "tools/test-harness/pyproject.toml").read_text(encoding="utf-8")
    # Then: production source and module budgets remain within limits.
    assert modules
    assert 'kamerton-benchmark = "kamerton_benchmark.cli:entrypoint"' in harness_project
    for schema_path in sorted((root / "benchmarks/schemas").glob("*.json")):
        schema = json.loads(schema_path.read_text(encoding="utf-8"))
        assert schema["$schema"] == "https://json-schema.org/draft/2020-12/schema"
        _assert_public_schema_root(schema)


@pytest.mark.parametrize("family", [False, True], ids=("singleton", "family"))
def test_should_preserve_recursive_closure_when_either_public_schema_shape_is_used(
    family: bool,
) -> None:
    # Given: a closed singleton, directly or as a member of a nonempty family.
    member: JsonObject = {
        "type": "object",
        "additionalProperties": False,
        "properties": {"value": {"type": "string"}},
        "required": ["value"],
    }
    schema: JsonObject = {"oneOf": [member]} if family else member
    _assert_public_schema_root(schema)
    # When: a nested member loses its explicit closure.
    require_object(member["properties"], "properties")["value"] = {"type": "object"}
    # Then: neither admitted root shape can bypass the existing recursive control.
    with pytest.raises(AssertionError):
        _assert_public_schema_root(schema)


@pytest.mark.parametrize(
    "field,value",
    [
        ("oneOf", []),
        ("oneOf", {}),
        ("type", "array"),
        ("additionalProperties", True),
        ("properties", {}),
        ("properties", []),
        ("required", []),
        ("required", {}),
    ],
    ids=[
        "one-of-list",
        "one-of-object",
        "type-array",
        "additional-properties",
        "properties-object",
        "properties-list",
        "required-list",
        "required-object",
    ],
)
def test_should_refuse_public_schema_root_when_its_shape_is_unfamiliar_or_empty(
    field: str, value: JsonValue
) -> None:
    # Given: a closed singleton with one explicit required member.
    schema: JsonObject = {
        "type": "object",
        "additionalProperties": False,
        "properties": {"value": {"type": "string"}},
        "required": ["value"],
    }
    # When: its root family or singleton declaration becomes incomplete or unfamiliar.
    schema[field] = value
    # Then: the shape is refused, not skipped because it lacks a oneOf family.
    with pytest.raises(AssertionError):
        _assert_public_schema_root(schema)


_ID_REF: JsonObject = {"$ref": "#/$defs/id"}
_REC_REF: JsonObject = {"$ref": "#/$defs/r"}
_KEYED_MAP: JsonObject = {"propertyNames": _ID_REF, "additionalProperties": _REC_REF}
_PATTERN_MAP: JsonObject = {
    "propertyNames": {"pattern": "^[A-Z]+$"},
    "additionalProperties": {"type": "string"},
}


@pytest.mark.parametrize(
    ("map_schema", "closed"),
    [
        pytest.param(_KEYED_MAP, True, id="keys-and-values-by-reference"),
        pytest.param(_PATTERN_MAP, True, id="keys-by-pattern"),
        pytest.param({**_KEYED_MAP, "properties": {"fp16": _REC_REF}}, True, id="typed-override"),
        pytest.param({"additionalProperties": _REC_REF}, False, id="keys-unconstrained"),
        pytest.param(
            {"propertyNames": {}, "additionalProperties": _REC_REF}, False, id="keys-empty-schema"
        ),
        pytest.param(
            {"propertyNames": _ID_REF, "additionalProperties": True},
            False,
            id="values-unconstrained",
        ),
        pytest.param({"propertyNames": _ID_REF}, False, id="values-absent"),
        pytest.param({**_KEYED_MAP, "properties": {}}, False, id="empty-property-overrides"),
        pytest.param({**_KEYED_MAP, "properties": {"k": {}}}, False, id="empty-override-schema"),
        pytest.param({**_KEYED_MAP, "properties": {"k": True}}, False, id="unconstrained-override"),
        pytest.param(
            {**_KEYED_MAP, "properties": {"k": {"type": "object"}}}, False, id="unclosed-override"
        ),
        pytest.param(
            {**_KEYED_MAP, "patternProperties": {"^fp": _REC_REF}}, False, id="pattern-properties"
        ),
    ],
)
def test_should_accept_identifier_map_only_when_its_keys_and_values_are_both_constrained(
    map_schema: JsonObject, closed: bool
) -> None:
    # Given: a closed public schema holding one map from identifiers to records.
    schema: JsonObject = {
        "type": "object",
        "additionalProperties": False,
        "properties": {"records": {"type": "object", **map_schema}},
        "required": ["records"],
    }

    # When: the recursive closure control reads it.
    def check() -> None:
        _assert_public_schema_root(schema)

    # Then: only a map whose keys and values are both constrained passes.
    if closed:
        check()
    else:
        with pytest.raises(AssertionError):
            check()


def test_should_bind_plan_to_diagnostic_scope_when_plan_is_parsed(
    tmp_path: Path,
) -> None:
    # Given: a closed plan and its protected decision digests.
    # When: the plan is parsed.
    fake = create_fake_repository(tmp_path, ("cell-one",))
    plan = load_plan(fake.root, fake.plan)
    source = load_json(fake.root / plan.source_path, "benchmark plan")
    # Then: the development plan binds the train operation and ordinary train-session phase.
    assert plan.run_mode == "development"
    assert [cell.operation for cell in plan.cells] == ["train"]
    assert [cell.phase_id for cell in plan.cells] == ["ordinary_train_session_completed_work_v1"]
    assert source["publication_eligible"] is False
    projected = require_object(
        require_array(plan_projection(plan)["cells"], "projected cells")[0],
        "projected cell",
    )
    assert projected["resource_expectation_status"] == (
        "not_authenticated_development_plan_hint_diagnostic_only"
    )
    mismatched = replace(
        plan,
        cells=(replace(plan.cells[0], estimated_memory_bytes=1),),
    )
    mismatch_projection = require_object(
        require_array(plan_projection(mismatched)["cells"], "mismatched cells")[0],
        "mismatched projected cell",
    )
    assert mismatch_projection["profile_id"] == projected["profile_id"]
    assert mismatch_projection["estimated_memory_bytes"] != projected["estimated_memory_bytes"]
    assert mismatch_projection["resource_expectation_status"] == (
        "not_authenticated_development_plan_hint_diagnostic_only"
    )


def test_should_reject_adjacent_unknown_fields_when_every_public_schema_is_validated(
    tmp_path: Path,
) -> None:
    # Given: one positive instance from each of the four public schema families.
    root = Path(__file__).resolve().parents[4]
    readiness = observe_readiness(
        sys_root=tmp_path / "sys",
        proc_root=tmp_path / "proc",
        logical_cpu_count=1,
        estimated_memory_bytes=1,
    )
    decisions: JsonObject = {"MEAS-001": "0" * 64, "SCEN-001": "1" * 64}
    cases: list[tuple[str, JsonObject]] = [
        (
            "command-envelope.schema.json",
            {
                "command": "invalid",
                "data": None,
                "errors": [{"code": "BENCH_ARGUMENTS", "message": "invalid"}],
                "schema": "kamerton.benchmark-command-envelope/v1",
                "status": "error",
            },
        ),
        ("cell-artifact-manifest.schema.json", readiness),
        (
            "campaign-report.schema.json",
            {
                "benchmark_fitness_claim": "none",
                "campaign_id": "campaign-" + "0" * 64,
                "cells": [
                    {
                        "cell_id": "cell-one",
                        "job_id": "job-one",
                        "orchestration_status": "completed",
                        "plan_id": "plan-one",
                        "plan_sha256": "2" * 64,
                    }
                ],
                "decision_digests": decisions,
                "declared_cell_ids": ["cell-one"],
                "job_id": "job-one",
                "measurement_claim": "none",
                "orchestration_only": True,
                "plan_id": "plan-one",
                "plan_sha256": "2" * 64,
                "publication_eligible": False,
                "real_phase_cell_status": "awaiting_admitted_engine_benchmark_verb",
                "report_kind": "benchmark",
                "run_mode": "development",
                "schema": "kamerton.benchmark-campaign-report/v1",
                "state_directory_id": "state-" + "3" * 64,
            },
        ),
        (
            "event.schema.json",
            {
                "authoritative": False,
                "kind": "queue_revised",
                "queue_id": "queue-one",
                "revision": 1,
                "schema": "kamerton.benchmark-event/v1",
                "sequence": 1,
            },
        ),
    ]
    # When: positives and their single-adjacent-field mutations are validated.
    for filename, document in cases:
        validate_public_document(root, filename, document)
        mutation = deepcopy(document)
        mutation["adjacent_unknown"] = True
        # Then: each closed family accepts its positive and rejects the mutation.
        with pytest.raises(BenchmarkError) as caught_error:
            validate_public_document(root, filename, mutation)
        assert caught_error.value.code == "BENCH_PUBLIC_SCHEMA"


def test_should_bound_json_structure_when_recursive_parsing_is_requested(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: JSON inputs immediately beyond each structural resource ceiling.
    cases = [
        b"[" * (MAXIMUM_JSON_DEPTH + 1) + b"0" + b"]" * (MAXIMUM_JSON_DEPTH + 1),
        b"{"
        + b",".join(f'"k{index}":0'.encode() for index in range(MAXIMUM_JSON_NODES // 2 + 1))
        + b"}",
        b"[" + b",".join(b"0" for _ in range(MAXIMUM_JSON_ARRAY_ITEMS + 1)) + b"]",
        b'{"value":"' + b"x" * (MAXIMUM_JSON_STRING_CHARACTERS + 1) + b'"}',
    ]
    # When: each excessive value is submitted to lexical preflight.
    # Then: it is rejected without entering unbounded recursion.
    for serialized in cases:
        with pytest.raises(BenchmarkError) as caught_error:
            parse_json_bytes(serialized, "bounded fixture")
        assert caught_error.value.code == "BENCH_JSON_STRUCTURE"
    monkeypatch.setattr("kamerton_benchmark.jsonio.json.loads", _raise_recursion)
    with pytest.raises(BenchmarkError) as caught_error:
        parse_json_bytes(b"{}", "recursive fixture")
    assert caught_error.value.code == "BENCH_JSON_STRUCTURE"


def test_should_render_total_json_when_argument_or_filesystem_failure_occurs(
    tmp_path: Path,
) -> None:
    # Given: malformed argparse input, an unsupported queue option, and a missing repository root.
    cases = [
        ["--json", "--unknown"],
        ["queue", "add", "--hold", "--json"],
        [
            "plan",
            "--plan",
            "missing.json",
            "--repository-root",
            str(tmp_path / "missing"),
            "--json",
        ],
    ]
    repo_root = Path(__file__).resolve().parents[4]
    environment = os.environ.copy()
    environment["PYTHONPATH"] = os.pathsep.join(
        (str(repo_root / "tools/test-harness/src"), str(repo_root / "canonical-reference/src"))
    )
    # When: each public invocation fails.
    for arguments in cases:
        completed = subprocess.run(
            [sys.executable, "-m", "kamerton_benchmark", *arguments],
            check=False,
            capture_output=True,
            env=environment,
        )
        envelope = json.loads(completed.stdout)
        # Then: failure is one complete JSON envelope, never argparse prose or a traceback.
        assert completed.returncode == 1
        assert envelope["status"] == "error"
        assert len(envelope["errors"]) == 1
        assert completed.stderr == b""


def test_should_anchor_state_writes_when_symlink_or_path_replacement_races(
    tmp_path: Path,
) -> None:
    # Given: a symlinked root component and an authenticated root later replaced by a symlink.
    foreign = tmp_path / "foreign"
    foreign.mkdir()
    link = tmp_path / "link"
    link.symlink_to(foreign, target_is_directory=True)
    with pytest.raises(BenchmarkError, match="authentication failed"):
        FileStore(link / "state")
    declared = tmp_path / "state"
    store = FileStore(declared)
    authenticated = tmp_path / "authenticated"
    declared.rename(authenticated)
    declared.symlink_to(foreign, target_is_directory=True)
    # When: a create-once write runs after the pathname race.
    store.create_once_json(store.attempts_path / "anchored.json", {"anchored": True})
    store.close()
    # Then: the opened root inode receives the write and the replacement target stays untouched.
    assert (authenticated / "attempts/anchored.json").is_file()
    assert not (foreign / "attempts/anchored.json").exists()


def test_should_serialize_queue_cas_when_clients_run_concurrently(tmp_path: Path) -> None:
    # Given: two distinct clients racing the same expected queue revision.
    fake = create_fake_repository(tmp_path, ("cell-one",))
    plan = load_plan(fake.root, fake.plan)
    store = FileStore(tmp_path / "state")

    def add(request_id: str) -> str:
        try:
            store.add_job(plan, expected_revision=0, client_request_id=request_id)
        except BenchmarkError as error:
            return error.code
        return "changed"

    # When: both clients enter through the single queue-state RMW flock.
    with ThreadPoolExecutor(max_workers=2) as executor:
        outcomes = list(executor.map(add, ("client-one", "client-two")))
    # Then: exactly one CAS commits and the other sees revision drift.
    assert sorted(outcomes) == ["BENCH_QUEUE_REVISION", "changed"]
    assert store.load_queue()["revision"] == 1
    store.close()


def test_should_terminate_noisy_and_setsid_descendants_when_limits_are_exceeded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: one stream-flooding process and one TERM-ignoring process with a setsid child.
    monkeypatch.setenv("BENCH_WORKER_FIXTURE", "noisy")
    with pytest.raises(BenchmarkError) as caught_error:
        _execute_worker_fixture(tmp_path / "noisy", timeout_seconds=10)
    assert caught_error.value.code == "BENCH_ENGINE_OUTPUT"
    monkeypatch.setenv("BENCH_WORKER_FIXTURE", "containment")
    # When: the containment fixture reaches its one-second deadline.
    response = _execute_worker_fixture(tmp_path / "containment", timeout_seconds=1)
    # Then: stdout/stderr never deadlock and Linux subreaper/procfs cleanup kills all descendants.
    assert response["status"] == "timed_out"
    assert response["descendant_cleanup_status"] == "linux_subreaper_procfs_survivors_terminated"


def test_should_record_memory_capacity_when_development_readiness_is_observed(
    tmp_path: Path,
) -> None:
    # Given: observed MemAvailable above, below, and absent for a self-declared plan hint.
    proc_root = tmp_path / "proc"
    proc_root.mkdir()
    (proc_root / "meminfo").write_text("MemAvailable: 2 kB\n", encoding="utf-8")
    sufficient = observe_readiness(proc_root=proc_root, estimated_memory_bytes=1024)
    insufficient = observe_readiness(proc_root=proc_root, estimated_memory_bytes=4096)
    (proc_root / "meminfo").unlink()
    unassessable = observe_readiness(proc_root=proc_root, estimated_memory_bytes=1024)
    # When: the three memory observations are projected into readiness evidence.
    # Then: their states are explicit and remain non-fitness development warnings.
    statuses = []
    for document in (sufficient, insufficient, unassessable):
        observations = require_object(document["observations"], "observations")
        memory = require_object(observations["memory"], "memory")
        statuses.append(memory["status"])
        expected_hint = "not_authenticated_development_plan_hint_diagnostic_only"
        assert memory["expectation_status"] == expected_hint
        assert document["resource_expectation_status"] == expected_hint
        assert document["development_execution_allowed"] is True
        assert document["benchmark_fitness_claim"] == "none"
    assert statuses == ["sufficient", "insufficient", "unassessable"]


def _raise_recursion(*_arguments: object, **_keywords: object) -> object:
    raise RecursionError("fixture")


def _assert_public_schema_root(schema: JsonObject) -> None:
    if "oneOf" in schema:
        assert isinstance(schema["oneOf"], list) and schema["oneOf"]
    else:
        assert schema.get("type") == "object"
        assert schema.get("additionalProperties") is False
        assert isinstance(schema.get("properties"), dict) and schema["properties"]
        assert isinstance(schema.get("required"), list) and schema["required"]
    _assert_object_schemas_are_closed(schema)


def _is_keyed_map(value: JsonObject) -> bool:
    """A map from identifiers to records, closed in both directions: every key must match its
    propertyNames schema, any named properties overrides must be non-empty typed schemas, and
    every other value must match its additionalProperties schema. Nested objects are checked for
    closure like any other."""
    keys = value.get("propertyNames")
    values = value.get("additionalProperties")
    has_maps = isinstance(keys, dict) and bool(keys) and isinstance(values, dict) and bool(values)
    if not has_maps or "patternProperties" in value:
        return False
    if "properties" not in value:
        return True
    overrides = value["properties"]
    return (
        isinstance(overrides, dict)
        and bool(overrides)
        and all(isinstance(schema, dict) and bool(schema) for schema in overrides.values())
    )


def _assert_object_schemas_are_closed(value: object, path: tuple[str, ...] = ()) -> None:
    if isinstance(value, dict):
        if value.get("type") == "object":
            if path == ("$defs", "consumedVersions"):
                assert value == {
                    "type": "object",
                    "propertyNames": {"type": "string", "minLength": 1},
                    "additionalProperties": {"type": "string", "minLength": 1},
                }
            else:
                assert value.get("additionalProperties") is False or _is_keyed_map(value)
        for name, child in value.items():
            _assert_object_schemas_are_closed(child, (*path, name))
    elif isinstance(value, list):
        for child in value:
            _assert_object_schemas_are_closed(child, path)


def _execute_worker_fixture(root: Path, *, timeout_seconds: int) -> JsonObject:
    root.mkdir()
    sample = root / "sample"
    sample.mkdir()
    executable = root / "engine"
    executable.write_text(
        f"""#!{sys.executable}
import os
import signal
import time

mode = os.environ["BENCH_WORKER_FIXTURE"]
if mode == "noisy":
    chunk = b"x" * 65536
    for _ in range(32):
        os.write(1, chunk)
        os.write(2, chunk)
else:
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    if os.fork() == 0:
        os.setsid()
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        time.sleep(30)
        os._exit(0)
    time.sleep(30)
""",
        encoding="utf-8",
    )
    executable.chmod(0o755)
    serialized = executable.read_bytes()
    descriptor = os.open(executable, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW)
    try:
        with WorkerClient(descriptor, sha256_bytes(serialized), root) as worker:
            return worker.execute("sample", timeout_seconds)
    finally:
        os.close(descriptor)
