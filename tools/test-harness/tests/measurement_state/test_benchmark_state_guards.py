"""Synthetic custody negatives; no engine numerics or measurement performance is claimed."""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest
from benchmark_adaptive_worker_support import create_initial_states
from kamerton_benchmark.adaptive.adaptive_collection import (
    AdaptiveLimitError,
    AdaptivePrelaunchLimitError,
)
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    load_json,
    require_array,
    require_object,
    sha256_bytes,
)
from kamerton_benchmark.measurement import measurement_state_records as records
from kamerton_benchmark.measurement.measurement_execution import MeasurementContext
from kamerton_benchmark.ordinary.ordinary_train import INITIAL_ROLES
from kamerton_benchmark.results.report import derived_sample_id
from kamerton_benchmark.storage import completion_bytes
from kamerton_benchmark.storage.completion_bytes import read_streamed_file
from kamerton_benchmark.storage.store import FileStore
from kamerton_benchmark.storage.store_io import dispose_owned_files
from kamerton_benchmark.supervision.process_supervision import CLEAN_DESCENDANTS_STATUS

from measurement_state.state_records_support import bind_records_runtime

type OwnedState = tuple[MeasurementContext, JsonObject, JsonObject, list[JsonValue]]


@pytest.fixture
def owned_state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[OwnedState]:
    bind_records_runtime(monkeypatch)
    with closing(FileStore(tmp_path / "state")) as store:
        bundle = store.create_directory(Path("work/fixture"))
        initial = create_initial_states(store, bundle)
        context = cast(
            MeasurementContext,
            SimpleNamespace(store=store, bundle=bundle, cell=SimpleNamespace(operation="train")),
        )
        scope: JsonObject = dict.fromkeys(
            (
                "binding_sha256",
                "cell_id",
                "job_id",
                "plan_sha256",
                "requested_execution_sha256",
                "result_identity",
            ),
            "TEST_ONLY",
        )
        yield context, scope, {"arm": "A", "ordinal": 0, "pair_index": 0}, initial


def leased_sample(state: OwnedState, binding: dict[str, str] | None = None) -> Path:
    context, scope, position, initial = state
    sample = context.bundle / "samples" / derived_sample_id(scope, position)
    inputs: list[JsonValue] = [
        records.lease_initial_state(
            context.store, context.bundle, sample, role, require_object(value, "initial")
        )
        for role, value in zip(INITIAL_ROLES, initial, strict=True)
    ]
    request: JsonObject = {"inputs": inputs, "expected_outputs": []}
    context.store.create_once_json(sample / "request.json", request)
    if binding is not None:
        binding["sha256"] = sha256_bytes(canonical_json_bytes(request))
    context.store.create_once_json(
        sample / "worker-response.json",
        {
            "status": "failed",
            "descendant_cleanup_status": CLEAN_DESCENDANTS_STATUS,
            "duration_ns": 17,
            "exit_code": 1,
        },
    )
    return sample


@pytest.mark.parametrize(
    "link", [pytest.param("symlink", id="symlink"), pytest.param("hardlink", id="hardlink")]
)
def test_should_record_fingerprint_failure_when_a_declared_state_becomes_unsafe(
    owned_state: OwnedState,
    link: str,
) -> None:
    # Given: owned leases and a declared state replaced by an unsafe link after execution.
    context, scope, position, _ = owned_state
    original = BenchmarkError("TEST_ONLY_ENGINE_FAILED", "original invocation failure")

    def fail(binding: dict[str, str]) -> JsonObject:
        sample = leased_sample(owned_state, binding)
        state = sample / "inputs" / next(iter(INITIAL_ROLES))
        peer = sample / "TEST_ONLY-peer"
        state.rename(peer)
        if link == "symlink":
            state.symlink_to(peer)
        else:
            os.link(peer, state)
        raise original

    # When: the post-clock fingerprint cannot safely admit that declared inode.
    with pytest.raises(BenchmarkError) as caught:
        records.run_recorded_sample(context, scope, position, 1, fail)
    sample = context.bundle / "samples" / derived_sample_id(scope, position)
    record = load_json(sample / "state-record.json", "terminal record")
    # Then: the original error and failed terminal evidence survive, without state deletion.
    assert caught.value is original and record["status"] == "failed"
    assert record["fingerprint_errors"] and record["cleanup"] == "retained_for_recovery"
    assert not (sample / "state-disposition.json").exists()
    assert list((sample / "inputs").iterdir())


@pytest.mark.parametrize(
    "stage", [pytest.param("record", id="record"), pytest.param("cleanup", id="cleanup")]
)
def test_should_chain_original_failure_when_terminal_persistence_or_cleanup_fails(
    owned_state: OwnedState,
    monkeypatch: pytest.MonkeyPatch,
    stage: str,
) -> None:
    # Given: an ordinary failed invocation and a separate record/cleanup I/O failure.
    context, scope, position, _ = owned_state
    original = BenchmarkError("TEST_ONLY_ENGINE_FAILED", "original invocation failure")
    write = FileStore.create_once_json

    def persist(store: FileStore, path: Path, value: JsonValue, *, document_kind: str = "") -> None:
        if path.name == "state-record.json":
            raise OSError("TEST_ONLY record failure")
        write(store, path, value, document_kind=document_kind)

    def cleanup(*_args: object, inference: bool = False) -> None:
        assert inference is False
        raise OSError("TEST_ONLY cleanup failure")

    monkeypatch.setattr(FileStore, "create_once_json", persist) if stage == "record" else (
        monkeypatch.setattr(records, "_release_and_remove", cleanup)
    )

    def fail(binding: dict[str, str]) -> JsonObject:
        leased_sample(owned_state, binding)
        raise original

    # When: persistence cannot safely finish the failed attempt's lifecycle.
    with pytest.raises(OSError, match="TEST_ONLY") as caught:
        records.run_recorded_sample(context, scope, position, 1, fail)
    sample = context.bundle / "samples" / derived_sample_id(scope, position)
    # Then: the original exception is chained and scratch is retained, never called success.
    assert caught.value.__cause__ is original and list((sample / "inputs").iterdir())
    assert (sample / "state-record.json").exists() is (stage == "cleanup")
    if stage == "cleanup":
        assert load_json(sample / "state-record.json", "record")["status"] == "failed"


@pytest.mark.parametrize(
    "mutation", [pytest.param("source", id="source"), pytest.param("destination", id="destination")]
)
def test_should_refuse_a_lease_when_initial_bytes_or_destination_differ(
    owned_state: OwnedState,
    mutation: str,
) -> None:
    # Given: the initial report binds a single owned source state.
    context, _, _, initial = owned_state
    role = next(iter(INITIAL_ROLES))
    reference = require_object(initial[0], "initial")
    sample = context.bundle / "samples/TEST_ONLY-lease"
    if mutation == "source":
        (context.bundle / "preparation" / str(reference["path"])).write_bytes(b"changed")
    else:
        context.store.create_once_bytes(sample / "inputs" / role, b"existing")
    # When: lease admission checks the bytes and the create-once destination.
    diagnostic = (
        "initial state changed before lease"
        if mutation == "source"
        else ("state lease destination already exists")
    )
    with pytest.raises(BenchmarkError, match=diagnostic):
        records.lease_initial_state(context.store, context.bundle, sample, role, reference)
    # Then: neither a changed source nor existing destination is replaced by a lease.
    assert (context.bundle / "preparation" / str(reference["path"])).exists()


@pytest.mark.parametrize(
    "mutation",
    [
        pytest.param("transient", id="post-record-mutation"),
        pytest.param("leased", id="leased-identity"),
        pytest.param("return", id="return-clobber"),
    ],
)
def test_should_keep_scratch_when_cleanup_cannot_revalidate_owned_states(
    owned_state: OwnedState,
    mutation: str,
) -> None:
    # Given: durable fingerprints of leased states, before any cleanup deletion.
    context, _, _, initial = owned_state
    sample = leased_sample(owned_state)
    fingerprints = records.state_file_records(context.bundle, sample / "inputs")
    state = sample / "inputs" / next(iter(INITIAL_ROLES))
    if mutation in {"transient", "leased"}:
        state.write_bytes(b"changed")
        if mutation == "leased":
            fingerprints = records.state_file_records(context.bundle, sample / "inputs")
    else:
        reference = require_object(initial[0], "initial")
        (context.bundle / "preparation" / str(reference["path"])).write_bytes(b"existing")
    diagnostics = {
        "transient": "transient changed after durable record",
        "leased": "leased initial state changed",
        "return": "initial-state return would replace bytes",
    }
    # When: cleanup rechecks the recorded transient and original initial-state identities.
    with pytest.raises(BenchmarkError, match=diagnostics[mutation]):
        records._release_and_remove(context.store, context.bundle, sample, fingerprints)
    # Then: refusal leaves custody and does not emit a successful disposition.
    assert state.exists() and not (sample / "state-disposition.json").exists()


def test_should_refuse_final_disposal_when_initial_state_was_mutated(
    owned_state: OwnedState,
) -> None:
    # Given: one initial state no longer matches its retained initialization report.
    context, _, _, initial = owned_state
    path = context.bundle / "preparation" / str(require_object(initial[0], "initial")["path"])
    path.write_bytes(b"changed")
    # When: point completion tries to dispose the last initial state.
    with pytest.raises(BenchmarkError, match="initial state changed before final disposal"):
        records.finish_point(context.store, context.bundle, {})
    # Then: no final disposition or state deletion is performed.
    assert path.exists() and not (context.bundle / "state-point-finished.json").exists()


@pytest.mark.parametrize(
    "stage", [pytest.param("open", id="open-race"), pytest.param("consume", id="consume-io")]
)
def test_should_code_stream_io_failure_when_a_declared_completion_cannot_be_read(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    stage: str,
) -> None:
    # Given: a declared completion whose open or read fails after admission.
    state = tmp_path / "state"
    state.write_bytes(b"owned state")
    opened: list[int] = []
    original_open = os.open

    def open_file(*_args: object, **_kwargs: object) -> int:
        raise OSError("TEST_ONLY open race")

    def read(_descriptor: int, _count: int) -> bytes:
        raise OSError("TEST_ONLY consume failure")

    descriptor = original_open(tmp_path, os.O_RDONLY | os.O_DIRECTORY)
    if stage == "open":
        monkeypatch.setattr(os, "open", open_file)
    else:
        monkeypatch.setattr(os, "read", read)
        original_metadata = completion_bytes.file_metadata

        def metadata(value: int) -> tuple[int, ...]:
            opened.append(value)
            return original_metadata(value)

        monkeypatch.setattr(completion_bytes, "file_metadata", metadata)
    # When: the ordinary completion drain translates filesystem errors to its coded boundary.
    try:
        with pytest.raises(BenchmarkError, match=r"cannot .*admitted state"):
            read_streamed_file("state", descriptor, "state")
    finally:
        os.close(descriptor)
    # Then: post-open failure also closes its owned descriptor.
    for value in opened:
        with pytest.raises(OSError):
            os.fstat(value)


def test_should_restore_prelaunch_leases_only_when_execute_was_never_exchanged(
    owned_state: OwnedState,
) -> None:
    # Given: prepared states and an explicit pre-launch deadline, not an unknown live launch.
    context, scope, position, initial = owned_state

    def expire(binding: dict[str, str]) -> JsonObject:
        sample = leased_sample(owned_state, binding)
        (sample / "worker-response.json").unlink()
        raise AdaptivePrelaunchLimitError("wall_time_seconds")

    # When: the deadline is known to precede every execute exchange.
    with pytest.raises(AdaptivePrelaunchLimitError):
        records.run_recorded_sample(context, scope, position, 1, expire)
    sample = context.bundle / "samples" / derived_sample_id(scope, position)
    record = load_json(sample / "state-record.json", "record")
    # Then: the interrupted non-timing record is durable and original states are returned.
    assert record["status"] == "interrupted" and record["launch_status"] == "not_started"
    assert record["checks"] == {"status": "not_claimed", "reason": "wall_time_seconds"}
    assert record["worker_response"] is None and not list((sample / "inputs").iterdir())
    assert all(
        (context.bundle / "preparation" / str(require_object(value, "initial")["path"])).exists()
        for value in initial
    )


def test_should_retain_unknown_launch_scratch_when_a_wall_signal_has_no_prelaunch_proof(
    owned_state: OwnedState,
) -> None:
    # Given: a wall-limit signal without either a response or proof that execute was not sent.
    context, scope, position, _ = owned_state
    original = AdaptiveLimitError("wall_time_seconds")

    def expire(binding: dict[str, str]) -> JsonObject:
        sample = leased_sample(owned_state, binding)
        (sample / "worker-response.json").unlink()
        raise original

    # When: the controller cannot establish absence of a live consumer.
    with pytest.raises(AdaptiveLimitError) as caught:
        records.run_recorded_sample(context, scope, position, 1, expire)
    sample = context.bundle / "samples" / derived_sample_id(scope, position)
    record = load_json(sample / "state-record.json", "record")
    # Then: an unknown launch remains interrupted and retained, not eligible for lease return.
    assert caught.value is original and record["status"] == "interrupted"
    assert record["launch_status"] == "unknown" and record["cleanup"] == "retained_for_recovery"
    assert list((sample / "inputs").iterdir()) and not (sample / "state-disposition.json").exists()


@pytest.mark.parametrize(
    "field",
    [
        pytest.param("inputs", id="input-prefix"),
        pytest.param("expected_outputs", id="output-prefix"),
    ],
)
def test_should_read_no_declared_states_when_bound_request_has_an_invalid_prefix(
    owned_state: OwnedState, monkeypatch: pytest.MonkeyPatch, field: str
) -> None:
    # Given: even a digest-matching request must confine all declarations before fingerprinting.
    context, _, _, _ = owned_state
    binding: dict[str, str] = {}
    sample = leased_sample(owned_state, binding)
    request = load_json(sample / "request.json", "request")
    request[field] = [*require_array(request[field], "declarations"), {"path": "elsewhere/state"}]
    serialized = canonical_json_bytes(request)
    (sample / "request.json").write_bytes(serialized)
    binding["sha256"] = sha256_bytes(serialized)

    def fingerprint(*_args: object) -> JsonObject:
        pytest.fail("prefix admission must precede every state read")

    monkeypatch.setattr(records, "stream_file_record", fingerprint)
    # When: writer-side declaration admission sees a path outside its selected prefix.
    observed, errors = records._transient_files(context.bundle, sample, binding)
    # Then: nothing is fingerprinted and the explicit path refusal can be durably recorded.
    assert not observed and len(errors) == 1
    assert require_object(errors[0], "error")["code"] == "BENCH_PATH"
    assert list((sample / "inputs").iterdir())


def test_should_preserve_nested_io_cause_when_cleanup_also_has_an_invocation_failure(
    owned_state: OwnedState, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: an engine error plus a cleanup BenchmarkError with its own useful OSError cause.
    context, scope, position, _ = owned_state
    original = BenchmarkError("TEST_ONLY_ENGINE_FAILED", "original invocation failure")
    io_error = OSError("TEST_ONLY nested I/O cause")

    def cleanup(*_args: object, inference: bool = False) -> None:
        assert inference is False
        raise BenchmarkError("BENCH_FILE_READ", "cleanup failed") from io_error

    def fail(binding: dict[str, str]) -> JsonObject:
        leased_sample(owned_state, binding)
        raise original

    monkeypatch.setattr(records, "_release_and_remove", cleanup)
    # When: the failure lifecycle encounters a second exception with an existing cause.
    with pytest.raises(BenchmarkError, match="cleanup failed") as caught:
        records.run_recorded_sample(context, scope, position, 1, fail)
    # Then: the actual I/O cause, original exception context and durable failed record survive.
    assert caught.value.__cause__ is io_error and caught.value.__context__ is original
    assert any("Original invocation failure" in note for note in caught.value.__notes__)
    sample = context.bundle / "samples" / derived_sample_id(scope, position)
    assert load_json(sample / "state-record.json", "record")["status"] == "failed"
    assert list((sample / "inputs").iterdir())


@pytest.mark.parametrize(
    "operation",
    [
        pytest.param("return", id="return-parent-before-any-move"),
        pytest.param("remove", id="unlink-parent-before-any-move"),
    ],
)
def test_should_change_no_files_when_a_later_disposition_parent_is_a_symlink(
    tmp_path: Path, operation: str
) -> None:
    # Given: a valid first return and a later malicious parent pointing outside the owned root.
    root, outside = tmp_path / "owned", tmp_path / "outside"
    root.mkdir()
    outside.mkdir()
    (root / "first").write_bytes(b"owned first")
    (root / "second").write_bytes(b"owned second")
    (outside / "victim").write_bytes(b"outside")
    (root / "poison").symlink_to(outside, target_is_directory=True)
    returns = {root / "first": root / "returned"}
    if operation == "return":
        returns[root / "second"] = root / "poison/new"
    removals = [root / "poison/victim"] if operation == "remove" else []
    # When: all nofollow parents are admitted before the first rename or unlink.
    with pytest.raises(BenchmarkError, match="authentication failed") as caught:
        dispose_owned_files(root, returns, removals)
    # Then: neither early owned files nor outside files are partially disposed.
    assert caught.value.code == "BENCH_STATE_ROOT"
    assert (root / "first").read_bytes() == b"owned first" and not (root / "returned").exists()
    assert (root / "second").read_bytes() == b"owned second"
    assert (outside / "victim").read_bytes() == b"outside" and not (outside / "new").exists()
