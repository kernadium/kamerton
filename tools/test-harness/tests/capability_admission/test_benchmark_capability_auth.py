"""Focused retained build and capability authentication tests."""

from __future__ import annotations

import copy
import os
import subprocess
from collections.abc import Callable
from pathlib import Path

import pytest
from benchmark_capability_answer_support import synthetic_capability_format
from benchmark_fake_engine import _residency_rows
from benchmark_support import LOAD_SAFE_SUBPROCESS_TIMEOUT_SECONDS, tiny_dotnet_cell
from jsonschema import Draft202012Validator, ValidationError
from kamerton_benchmark.forward_session.route_outputs import dotnet_outputs
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    load_json,
    require_array,
    require_object,
    require_string,
    sha256_bytes,
    sha256_file,
    validate_public_document,
)
from kamerton_benchmark.ordinary.ordinary_requests import capability_request
from kamerton_benchmark.results import verify
from kamerton_benchmark.results.evidence import verify_dotnet_capabilities
from kamerton_benchmark.results.report import derived_request_id
from kamerton_benchmark.runtime.build_stamp import require_current_stamp
from kamerton_benchmark.runtime.dotnet_adapters import dotnet_adapter
from kamerton_benchmark.runtime.registry import verify_capability_scope, verify_engine_binding
from kamerton_benchmark.runtime.source_binding import capture_source_binding
from kamerton_benchmark.storage.capability_payloads import verify_capability_payloads

_DOTNET_EDUCATIONAL_ADMITTED_ROUTE_COUNT = 2


@pytest.mark.parametrize(
    "arm",
    [
        pytest.param("warmup", id="warmup"),
        pytest.param("A", id="arm-a"),
        pytest.param("B", id="arm-b"),
    ],
)
def test_should_preserve_identity_projection_when_execution_and_replay_share_derivation(
    arm: str,
) -> None:
    # Given: the identity projection fields plus unrelated scope and sample data.
    scope: JsonObject = {
        "binding_sha256": "binding",
        "cell_id": "cell",
        "job_id": "job",
        "plan_sha256": "plan",
        "requested_execution_sha256": "execution",
        "result_identity": "result",
        "unrelated": "must not affect identity",
    }
    position: JsonObject = {
        "arm": arm,
        "ordinal": 0,
        "pair_index": None if arm == "warmup" else 0,
        "duration_ns": 1,
    }
    expected_projection: JsonObject = {
        "arm": arm,
        "binding_sha256": "binding",
        "cell_id": "cell",
        "job_id": "job",
        "ordinal": 0,
        "pair_index": None if arm == "warmup" else 0,
        "plan_sha256": "plan",
        "requested_execution_sha256": "execution",
        "result_identity": "result",
    }
    expected_sample = "sample-" + sha256_bytes(canonical_json_bytes(expected_projection))
    expected_request = "request-" + sha256_bytes(
        canonical_json_bytes(
            {
                "binding_sha256": "binding",
                "requested_execution_sha256": "execution",
                "sample_id": expected_sample,
            }
        )
    )
    # When: execution and replay select their shared closed identity projections.
    sample_id = verify.derived_sample_id(scope, position)
    request_id = derived_request_id(scope, sample_id)
    # Then: the exact prior byte identities remain unchanged for warmup and both arms.
    assert sample_id == expected_sample
    assert request_id == expected_request


@pytest.mark.parametrize(
    "status",
    [
        pytest.param("implemented", id="implemented"),
        pytest.param("not_started", id="not-started"),
    ],
)
def test_should_accept_residency_shape_when_declared_status_is_current(status: str) -> None:
    # Given: a synthetic schema control, not actual build-roster evidence.
    capabilities = synthetic_capability_format(_residency_rows())
    rows = require_array(capabilities["training_state_residency"], "rows")
    for row in rows:
        require_object(row, "row")["status"] = status
    root = Path(__file__).resolve().parents[4]
    schema = load_json(root / "benchmarks/schemas/cell-artifact-manifest.schema.json", "schema")

    # When: the production schema reads the complete five-field projection.
    validator = Draft202012Validator({"$defs": schema["$defs"], "$ref": "#/$defs/capabilities"})
    errors = list(validator.iter_errors(capabilities))

    # Then: both statuses are legal declarations, not timing/conformance eligibility.
    assert errors == []
    if status == "implemented":
        _assert_educational_residency({"capabilities": capabilities})


@pytest.mark.parametrize(
    "mutation",
    [
        pytest.param("missing-roster", id="missing-roster"),
        pytest.param("missing-residency", id="missing-residency"),
        pytest.param("missing-repeatability", id="missing-repeatability"),
        pytest.param("empty-repeatability", id="empty-repeatability"),
        pytest.param("bad-digest", id="bad-digest"),
        pytest.param("missing-status", id="missing-status"),
        pytest.param("null-route", id="null-route"),
        pytest.param("n/a", id="not-applicable-status"),
        pytest.param("will-not", id="will-not-status"),
        pytest.param("extra-field", id="extra-field"),
    ],
)
def test_should_reject_capability_shape_when_protocol_fields_are_invalid(mutation: str) -> None:
    # Given: a current schema projection with one missing or malformed field.
    capabilities = synthetic_capability_format(_residency_rows())
    first = require_object(
        require_array(capabilities["training_state_residency"], "rows")[0], "row"
    )
    mutations: dict[str, Callable[[], object]] = {
        "missing-roster": lambda: capabilities.pop("selftest_fixture_roster_sha256"),
        "missing-residency": lambda: capabilities.pop("training_state_residency"),
        "missing-repeatability": lambda: capabilities.pop("repeatability"),
        "empty-repeatability": lambda: capabilities.update(repeatability=[]),
        "bad-digest": lambda: capabilities.update(selftest_fixture_roster_sha256=""),
        "missing-status": lambda: first.pop("status"),
        "null-route": lambda: first.update(resolved_execution=None),
        "n/a": lambda: first.update(status="not_applicable"),
        "will-not": lambda: first.update(status="will_not"),
        "extra-field": lambda: first.update(reason="invented"),
    }
    root = Path(__file__).resolve().parents[4]
    schema = load_json(root / "benchmarks/schemas/cell-artifact-manifest.schema.json", "schema")

    # When: the same production schema validates the malformed projection.
    validator = Draft202012Validator({"$defs": schema["$defs"], "$ref": "#/$defs/capabilities"})
    # A negative control must begin from an accepted shape, not another missing field.
    validator.validate(capabilities)
    mutations[mutation]()
    with pytest.raises(ValidationError) as caught_error:
        validator.validate(capabilities)
    # Then: no missing roster/residency field or forbidden status is silently defaulted.
    assert caught_error.value.validator in {
        "required",
        "pattern",
        "type",
        "enum",
        "additionalProperties",
        "minItems",
    }


def test_should_reject_binding_when_same_named_assembly_is_not_executable_sibling() -> None:
    # Given: a retained binding that substitutes a same-named decoy assembly digest.
    exact_digest = "a" * 64
    decoy_digest = "f" * 64
    inputs: list[JsonValue] = [{"byte_count": 1, "path": "input.txt", "sha256": exact_digest}]
    outputs: list[JsonValue] = [
        {
            "byte_count": 1,
            "path": "build/bin/Kamerton.Educational.dll",
            "sha256": exact_digest,
        },
        {"byte_count": 1, "path": "build/bin/runner", "sha256": exact_digest},
        {
            "byte_count": 1,
            "path": "build/decoy/Kamerton.Educational.dll",
            "sha256": decoy_digest,
        },
    ]
    binding: JsonObject = {
        "build_input_closure_sha256": sha256_bytes(canonical_json_bytes(inputs)),
        "build_input_files": inputs,
        "build_output_closure_sha256": sha256_bytes(canonical_json_bytes(outputs)),
        "build_output_files": outputs,
        "educational_assembly_sha256": decoy_digest,
        "engine_id": "dotnet_educational",
        "executable_byte_count": 1,
        "executable_path": "build/bin/runner",
        "executable_sha256": exact_digest,
    }
    raw: JsonObject = {
        "binding": binding,
        "binding_sha256": sha256_bytes(canonical_json_bytes(binding)),
    }

    # When: the retained engine binding is independently replayed.
    with pytest.raises(BenchmarkError) as caught_error:
        verify_engine_binding(raw)
    # Then: only the executable's exact sibling assembly can authenticate its producer.
    assert caught_error.value.code == "BENCH_BINDING_REPLAY"
    assert str(caught_error.value) == "producer assembly receipt differs"


@pytest.mark.parametrize(
    "engine_id",
    [
        pytest.param("dotnet_educational", id="educational"),
        pytest.param("dotnet_optimized", id="optimized"),
    ],
)
def test_should_verify_current_provenance_when_real_educational_capabilities_runs(
    tmp_path: Path, engine_id: str
) -> None:
    # Given: an actual .NET producer and its own existing registered development scope.
    root = Path(__file__).resolve().parents[4]
    adapter = dotnet_adapter(engine_id)
    family = "Educational" if engine_id == "dotnet_educational" else "Optimized"
    binary = _gate_built_runner(root, family)
    requested = tiny_dotnet_cell(root, engine_id).requested_execution
    request_id = "request-" + "1" * 64
    request = capability_request(request_id, requested)
    (tmp_path / "outputs").mkdir()
    (tmp_path / "request.json").write_bytes(canonical_json_bytes(request))

    # When: the selected real process emits its own (distinct) capability evidence schema branch.
    completed = subprocess.run(
        [
            os.fspath(binary / f"Kamerton.{family}.Runner"),
            "capabilities",
            "--request",
            "request.json",
            "--report",
            "outputs/report.json",
        ],
        cwd=tmp_path,
        check=False,
        capture_output=True,
        timeout=LOAD_SAFE_SUBPROCESS_TIMEOUT_SECONDS,
    )
    assert completed.returncode == 0, completed.stdout.decode() + completed.stderr.decode()
    report = load_json(tmp_path / "outputs/report.json", "real report", canonical=True)
    evidence = load_json(tmp_path / "outputs/capability.json", "real evidence", canonical=True)
    producer_sha = sha256_file(binary / adapter.assembly_name)
    raw: JsonObject = {
        "requested_execution": requested,
        "binding": {
            "engine_id": requested["engine_id"],
            "backend_id": requested["backend_id"],
            adapter.assembly_field: producer_sha,
        },
    }
    output = require_object(require_array(report["outputs"], "outputs")[0], "output")
    binding: JsonObject = {
        "engine_id": requested["engine_id"],
        "producer_identity_sha256": producer_sha,
    }

    # Then: the live capability verifier accepts the real closed envelope and producer joins.
    validate_public_document(root, "cell-artifact-manifest.schema.json", request)
    validate_public_document(root, "cell-artifact-manifest.schema.json", report)
    verify_capability_payloads(tmp_path / "outputs/capability.json", evidence)
    verify_dotnet_capabilities(request, report, evidence, output, binding)
    _assert_educational_residency(report, evidence)
    assert report["provenance"] == {
        "snapshots": [],
        "train_steps": [],
        "selftest": None,
        "update_evidence": None,
        "source_state_configuration_sha256": None,
    }
    for field in require_object(report["provenance"], "provenance"):
        malformed = copy.deepcopy(report)
        del require_object(malformed["provenance"], "provenance")[field]
        with pytest.raises(BenchmarkError):
            validate_public_document(root, "cell-artifact-manifest.schema.json", malformed)
        with pytest.raises(BenchmarkError, match="provenance differs"):
            verify_capability_scope(raw, request, malformed, evidence)
    malformed_provenance = copy.deepcopy(report)
    malformed_provenance["provenance"] = {"implementation_status": "capability_query"}
    with pytest.raises(BenchmarkError):
        validate_public_document(root, "cell-artifact-manifest.schema.json", malformed_provenance)
    with pytest.raises(BenchmarkError, match="provenance differs"):
        verify_capability_scope(raw, request, malformed_provenance, evidence)


def _assert_educational_residency(report: JsonObject, evidence: JsonObject | None = None) -> None:
    capabilities = require_object(report["capabilities"], "capabilities")
    assert set(capabilities) == {
        "device_rows",
        "dtype_denominator_id",
        "predicate_rows",
        "repeatability",
        "selftest_fixture_roster_sha256",
        "training_state_residency",
    } | ({"resident_forward_sequence"} if evidence is not None else set())
    residency = require_array(capabilities["training_state_residency"], "residency")
    assert len(residency) == _DOTNET_EDUCATIONAL_ADMITTED_ROUTE_COUNT
    assert all(require_object(row, "residency row")["status"] == "implemented" for row in residency)
    if evidence is None:
        return
    sequence = require_array(capabilities["resident_forward_sequence"], "resident sequence")
    assert evidence["resident_forward_sequence"] == sequence == residency
    root = Path(__file__).resolve().parents[4]
    absent = copy.deepcopy(evidence)
    del absent["resident_forward_sequence"]
    validate_public_document(root, "cell-artifact-manifest.schema.json", absent)
    for mutation in ("extra-field", "wrong-type"):
        malformed = copy.deepcopy(evidence)
        rows = require_array(malformed["resident_forward_sequence"], "resident sequence")
        if mutation == "extra-field":
            require_object(rows[0], "resident row")["unexpected"] = True
        else:
            rows[0] = "not-a-resident-row"
        with pytest.raises(BenchmarkError, match="validation failed"):
            validate_public_document(root, "cell-artifact-manifest.schema.json", malformed)


def _gate_built_runner(root: Path, family: str = "Educational") -> Path:
    layout = load_json(root / "spec/dotnet-package-layout.json", "package layout")
    framework = require_object(layout["sdk"], "sdk")["target_framework"]
    binary = root / f"build/dotnet/bin/Kamerton.{family}.Runner/Release/{framework}"
    for name in (f"Kamerton.{family}.Runner", f"Kamerton.{family}.dll"):
        assert (binary / name).is_file(), (
            f"Run the registered .NET build gate first: missing {name}"
        )
    engine_id = f"dotnet_{family.lower()}"
    adapter = dotnet_adapter(engine_id)
    tree = require_string(capture_source_binding(root, engine_id)["source_tree"], "source tree")
    _argv, outputs, _runtime = dotnet_outputs(
        root, engine_id, {"backend_id": adapter.backend_id, "provider_id": adapter.provider_id}
    )
    # The files exist; they must also have been built from the sources that are committed now.
    require_current_stamp(root, engine_id, tree, outputs)
    return binary
