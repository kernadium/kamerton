"""Closed report syntax controls; synthetic identities never qualify an engine or timing."""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import pytest
from benchmark_registered_runtime_support import registered_repository
from benchmark_replay_support import synthetic_execution
from kamerton_benchmark.cli import COMMAND_SCHEMA
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    load_json,
    require_array,
    require_object,
    require_string,
    validate_public_document,
)
from kamerton_benchmark.measurement.measurement_report import measurement_campaign
from kamerton_benchmark.repeatability.assessment import assess_fingerprints, execution_fingerprint
from kamerton_benchmark.runtime.interpreted_runtime import (
    _INTERPRETED_ADMISSIONS,
    capture_runtime_identity,
    interpreted_build_configuration,
)
from kamerton_benchmark.runtime.registered_runtime import has_registered_runtime
from kamerton_benchmark.runtime.source_binding import source_projection
from registered_runtimes.test_interpreted_runtime import runtime_control
from repeatability.test_benchmark_repeatability import (
    _fingerprint as synthetic_repeatability_fingerprint,
)
from repeatability.test_benchmark_repeatability import _observed

import measurement.test_benchmark_measurement_execution as measurement_fixtures
from measurement.test_benchmark_measurement_build import located_source_git as source_git_fixture

_ROOT = Path(__file__).resolve().parents[4]
measured_bundle = measurement_fixtures.measured_bundle
registered_source_git = source_git_fixture


def test_should_match_runtime_engine_enums_when_actual_admissions_are_enumerated() -> None:
    # Given: the report schema and the actual engine registry, not a second hand-kept list.
    schema = load_json(_ROOT / "benchmarks/schemas/command-envelope.schema.json", "schema")
    definitions = require_object(schema["$defs"], "definitions")
    registry = load_json(_ROOT / "spec/engines.json", "engines")
    engines = [
        require_string(require_object(row, "engine")["engine_id"], "engine id")
        for row in require_array(registry["engines"], "engines")
    ]
    # When: each runtime's public schema enum is read alongside its implemented admission seam.
    actual: dict[str, list[str]] = {}
    for name in ("measurementInterpretedRuntime", "measurementRegisteredRuntime"):
        properties = require_object(require_object(definitions[name], name)["properties"], name)
        constraint = require_object(properties["engine_id"], "engine")
        choices = (
            [constraint["const"]]
            if "const" in constraint
            else require_array(constraint["enum"], name)
        )
        actual[name] = [require_string(value, "admitted engine") for value in choices]
    # Then: neither schema can omit or invent a route relative to its existing implementation.
    assert sorted(actual["measurementInterpretedRuntime"]) == sorted(_INTERPRETED_ADMISSIONS)
    assert sorted(actual["measurementRegisteredRuntime"]) == sorted(
        engine for engine in engines if has_registered_runtime(engine)
    )


def envelope_for(report: JsonObject) -> JsonObject:
    return {
        "schema": COMMAND_SCHEMA,
        "command": "report",
        "status": "success",
        "data": measurement_campaign([report]),
        "errors": [],
    }


@pytest.mark.parametrize(
    "fault",
    ["target", "exception", "fix", "declaration", "missing"],
    ids=[
        "wrong-required-target",
        "fabricated-cost-exception",
        "mismatch-without-fix",
        "invented-engine-declaration",
        "missing-assessment",
    ],
)
def test_should_refuse_fabricated_repeatability_when_closed_report_is_validated(
    measured_bundle: Path,
    fault: str,
) -> None:
    # Given: a report with an actual synthetic two-run-or-more output observation.
    report = load_json(measured_bundle / "report.json", "report")
    validate_public_document(_ROOT, "command-envelope.schema.json", envelope_for(report))
    assessment = require_object(report["repeatability"], "observed repeatability")
    # When: syntax claims an unsupported outcome or changes the required target into a claim.
    if fault == "target":
        assessment["required_target"] = "not_repeatable"
    elif fault == "exception":
        require_object(assessment["cost_exception"], "cost")["status"] = "qualified"
    elif fault == "fix":
        assessment.update(
            status="mismatched", reason="bound_output_fingerprints_differ", fix_required=False
        )
    elif fault == "declaration":
        assessment["declaration"] = "repeatable"
    else:
        report.pop("repeatability")
    # Then: the unsigned proposed schema does not grant an engine or cost exception.
    with pytest.raises(BenchmarkError, match="validation failed"):
        validate_public_document(_ROOT, "command-envelope.schema.json", envelope_for(report))


def _mismatched_assessment() -> JsonObject:
    """The real assessor's record for two same-work executions whose outputs differ."""
    binding, request, report = synthetic_execution(1)
    require_object(require_array(report["outputs"], "outputs")[1], "output")["sha256"] = "8" * 64
    return assess_fingerprints(
        [
            synthetic_repeatability_fingerprint(0),
            execution_fingerprint(binding, request, report, 2, _observed(1)),
        ]
    )


@pytest.mark.parametrize(
    "fault",
    [
        pytest.param(None, id="control"),
        pytest.param("difference-on-match", id="difference-on-matched-cohort"),
        pytest.param("invented-size", id="invented-value-difference"),
    ],
)
def test_should_admit_only_an_unmeasured_difference_record_when_a_mismatch_is_reported(
    measured_bundle: Path, fault: str | None
) -> None:
    # Given: a report carrying the real assessor's mismatch record, or one adjacent fabrication.
    report = load_json(measured_bundle / "report.json", "report")
    matched = require_object(report["repeatability"], "observed repeatability")
    assert matched["status"] == "matched"
    assessment = _mismatched_assessment()
    report["repeatability"] = assessment
    if fault == "difference-on-match":
        report["repeatability"] = matched
        cohort = require_object(require_array(matched["cohorts"], "cohorts")[0], "cohort")
        cohort["differing_outputs"] = ["next_parameters"]
    elif fault == "invented-size":
        cohort = require_object(require_array(assessment["cohorts"], "cohorts")[0], "cohort")
        require_object(cohort["value_difference"], "difference")["status"] = "measured"
    # When: the closed public schema validates the envelope.
    # Then: the honest record passes; a difference on a match or an invented size is refused.
    if fault is None:
        validate_public_document(_ROOT, "command-envelope.schema.json", envelope_for(report))
    else:
        with pytest.raises(BenchmarkError, match="validation failed"):
            validate_public_document(_ROOT, "command-envelope.schema.json", envelope_for(report))


def interpreted_report(bundle: Path, root: Path, engine: str) -> tuple[JsonObject, JsonObject]:
    report = copy.deepcopy(load_json(bundle / "report.json", "synthetic cell report"))
    producer, packages = runtime_control(root, engine_id=engine)
    identity = capture_runtime_identity(root, Path(sys.executable), producer, packages)
    route = require_object(report["route_identity"], "route")
    route.update(
        engine_id=engine,
        **source_projection(identity),
        executable_sha256=require_object(identity["executable"], "binary")["sha256"],
        build_configuration=interpreted_build_configuration(identity),
    )
    require_object(report["requested_execution"], "execution")["engine_id"] = engine
    return report, identity


@pytest.mark.parametrize(
    "engine",
    [
        pytest.param("python_triton", id="triton"),
        pytest.param("python_jax", id="jax"),
        pytest.param("python_iree", id="iree"),
    ],
)
def test_should_expose_interpreted_build_absence_when_existing_runtime_form_is_reported(
    measured_bundle: Path, tmp_path: Path, engine: str
) -> None:
    # Given: a fake transaction and explicit synthetic package/source facts, never qualification.
    report, identity = interpreted_report(measured_bundle, tmp_path, engine)
    # When: the existing campaign projection is wrapped in its ordinary public envelope.
    validate_public_document(_ROOT, "command-envelope.schema.json", envelope_for(report))
    # Then: no compiled flags/commands/artifacts are invented to make the interpreted report pass.
    configuration = require_object(
        require_object(report["route_identity"], "route")["build_configuration"], "build"
    )
    assert set(configuration) == {
        "kind",
        "basis",
        "build_artifacts",
        "runtime_identity",
        *source_projection(identity),
    }
    assert require_object(identity["build_artifacts"], "absence")["files"] == []
    assert report["publication_eligible"] is False and report["qualification"] == "unqualified"


@pytest.mark.parametrize(
    "fault",
    [
        pytest.param("compiled-flag", id="no-fabricated-optimization"),
        pytest.param("basis", id="no-compiled-basis-for-interpreter"),
        pytest.param("artifact", id="no-interpreted-build-file"),
        pytest.param("kind", id="wrong-runtime-kind"),
        pytest.param("candidate", id="missing-config-candidate"),
        pytest.param("binary", id="malformed-physical-binary-digest"),
        pytest.param("package", id="missing-package-version"),
        pytest.param("extra", id="unknown-runtime-field"),
    ],
)
def test_should_refuse_interpreted_report_when_closed_form_is_malformed(
    measured_bundle: Path, tmp_path: Path, fault: str
) -> None:
    # Given: a syntactically valid synthetic interpreted report, not captured engine evidence.
    report, identity = interpreted_report(measured_bundle, tmp_path, "python_triton")
    configuration = require_object(
        require_object(report["route_identity"], "route")["build_configuration"], "build"
    )
    # When: a field is fabricated, omitted, malformed, or changes its established representation.
    if fault == "compiled-flag":
        configuration["optimized"] = True
    elif fault == "basis":
        configuration["basis"] = "retained_actual_registry_build_argv"
    elif fault == "artifact":
        require_object(identity["build_artifacts"], "absence")["files"] = ["fabricated"]
    elif fault == "kind":
        identity["kind"] = "registered_runtime"
    elif fault == "candidate":
        require_array(require_object(identity["launch"], "launch")["pyvenv_cfg"], "cfg").pop()
    elif fault == "binary":
        require_object(identity["executable"], "binary")["sha256"] = "not-a-sha256"
    elif fault == "package":
        require_object(require_array(identity["packages"], "packages")[0], "package").pop("version")
    else:
        identity["unknown_field"] = True
    # Then: public syntax remains closed instead of accepting arbitrary runtime/build data.
    with pytest.raises(BenchmarkError, match="validation failed"):
        validate_public_document(_ROOT, "command-envelope.schema.json", envelope_for(report))


def registered_report(bundle: Path, root: Path) -> tuple[JsonObject, JsonObject]:
    """Keep the whole synthetic Julia source/route projection coherent before mutation."""
    _query, _cell, producer, identity = registered_repository(root)
    report = copy.deepcopy(load_json(bundle / "report.json", "synthetic cell report"))
    route = require_object(report["route_identity"], "route")
    route.update(engine_id=identity["engine_id"], **source_projection(identity))
    report["requested_execution"] = identity["requested_execution"]
    require_object(route["build_configuration"], "build").update(
        runtime_identity=identity, **source_projection(identity)
    )
    return report, producer


def test_should_preserve_registered_runtime_when_compiled_julia_launcher_is_reported(
    measured_bundle: Path, tmp_path: Path, registered_source_git: None
) -> None:
    del registered_source_git
    # Given: the existing fake Julia public-protocol fixture, with its actual synthetic Git join.
    report, _producer = registered_report(measured_bundle, tmp_path)
    configuration = require_object(
        require_object(report["route_identity"], "route")["build_configuration"], "build"
    )
    # When: the existing compiled build form attaches its already-supported registered runtime.
    validate_public_document(_ROOT, "command-envelope.schema.json", envelope_for(report))
    # Then: the compiler build fields remain unchanged; interpreted build absence is not used.
    assert configuration["basis"] == "retained_actual_registry_build_argv"
    assert configuration["optimized"] is True and configuration["commands"]


@pytest.mark.parametrize(
    "field",
    [
        pytest.param("implementation", id="closed-implementation"),
        pytest.param("source", id="closed-source"),
        pytest.param("toolchain", id="closed-toolchain-item"),
        pytest.param("dependency_locks", id="closed-lock-inventory"),
        pytest.param("build_artifacts", id="closed-build-inventory"),
    ],
)
def test_should_refuse_unknown_producer_field_when_registered_runtime_is_reported(
    measured_bundle: Path, tmp_path: Path, registered_source_git: None, field: str
) -> None:
    del registered_source_git
    # Given: the established synthetic registered producer, never Julia qualification evidence.
    report, producer = registered_report(measured_bundle, tmp_path)
    validate_public_document(_ROOT, "command-envelope.schema.json", envelope_for(report))
    # When: one closed producer object receives an undeclared field.
    value = producer[field]
    target = require_array(value, "toolchain")[0] if field == "toolchain" else value
    require_object(target, "producer object")["unknown_field"] = True
    # Then: the report schema rejects the extra field in each of the five closed locations.
    with pytest.raises(BenchmarkError, match="validation failed"):
        validate_public_document(_ROOT, "command-envelope.schema.json", envelope_for(report))


@pytest.mark.parametrize(
    "fault",
    [
        pytest.param("optimized", id="compiled-flag-type"),
        pytest.param("commands", id="compiled-argv-type"),
        pytest.param("basis", id="compiled-basis-constant"),
        pytest.param("extra", id="compiled-extra-field"),
        pytest.param("runtime", id="compiled-runtime-incomplete"),
    ],
)
def test_should_retain_compiled_rejections_when_report_build_alternative_is_added(
    measured_bundle: Path, fault: str
) -> None:
    # Given: the unchanged fake compiled build report used by existing ordinary schema controls.
    report = copy.deepcopy(load_json(measured_bundle / "report.json", "synthetic cell report"))
    configuration = require_object(
        require_object(report["route_identity"], "route")["build_configuration"], "build"
    )
    # When: one pre-existing compiled requirement is invalid or a runtime attachment is incomplete.
    if fault == "optimized":
        configuration["optimized"] = "true"
    elif fault == "commands":
        configuration["commands"] = ["not-an-argv-array"]
    elif fault == "basis":
        configuration["basis"] = "actual_route_owned_runtime_attestation"
    elif fault == "extra":
        configuration["unknown_field"] = True
    else:
        configuration["runtime_identity"] = {"kind": "registered_runtime"}
    # Then: adding interpreted/registered report support does not weaken the compiled boundary.
    with pytest.raises(BenchmarkError, match="validation failed"):
        validate_public_document(_ROOT, "command-envelope.schema.json", envelope_for(report))
