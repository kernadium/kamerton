"""Public schema controls over synthetic existing receipts, not authenticated timing evidence."""

import copy
from contextlib import closing
from pathlib import Path

import pytest
from kamerton_benchmark.cli import COMMAND_SCHEMA
from kamerton_benchmark.compiler_inputs.rust import NativeProducer
from kamerton_benchmark.forward_session.time_budget import _spread
from kamerton_benchmark.forward_session.time_budget_replay import time_budget_positions
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    load_json,
    require_array,
    require_object,
    resolve_json_pointer,
    validate_public_document,
)
from kamerton_benchmark.measurement.measurement_build import (
    build_configuration,
    registered_build_commands,
)
from kamerton_benchmark.measurement.measurement_report import (
    derive_measurement_report,
    measurement_campaign,
)
from kamerton_benchmark.publication.wall_observation import SESSION_PREPARATION_BASIS
from kamerton_benchmark.results.verify import verify_result_bundle
from kamerton_benchmark.storage.store import FileStore

from . import session_repo_support
from .time_budget.test_time_budget_report import _add_session_history, _session_raw

measured_bundle = session_repo_support.measured_bundle
_ROOT = Path(__file__).resolve().parents[4]


@pytest.fixture
def session_campaign(measured_bundle: Path) -> JsonObject:
    """Derive one schema-valid scored time-budget campaign from the measured bundle."""
    return measurement_campaign(
        [
            derive_measurement_report(
                _session_raw(measured_bundle, "scored"), policy_root=measured_bundle.parents[5]
            )
        ]
    )


@pytest.mark.parametrize(
    "fault",
    [None, "no_scope", "unknown", "kind", "scope_type", "index_type", "statement"],
    ids=["no-fault", "no-scope", "unknown", "kind", "scope-type", "index-type", "statement"],
)
def test_should_keep_native_optimization_scope_closed_when_public_reports_are_built(
    session_campaign: JsonObject, fault: str | None
) -> None:
    # Given: The actual classifier's native scope and complete synthetic report custody.
    commands = registered_build_commands(_ROOT, "rust_optimized")
    configuration = build_configuration(
        commands, measured=True, producer=NativeProducer(0, commands[0])
    )
    scope = require_object(configuration["optimization_scope"], "scope")
    if fault == "unknown":
        scope["invented"] = True
    elif fault == "kind":
        scope["kind"] = "all_build_commands"
    elif fault == "scope_type":
        configuration["optimization_scope"] = []
    elif fault == "index_type":
        scope["build_index"] = "0"
    elif fault == "statement":
        scope["statement"] = "Every command is optimized"
    campaign = copy.deepcopy(session_campaign)
    report = require_object(require_array(campaign["cell_reports"], "cells")[0], "report")
    if fault != "no_scope":
        for value in (campaign["route_identity"], report["route_identity"]):
            require_object(require_object(value, "route")["build_configuration"], "build").update(
                configuration
            )
    envelope: JsonObject = {
        "schema": COMMAND_SCHEMA,
        "command": "report",
        "status": "success",
        "data": campaign,
        "errors": [],
    }
    # When: the report envelope is validated against the public command schema.
    # Then: exact native metadata and unchanged no-scope output pass; every variant is refused.
    if fault in {None, "no_scope"}:
        validate_public_document(_ROOT, "command-envelope.schema.json", envelope)
    else:
        with pytest.raises(BenchmarkError):
            validate_public_document(_ROOT, "command-envelope.schema.json", envelope)


@pytest.mark.parametrize(
    "mode",
    ["scored", "unqualified", "limited", "calibration_limit", "correctness", "build"],
    ids=["scored", "unqualified", "limited", "calibration-limit", "correctness", "build"],
)
def test_should_publish_shared_method_reports_when_unknown_policy_fields_are_refused(
    measured_bundle: Path, tmp_path: Path, mode: str
) -> None:
    # Given: Full synthetic custody and the real time-budget record/report producers.
    raw = _session_raw(measured_bundle, mode)
    report = derive_measurement_report(raw, policy_root=measured_bundle.parents[5])
    expected = {
        "scored": "scored",
        "unqualified": "scored_unqualified",
        "limited": "scored_outside_plan_limits",
        "calibration_limit": "unmeasurable_within_plan_limits",
        "correctness": "correctness",
    }
    if mode != "build":
        assert require_object(report["forward_session"], "session")["outcome"] == expected[mode]
    # When: Actual canonical artifacts are written/read and the public campaign is rendered.
    with closing(FileStore(tmp_path / "pilot-artifacts")) as store:
        store.create_once_json(store.root / "raw.json", raw)
        store.create_once_json(store.root / "report.json", report)
        retained = load_json(
            store.root / "report.json", "report", canonical=True, document_kind="report"
        )
        assert retained == report
        if mode == "scored":
            _add_session_history(raw, report, store)
            report = derive_measurement_report(raw, policy_root=measured_bundle.parents[5])
            store.create_once_json(store.root / "report-with-history.json", report)
            assert (
                load_json(
                    store.root / "report-with-history.json",
                    "history report",
                    canonical=True,
                    document_kind="report",
                )
                == report
            )
    envelope: JsonObject = {
        "schema": COMMAND_SCHEMA,
        "command": "report",
        "status": "success",
        "data": measurement_campaign([report]),
        "errors": [],
    }
    validate_public_document(_ROOT, "command-envelope.schema.json", envelope)
    _assert_session_aggregate(envelope, mode)
    # Then: Existing artifact custody remains closed, and unknown fields cannot cross.
    validate_public_document(
        _ROOT,
        "cell-artifact-manifest.schema.json",
        load_json(measured_bundle / "manifest.json", "manifest"),
    )
    if mode == "scored":
        # Measurement raw and report keep closed schemas; custody receipts stay unchanged.
        receipt = verify_result_bundle(measured_bundle)
        validate_public_document(_ROOT, "cell-artifact-manifest.schema.json", receipt)
        assert receipt["engine_executed"] is False and receipt["hardware_probed"] is False
    mutations: tuple[tuple[str, JsonValue], ...] = (
        ("invented", True),
        ("warmup", []),
        ("forward_session", {"unknown_policy": True}),
        ("measurement_parameters", {"measurement_basis": "unknown_forward_basis_v0"}),
    )
    for member, value in mutations:
        malformed = copy.deepcopy(envelope)
        cell = require_object(
            require_array(require_object(malformed["data"], "data")["cell_reports"], "cells")[0],
            "cell",
        )
        cell[member] = value
        with pytest.raises(BenchmarkError):
            validate_public_document(_ROOT, "command-envelope.schema.json", malformed)


def _assert_session_aggregate(envelope: JsonObject, mode: str) -> None:
    """Diagnostic qualification stays unqualified, with exact closed decimal disclosures."""
    for mutation in ({"qualification": "qualified"}, {"publication_eligible": True}):
        malformed = copy.deepcopy(envelope)
        require_object(malformed["data"], "data").update(mutation)
        with pytest.raises(BenchmarkError):
            validate_public_document(_ROOT, "command-envelope.schema.json", malformed)
    nested_paths = ["/data/measurement_parameters/session_time_budget"]
    if mode in {"scored", "unqualified", "limited"}:
        nested_paths.append(
            "/data/cell_reports/0/forward_session/calibration/sample/session_time_budget"
        )
    for path in nested_paths:
        unknown = copy.deepcopy(envelope)
        require_object(resolve_json_pointer(unknown, path), "nested policy")["invented"] = True
        with pytest.raises(BenchmarkError):
            validate_public_document(_ROOT, "command-envelope.schema.json", unknown)
    for decimal in ("1.10", "123.5", "1x10", "1\\x10"):
        mutated = copy.deepcopy(envelope)
        parameters = require_object(
            require_object(mutated["data"], "data")["measurement_parameters"], "parameters"
        )
        require_object(parameters["session_time_budget"], "budget")["slowdown_ratio_max"] = decimal
        if decimal in {"1.10", "123.5"}:
            validate_public_document(_ROOT, "command-envelope.schema.json", mutated)
        else:
            with pytest.raises(BenchmarkError):
                validate_public_document(_ROOT, "command-envelope.schema.json", mutated)
    if mode in {"scored", "unqualified", "limited", "calibration_limit"}:
        decimal_spread = copy.deepcopy(envelope)
        cell = require_object(
            require_array(require_object(decimal_spread["data"], "data")["cell_reports"], "cells")[
                0
            ],
            "cell",
        )
        cell["time_to_full_speed"] = _spread([123, 124])
        validate_public_document(_ROOT, "command-envelope.schema.json", decimal_spread)


@pytest.mark.parametrize(
    "fault",
    [
        None,
        "unknown_field",
        "mixed_method",
        "pair_count",
        "precision",
        "energy_zero",
        "wrong_scope",
    ],
    ids=[
        "intact",
        "unknown-field",
        "mixed-method",
        "pair-count",
        "precision",
        "energy-zero",
        "wrong-scope",
    ],
)
def test_should_preserve_closed_method_when_public_session_report_is_rendered(
    session_campaign: JsonObject, fault: str | None
) -> None:
    # Given: An explicitly synthetic production projection, including retained interval metadata.
    report = require_object(require_array(session_campaign["cell_reports"], "cells")[0], "report")
    if fault == "unknown_field":
        report["invented"] = True
    elif fault == "mixed_method":
        report["measurement_basis"] = "unknown_forward_basis_v0"
    elif fault == "pair_count":
        require_object(
            require_object(report["measurement_parameters"], "parameters")["sampling"], "sampling"
        )["adjacent_pair_count"] = 8
    elif fault == "precision":
        require_object(
            require_object(report["measurement_parameters"], "parameters")["precision"], "precision"
        )["maximum_ratio"] = "0.11"
    elif fault == "energy_zero":
        report["inference_energy"] = {"status": "observed", "joules": 0}
    elif fault == "wrong_scope":
        report["timing_scope"] = "host_clock_ordinary_invocation_through_final_artifact_consumption"
    envelope: JsonObject = {
        "schema": COMMAND_SCHEMA,
        "command": "report",
        "status": "success",
        "data": session_campaign,
        "errors": [],
    }
    # When: the ordinary public validator checks this method's complete envelope.
    # Then: it accepts the declared method and refuses each adjacent fault.
    if fault is None:
        validate_public_document(_ROOT, "command-envelope.schema.json", envelope)
    else:
        with pytest.raises(BenchmarkError, match="validation failed"):
            validate_public_document(_ROOT, "command-envelope.schema.json", envelope)


def test_should_keep_correctness_untimed_when_session_result_is_published(
    measured_bundle: Path,
) -> None:
    # Given: Existing distinct synthetic receipts, with an explicitly untimed session declaration.
    raw = _session_raw(measured_bundle, "correctness")
    samples = require_array(raw["correctness_samples"], "correctness samples")
    # When: Actual replay position selection and report/campaign projection handle this mode.
    assert [count for _sample_value, _position, count in time_budget_positions(raw)] == [4, 4]
    report = derive_measurement_report(raw, policy_root=measured_bundle.parents[5])
    loads = require_array(report["load_to_ready"], "session loads")
    assert [require_object(value, "load")["observation"] for value in loads] == [
        require_object(sample, "sample")["load_to_ready"] for sample in samples
    ]
    envelope: JsonObject = {
        "schema": COMMAND_SCHEMA,
        "command": "report",
        "status": "success",
        "data": measurement_campaign([report]),
        "errors": [],
    }
    validate_public_document(_ROOT, "command-envelope.schema.json", envelope)
    # Then: No score or clock is invented; both readers refuse adjacent scored metadata.
    assert report["timing_scope"] == "not_measured" and report["precision"] is None
    assert require_object(report["inference_speed"], "speed")["status"] == "not_measured"
    require_object(raw["forward_session"], "untimed metadata")["scored_set_started"] = False
    with pytest.raises(BenchmarkError):
        time_budget_positions(raw)
    with pytest.raises(BenchmarkError, match="validation failed"):
        validate_public_document(_ROOT, "command-envelope.schema.json", envelope)


@pytest.mark.parametrize(
    "fault",
    [
        "scope",
        "basis",
        "claim",
        "identity",
        "status",
        "missing_scope",
        "missing_rows",
        "negative_duration",
    ],
    ids=[
        "wrong-load-scope",
        "wrong-load-basis",
        "scored-load",
        "missing-request-identity",
        "observed-as-missing",
        "scope-deleted",
        "rows-deleted",
        "negative-duration",
    ],
)
def test_should_reject_load_projection_mutations_when_public_session_report_is_validated(
    session_campaign: JsonObject,
    fault: str,
) -> None:
    # Given: a production projection of authored observations with per-session identities.
    report = require_object(require_array(session_campaign["cell_reports"], "cells")[0], "report")
    row = require_object(require_array(report["load_to_ready"], "session loads")[0], "load")
    observation = require_object(row["observation"], "load observation")
    # When: one additive field is malformed, partially removed or relabeled as scored work.
    if fault == "scope":
        report["load_scope"] = "preparation_to_ready"
    elif fault == "basis":
        observation["basis"] = SESSION_PREPARATION_BASIS
    elif fault == "claim":
        observation["measurement_claim"] = "official"
    elif fault == "identity":
        del row["request_id"]
    elif fault == "status":
        row["status"] = "not_recorded"
    elif fault == "missing_scope":
        del report["load_scope"]
    elif fault == "missing_rows":
        del report["load_to_ready"]
    else:
        observation["duration_ns"] = -1
    envelope: JsonObject = {
        "schema": COMMAND_SCHEMA,
        "command": "report",
        "status": "success",
        "data": session_campaign,
        "errors": [],
    }
    # Then: the ordinary public schema rejects it without adding a timing threshold.
    with pytest.raises(BenchmarkError, match="validation failed"):
        validate_public_document(_ROOT, "command-envelope.schema.json", envelope)
