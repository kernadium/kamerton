"""Actual acquired-report join controls, with independently retained synthetic bytes."""

import json
from pathlib import Path
from typing import Literal, cast

import pytest
from kamerton_benchmark.hardware_limits.context import context_binding
from kamerton_benchmark.hardware_limits.errors import ConfigurationError
from kamerton_benchmark.hardware_limits.probe_reports.cpu_roof_probe_report import (
    load_verified_cpu_roof_probe_report,
)
from kamerton_benchmark.hardware_limits.receipts import load_acquired_rung
from kamerton_benchmark.hardware_limits.schemas import JsonObject, JsonValue
from kamerton_benchmark.supervision.process_supervision import CLEAN_DESCENDANTS_STATUS

from hardware_limits.hardware_limits_cpu_support import create_cpu_roof_probe_fixture
from hardware_limits.hardware_limits_fitness_support import create_power_observation


def _receipt(tmp_path: Path) -> tuple[Path, Path, Path, JsonObject]:
    fixture = create_cpu_roof_probe_fixture(tmp_path)
    report = fixture.write()
    verified = load_verified_cpu_roof_probe_report(report, repository_root=fixture.repository_root)
    power = create_power_observation()
    document: JsonObject = {
        "exit_code": 0,
        "status": "success",
        "cleanup": CLEAN_DESCENDANTS_STATUS,
        "publication_eligible": False,
        **cast(
            JsonObject, cast(JsonObject, verified.artifact.document["execution_binding"])["source"]
        ),
        "context": context_binding(verified.artifact, power, power, {}),
        "argv": [
            str(fixture.executable_path),
            "--repository-root",
            str(fixture.repository_root),
            "--report",
            str(report),
        ],
    }
    return fixture.repository_root, report, fixture.repository_root / "receipt.json", document


def test_should_admit_the_rung_when_actual_report_and_receipt_joins_hold(tmp_path: Path) -> None:
    # Given: independent report bytes and a receipt identifying its actual context and argv.
    root, report, receipt, document = _receipt(tmp_path)
    receipt.write_text(json.dumps(document), encoding="utf-8")
    # When: the existing acquisition-to-model boundary authenticates all joins.
    rung = load_acquired_rung("cpu", report, receipt, root)
    # Then: the admitted rate is bound to this report and power context, not a caller default.
    assert (
        rung.context_sha256
        == cast(JsonObject, document["context"])["machine_toolchain_power_sha256"]
    )
    assert rung.provider == "openblas"


@pytest.mark.parametrize(
    "field",
    [
        pytest.param("source_commit", id="nullable-public-commit-still-required"),
        pytest.param("source_tree", id="original-input-tree"),
        pytest.param("source_object_format", id="object-format"),
        pytest.param("source_input_paths", id="original-input-paths"),
        pytest.param("spec_versions", id="spec-versions"),
        pytest.param("file_format_versions", id="format-versions"),
        pytest.param("protocol_versions", id="protocol-versions"),
    ],
)
def test_should_refuse_partial_source_when_any_required_receipt_field_is_missing(
    tmp_path: Path, field: str
) -> None:
    # Given: a real seven-field source join with one deliberately absent member.
    root, report, receipt, document = _receipt(tmp_path)
    del document[field]
    receipt.write_text(json.dumps(document), encoding="utf-8")
    # When: current receipt admission compares against the authenticated report.
    with pytest.raises(ConfigurationError, match="native acquisition source differs"):
        load_acquired_rung("cpu", report, receipt, root)
    # Then: an omitted nullable public commit is not silently converted to null.
    assert field not in document


@pytest.mark.parametrize(
    "field,value,message",
    [
        pytest.param("exit_code", 5, "successful invocation", id="honest-refusal-not-measured"),
        pytest.param("exit_code", False, "successful invocation", id="boolean-exit-code"),
        pytest.param("exit_code", 0.0, "successful invocation", id="float-exit-code"),
        pytest.param("status", "failed", "successful invocation", id="failed-exit-zero-receipt"),
        pytest.param("status", None, "successful invocation", id="missing-success-status"),
        pytest.param("cleanup", "not-clean", "successful invocation", id="unjoined-child"),
        pytest.param("publication_eligible", True, "successful invocation", id="publication-claim"),
        pytest.param(
            "source_commit", "g" * 40, "native acquisition source", id="invalid-source-commit"
        ),
        pytest.param("source_tree", "b" * 39, "native acquisition source", id="short-source-tree"),
        pytest.param("argv", [], "actual argv", id="empty-argv"),
        pytest.param("argv", ["executable", 1], "actual argv", id="nonstr-argv"),
    ],
)
def test_should_reject_receipt_metadata_when_the_invocation_was_not_admitted(
    tmp_path: Path, field: str, value: JsonValue, message: str
) -> None:
    # Given: one independently malformed or non-successful acquisition field.
    root, report, receipt, document = _receipt(tmp_path)
    document[field] = value
    receipt.write_text(json.dumps(document), encoding="utf-8")
    # When: the model boundary validates the receipt before selecting a measured rung.
    with pytest.raises(ConfigurationError) as failure:
        load_acquired_rung("cpu", report, receipt, root)
    # Then: the observed rejection identifies the actual invalid evidence boundary.
    assert message in str(failure.value)


@pytest.mark.parametrize(
    "fault,message",
    [
        pytest.param("executable", "captured executable", id="other-executable"),
        pytest.param("duplicate-report", "captured executable", id="duplicate-report-switch"),
        pytest.param("duplicate-root", "captured executable", id="duplicate-root-switch"),
        pytest.param("missing-root", "captured executable", id="missing-root-switch"),
        pytest.param("missing-report", "captured executable", id="missing-report-switch"),
        pytest.param("missing-value", "root/report value", id="report-value-missing"),
        pytest.param("report", "another root or report", id="other-report"),
        pytest.param("root", "another root or report", id="other-root"),
    ],
)
def test_should_reject_argv_mutations_when_the_actual_report_binding_differs(
    tmp_path: Path, fault: str, message: str
) -> None:
    # Given: one altered executable/root/report join on an otherwise authentic receipt.
    root, report, receipt, document = _receipt(tmp_path)
    argv = cast(list[JsonValue], document["argv"])
    if fault == "executable":
        argv[0] = str(root / "other")
    elif fault == "duplicate-report":
        argv.extend(("--report", str(report)))
    elif fault == "duplicate-root":
        argv.extend(("--repository-root", str(root)))
    elif fault == "missing-root":
        del argv[1:3]
    elif fault == "missing-report":
        del argv[-2:]
    elif fault == "missing-value":
        argv.pop()
    elif fault == "report":
        argv[-1] = str(report.with_name("other.json"))
    else:
        argv[2] = str(root.parent)
    receipt.write_text(json.dumps(document), encoding="utf-8")
    # When: native receipt admission checks the exact controlled argv values.
    with pytest.raises(ConfigurationError) as failure:
        load_acquired_rung("cpu", report, receipt, root)
    # Then: no matching rate, provider name or file content substitutes for that argv join.
    assert message in str(failure.value)


def test_should_reject_unknown_target_when_a_receipt_is_selected(tmp_path: Path) -> None:
    # Given: retained valid evidence but a target outside the closed CPU/GPU discriminator.
    root, report, receipt, _document = _receipt(tmp_path)
    # When: the real admission owner checks the target before reading a receipt.
    with pytest.raises(ConfigurationError, match="closed CPU/GPU set") as failure:
        load_acquired_rung(cast(Literal["cpu", "gpu"], "other"), report, receipt, root)
    # Then: invalid targets fail as diagnostic configuration errors, not missing-file tracebacks.
    assert str(failure.value) == "native report target is outside the closed CPU/GPU set"


@pytest.mark.parametrize(
    "field",
    [
        pytest.param("identity", id="actual-context-identity"),
        pytest.param("report_sha256", id="bound-report-bytes"),
        pytest.param("machine_toolchain_power_sha256", id="bound-power-context"),
    ],
)
def test_should_reject_context_edits_when_receipt_and_report_no_longer_join(
    tmp_path: Path, field: str
) -> None:
    # Given: a receipt whose report or reusable context identity was independently replaced.
    root, report, receipt, document = _receipt(tmp_path)
    cast(JsonObject, document["context"])[field] = "f" * 64
    receipt.write_text(json.dumps(document), encoding="utf-8")
    # When: the existing reader reconstructs the actual report/policy/environment context.
    with pytest.raises(ConfigurationError, match="context binding differs"):
        load_acquired_rung("cpu", report, receipt, root)
    # Then: the report file remains retained rather than silently being promoted to a model.
    assert report.is_file()
