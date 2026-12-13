"""Actual aggregate-consumer controls; fake transactions never qualify physical work."""

from __future__ import annotations

import argparse
import io
import os
import shutil
import sys
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import measurement.test_benchmark_measurement_execution as measurement_fixtures
import pytest
from kamerton_benchmark import cli
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    load_json,
    parse_json_bytes,
    require_array,
    require_object,
    sha256_bytes,
    validate_public_document,
)
from kamerton_benchmark.measurement.measurement_report import (
    derive_measurement_report,
    measurement_campaign,
)
from kamerton_benchmark.results.verify import verify_result_bundle
from kamerton_benchmark.storage.completion_bytes import (
    open_completion_directory,
    prepare_completion,
)
from kamerton_benchmark.storage.store import FileStore
from kamerton_benchmark.supervision import worker

measured_bundle = measurement_fixtures.measured_bundle
_ROOT = Path(__file__).resolve().parents[4]
_DOCUMENT_BYTE_CAP = 16_777_216


def test_should_verify_large_raw_when_real_bundle_reader_replays_all_artifacts(
    measured_bundle: Path, tmp_path: Path
) -> None:
    # Given: a real fake-engine bundle with retained ordinary requests and outputs.
    bundle = Path(shutil.copytree(measured_bundle, tmp_path / measured_bundle.name))
    raw = load_json(bundle / "raw.json", "original raw", canonical=True)
    governors: list[JsonValue] = [
        {"value": "performance", "status": "observed", "source": f"TEST_ONLY policy{index}"}
        for index in range(4096)
    ]
    intervals = require_array(
        require_object(raw["train_session"], "train_session")["intervals"], "intervals"
    )
    for value in intervals[:2]:
        interval = require_object(value, "interval")
        for name in ("before", "after"):
            host = require_object(require_object(interval[name], "boundary")["host"], "host")
            host["cpu_governors"] = governors
    # The variable host census is genuine producer-shaped data, not an extra raw field.
    report = derive_measurement_report(raw, policy_root=bundle / "route-inputs")
    manifest = load_json(bundle / "manifest.json", "manifest", canonical=True)
    for name, document in (("raw.json", raw), ("report.json", report)):
        payload = canonical_json_bytes(document)
        (bundle / name).write_bytes(payload)
        for value in require_array(manifest["files"], "files"):
            record = require_object(value, "file")
            if record["path"] == name:
                record.update(byte_count=len(payload), sha256=sha256_bytes(payload))
    (bundle / "manifest.json").write_bytes(canonical_json_bytes(manifest))
    with pytest.raises(BenchmarkError, match="too many nodes"):
        parse_json_bytes((bundle / "raw.json").read_bytes(), "strict negative control")
    # When: the actual top-level verifier authenticates inventory and replays the bundle.
    receipt = verify_result_bundle(bundle)
    # Then: all raw read sites accept the large document without claiming engine execution.
    assert receipt["replay_status"] == "verified_byte_exact"
    assert receipt["engine_executed"] is False and receipt["publication_eligible"] is False


def test_should_refuse_large_request_when_completion_admits_final_output_locations(
    tmp_path: Path,
) -> None:
    # Given: a request below the byte cap but above the pinned strict node cap.
    request: JsonObject = {str(index): None for index in range(50_000)}
    (tmp_path / "request.json").write_bytes(canonical_json_bytes(request))
    descriptor = open_completion_directory(tmp_path)
    try:
        # When: the real completion request reader parses before admitting any output.
        with pytest.raises(BenchmarkError, match="ordinary request has too many nodes") as caught:
            prepare_completion(descriptor)
    finally:
        os.close(descriptor)
    # Then: aggregate observation admission has not widened engine request admission.
    assert caught.value.code == "BENCH_JSON_STRUCTURE"


def test_should_refuse_large_request_when_worker_consumes_public_control_stream(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: an over-node request followed by a valid stop, with an actual directory handle.
    request: JsonObject = {str(index): None for index in range(50_000)}
    payload = canonical_json_bytes(request) + b'\n{"kind":"stop"}\n'
    replies: list[JsonObject] = []
    monkeypatch.setattr(worker, "_set_prctl", lambda _option, _value: None)
    monkeypatch.setattr(os, "getppid", lambda: 2)
    monkeypatch.setattr(worker, "verify_executable_descriptor", lambda _fd, _sha: True)
    monkeypatch.setattr(worker, "_write_response", replies.append)
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(buffer=io.BytesIO(payload)))
    descriptor = os.open(tmp_path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        # When: the actual server reads the untrusted request, not an aggregate helper.
        result = worker.serve(-1, "0" * 64, descriptor)
    finally:
        os.close(descriptor)
    # Then: the node guard fires before dispatch, and the bounded stop remains usable.
    assert result == 0
    assert replies[0]["code"] == "BENCH_JSON_STRUCTURE"
    assert "too many nodes" in str(replies[0]["message"])
    assert replies[1]["kind"] == "stopped"


def _report_handler(data: JsonObject) -> cli.Handler:
    def handle(_arguments: argparse.Namespace, _root: Path, _store: FileStore) -> JsonObject:
        return data

    return handle


def test_should_return_typed_cli_error_when_schema_valid_report_exceeds_structure(
    measured_bundle: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Given: a schema-valid report projection with a free-text field over the lexical cap.
    report = load_json(measured_bundle / "report.json", "report")
    fitness = require_object(require_array(report["fitness"], "fitness")[0], "fitness")
    fitness["complaint_codes"] = ["x" * (1_048_576 + 1)]
    data = measurement_campaign([report])
    # When: the actual parser/handler/schema/pre-render error boundary runs.
    result, output = _run_report_projection(data, measured_bundle, tmp_path, monkeypatch, capsys)
    # Then: no success bytes or traceback escape; the ordinary public error envelope is emitted.
    assert result == 1 and output["status"] == "error" and output["data"] is None
    assert (
        require_object(require_array(output["errors"], "errors")[0], "error")["code"]
        == "BENCH_JSON_STRUCTURE"
    )


def _run_report_projection(
    data: JsonObject,
    bundle: Path,
    tmp_path: Path,
    patch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> tuple[int, JsonObject]:
    validate_public_document(
        _ROOT,
        "command-envelope.schema.json",
        {
            "schema": cli.COMMAND_SCHEMA,
            "command": "report",
            "status": "success",
            "errors": [],
            "data": data,
        },
    )
    patch.setattr(cli, "_report_command", _report_handler(data))
    root = next(parent for parent in bundle.parents if (parent / "spec/engines.json").is_file())
    result = cli.main(
        [
            "report",
            "--repository-root",
            str(root),
            "--state-root",
            str(root / "build/benchmark" / tmp_path.name),
            "--json",
        ]
    )
    return result, parse_json_bytes(capsys.readouterr().out.encode(), "typed CLI error")


def test_should_return_typed_cli_error_when_bounded_cell_reports_form_oversized_campaign(
    measured_bundle: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Given: individually bounded schema-valid cell reports; their composite is over16MiB.
    original = load_json(measured_bundle / "report.json", "report")
    identifiers: list[JsonValue] = [f"cell-{index}" for index in range(17)]
    reports: list[JsonObject] = []
    for identifier in identifiers:
        report = deepcopy(original)
        report.update(cell_id=identifier, declared_cell_ids=identifiers)
        fitness = require_object(require_array(report["fitness"], "fitness")[0], "fitness")
        fitness["complaint_codes"] = ["x" * 1_048_576]
        assert len(canonical_json_bytes(report)) < _DOCUMENT_BYTE_CAP
        reports.append(report)
    data = measurement_campaign(reports)
    # When: the actual CLI refuses the composite under the unchanged per-document byte cap.
    result, output = _run_report_projection(data, measured_bundle, tmp_path, monkeypatch, capsys)
    # Then: retained reports are not truncated or reinterpreted as successful timing evidence.
    assert result == 1 and output["status"] == "error" and output["data"] is None
    assert (
        require_object(require_array(output["errors"], "errors")[0], "error")["code"]
        == "BENCH_JSON_SIZE"
    )
