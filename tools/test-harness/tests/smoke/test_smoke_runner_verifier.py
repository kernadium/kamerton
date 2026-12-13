"""End-to-end smoke runner, diagnostic, verifier, and mutation tests."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import cast

import pytest
from kamerton_smoke.cli import ALL_RULE_IDS
from kamerton_smoke.diagnostic import sha256_json
from kamerton_smoke.envelope import JsonObject, JsonValue, SmokeFailure
from kamerton_smoke.runner import run_smoke
from kamerton_smoke.verifier import verify_smoke

_FINAL_ROOT = Path(__file__).resolve().parents[4]
_FIXTURES = _FINAL_ROOT / "tests" / "conformance" / "bootstrap" / "fixtures"
_EXPECTED_RULE_COUNT = 23
_EXPECTED_MUTATION_CASE_COUNT = 29


def _materialize(tmp_path: Path, fixture_name: str = "positive") -> tuple[Path, Path]:
    (tmp_path / "work").mkdir()
    envelope = tmp_path / "envelope.json"
    envelope.write_bytes((_FIXTURES / fixture_name / "envelope.json").read_bytes())
    return envelope, tmp_path / "diagnostic.json"


def test_should_verify_nonempty_files_when_smoke_child_succeeds(tmp_path: Path) -> None:
    # Given: the known-good direct-child fixture in a clean run directory.
    envelope, diagnostic = _materialize(tmp_path)
    # When: the runner emits bytes and the independent verifier replays them.
    run_smoke(tmp_path, envelope, diagnostic)
    receipt = verify_smoke(tmp_path, envelope, diagnostic)
    # Then: one file was compared and the diagnostic remains explicitly nonpublishable.
    document = cast(JsonObject, json.loads(diagnostic.read_text(encoding="utf-8")))
    assert receipt.compared_file_count == 1
    assert document["publishable"] is False
    assert not ({"schema", "version", "engine", "profile", "golden"} & set(document))


def test_should_reject_tamper_when_decoded_output_differs(tmp_path: Path) -> None:
    # Given: a valid diagnostic whose decoded stdout text is independently altered.
    envelope, diagnostic = _materialize(tmp_path)
    run_smoke(tmp_path, envelope, diagnostic)
    document = cast(JsonObject, json.loads(diagnostic.read_text(encoding="utf-8")))
    process = cast(JsonObject, document["process"])
    stdout = cast(JsonObject, process["stdout"])
    stdout["decoded_text"] = cast(JsonValue, "tampered")
    diagnostic.write_text(
        json.dumps(document, sort_keys=True, separators=(",", ":")), encoding="utf-8"
    )
    # When: the independent verifier rehashes and decodes stdout.
    try:
        verify_smoke(tmp_path, envelope, diagnostic)
    except SmokeFailure as caught_error:
        rule_id = caught_error.rule_id
    else:
        raise AssertionError("expected output-identity failure")
    # Then: output identity fails rather than trusting diagnostic prose.
    assert rule_id == "SMOKE_OUTPUT_IDENTITY"


def test_should_fire_every_exported_rule_when_selftest_runs() -> None:
    # Given: both positive controls and the registered adjacent mutations.
    arguments = [
        sys.executable,
        "-m",
        "kamerton_smoke",
        "selftest",
        "--fixture-root",
        str(_FIXTURES),
    ]
    # When: the meta-check launches every mutation through its literal child argv.
    completed = subprocess.run(arguments, check=False, capture_output=True, text=True)
    observed_exits = [
        line for line in completed.stdout.splitlines() if line.startswith("observed_exit=")
    ]
    # Then: every child rejected independently and the aggregate check alone returns success.
    assert completed.returncode == 0
    assert completed.stderr == ""
    assert len(ALL_RULE_IDS) == _EXPECTED_RULE_COUNT
    assert len(observed_exits) == _EXPECTED_MUTATION_CASE_COUNT
    assert all(line.endswith(":1") for line in observed_exits)


def test_should_expose_unexpected_pass_when_negative_fixture_is_clean(
    tmp_path: Path,
) -> None:
    # Given: a negative case name whose physical envelope has been replaced by a valid control.
    fixture_root = tmp_path / "fixtures"
    fixture_directory = fixture_root / "missing-field"
    fixture_directory.mkdir(parents=True)
    shutil.copyfile(_FIXTURES / "positive" / "envelope.json", fixture_directory / "envelope.json")
    arguments = [
        sys.executable,
        "-m",
        "kamerton_smoke",
        "selftest",
        "--fixture-root",
        str(fixture_root),
        "--case",
        "missing-field",
    ]
    # When: the case subprocess executes a mutation that no longer fires.
    completed = subprocess.run(arguments, check=False, capture_output=True, text=True)
    # Then: it exits zero as an unexpected pass, so the aggregate checker cannot forge rejection.
    assert completed.returncode == 0
    assert completed.stdout == "mutation_case=missing-field:unexpected_pass\n"
    assert completed.stderr == ""


@pytest.mark.parametrize(
    "tamper",
    (
        pytest.param(None, id="positive"),
        pytest.param("ROCBLAS_USE_HIPBLASLT", id="forged-unbatched"),
        pytest.param("ROCBLAS_USE_HIPBLASLT_BATCHED", id="forged-batched"),
    ),
)
def test_should_bind_both_hip_pins_when_diagnostic_environment_is_verified(
    tmp_path: Path, tamper: str | None
) -> None:
    # Given: a host-only fixture executable with the exact HIP child basename.
    envelope, diagnostic = _materialize(tmp_path)
    executable = tmp_path / "kamerton-engine-cpp_hip"
    executable.symlink_to(Path(sys.executable).resolve())
    invocation = cast(JsonObject, json.loads(envelope.read_text(encoding="utf-8")))
    argv = cast(list[JsonValue], invocation["argv"])
    argv[0] = executable.as_posix()
    argv[2] = str(argv[2]) + (
        "; import os; print(os.environ['ROCBLAS_USE_HIPBLASLT'], "
        "os.environ['ROCBLAS_USE_HIPBLASLT_BATCHED'])"
    )
    envelope.write_text(json.dumps(invocation), encoding="utf-8")
    run_smoke(tmp_path, envelope, diagnostic)
    document = cast(JsonObject, json.loads(diagnostic.read_text(encoding="utf-8")))
    retained = cast(JsonObject, document["invocation"])
    environment = cast(JsonObject, retained["environment"])
    # When: one pin and its hash are forged, or the genuine diagnostic is verified.
    if tamper is not None:
        environment[tamper] = "1"
        retained["environment_sha256"] = sha256_json(environment)
        diagnostic.write_text(json.dumps(document), encoding="utf-8")
    refusal_rule = None
    try:
        receipt = verify_smoke(tmp_path, envelope, diagnostic)
    except SmokeFailure as refusal:
        refusal_rule = refusal.rule_id
    # Then: genuine pins verify, but rehashing cannot authenticate a forged pin.
    if tamper is not None:
        assert refusal_rule == "SMOKE_ENVIRONMENT_IDENTITY"
    else:
        assert refusal_rule is None
        assert receipt.compared_file_count == 1
        assert environment["ROCBLAS_USE_HIPBLASLT"] == "0"
        assert environment["ROCBLAS_USE_HIPBLASLT_BATCHED"] == "0"
        assert retained["environment_sha256"] == sha256_json(environment)
        stdout = cast(JsonObject, cast(JsonObject, document["process"])["stdout"])
        assert str(stdout["decoded_text"]).endswith("0 0\n")
