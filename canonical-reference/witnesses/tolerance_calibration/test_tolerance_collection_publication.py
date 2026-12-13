"""Real Git source capture and existing CAS publication, without new numerical evaluations."""

import hashlib
import os
import struct
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
import rfc8785

import witnesses.tolerance_calibration.tolerance_collection as collection_owner
from kamerton_canonical.runner.artifacts.content_store import ContentAddressedBundle
from kamerton_canonical.runner.scenarios.scenario_generation import SCENARIO_DEFINITIONS
from kamerton_canonical.runner.suite.generation_source import generation_source_record
from kamerton_canonical.runner.tolerance_evidence.tolerance_collection_records import (
    CollectedTolerancePhase,
)
from kamerton_canonical.tensorpack import (
    TensorDType,
    TensorRecord,
    encode_tensorpack,
)
from tests.suite.test_generation_source import _committed_lifecycle_source, _git
from witnesses.pytorch_lifecycle.pytorch_lifecycle_evidence import source_provenance
from witnesses.pytorch_lifecycle.pytorch_lifecycle_test_support import (
    distinct_case_document,
    h1_manifest_document,
)
from witnesses.tolerance_calibration.tolerance_collection import (
    ExpectedH1Case,
    generate_tolerance_collection,
    phase_document,
    run,
)

_WORKSPACE = Path(__file__).resolve().parents[3]
_TWO_CASE_OBJECT_COUNT = 31


def test_should_bind_actual_git_facts_when_lifecycle_source_provenance_is_written(
    tmp_path: Path,
) -> None:
    # Given: an isolated real checkout, not a supplied commit or source-file fingerprint.
    root, git = _committed_lifecycle_source(tmp_path)
    # When: the witness records actual source and dependency facts.
    document = source_provenance(root)
    # Then: commit, dirty state and the consumed dependency lock are truthful.
    assert document["source_commit"] == _git(git, root, "rev-parse", "HEAD")
    assert document["source_dirty"] is False
    assert (
        document["runtime_lock_sha256"]
        == hashlib.sha256((root / "pylock.toml").read_bytes()).hexdigest()
    )
    (root / "canonical-reference/witnesses/fixture.py").write_text("VALUE = 2\n")
    changed = source_provenance(root)
    assert changed["source_commit"] == document["source_commit"]
    assert changed["source_dirty"] is True


@pytest.mark.parametrize(
    "fault", ("missing-lock", "symlink-lock"), ids=("missing-lock", "symlink-lock")
)
def test_should_refuse_unavailable_dependency_lock_when_witness_records_source_provenance(
    tmp_path: Path, fault: str
) -> None:
    # Given: a real checkout whose consumed dependency lock is missing or redirected.
    root, _ = _committed_lifecycle_source(tmp_path)
    lock = root / "pylock.toml"
    lock.unlink()
    if fault == "symlink-lock":
        lock.symlink_to(root / "canonical-reference/witnesses/fixture.py")
    # When: the witness tries to record the consumed dependency lock.
    # Then: absent or redirected bytes cannot substitute for that actual input.
    with pytest.raises(ValueError, match="dependency lock"):
        source_provenance(root)


def test_should_publish_exact_role_bytes_when_a_collected_phase_enters_existing_cas(
    tmp_path: Path,
) -> None:
    # Given: authored codec input bytes, not a claimed optimizer state or model evidence.
    record = TensorRecord(
        name="weight", dtype=TensorDType.FP32, shape=(2,), payload=struct.pack("<ff", 0.25, -0.5)
    )
    phase = CollectedTolerancePhase(
        "A",
        "phase01",
        (("graph", (record,)),),
        (("configuration", "1" * 64),),
        (("codec_control_bytes", b"authored raw bytes"),),
    )
    bundle = ContentAddressedBundle()
    # When: the actual collection adapter retains the complete phase, then publishes once.
    document = phase_document(bundle, phase)
    output = tmp_path / "objects"
    bundle.publish(output)
    bundle.check(output)
    # Then: exact encoded records and raw receipts, not counts or normalized replacements, persist.
    expected = {encode_tensorpack((record,)), b"authored raw bytes"}
    assert set(bundle.snapshot().values()) == expected
    assert document["inputs"] == {"configuration": "1" * 64}
    assert len(bundle.snapshot()) == len(expected)


def test_should_refuse_collection_when_the_output_destination_already_exists(
    tmp_path: Path,
) -> None:
    # Given: an already occupied destination with no selected current suite or producer setup.
    # When: the concrete collection entrypoint is asked to reuse that destination.
    with pytest.raises(ValueError, match="must be absent"):
        # Then: refusal precedes any numerical collection or overwrite.
        run(
            [
                "--workspace-root",
                str(tmp_path),
                "--expected-suite-sha256",
                "1" * 64,
                "--roster-id",
                "1a",
                "--output",
                str(tmp_path),
            ]
        )


def test_should_keep_canonical_attestation_valid_when_a_real_h1_child_refuses() -> None:
    # Given: a fresh collector process with the actual pinned runtime and current suite.
    script = """
import subprocess, sys
from pathlib import Path
from witnesses.tolerance_calibration import tolerance_collection as owner
from witnesses.pytorch_witnesses.pytorch_suite import load_current_witness_suite
assert 'torch' not in sys.modules
owner.capture_runtime_attestation()
root = Path(sys.argv[1])
suite = load_current_witness_suite(root)
try:
    expected = owner.ExpectedH1Case(
        case_manifest_identity='0' * 64,
        case_id='bad',
        declared_phase_ids=('phase01',),
        graph_only=True,
    )
    owner._collect_first_witness(
        root, suite.suite_manifest_sha256, owner.ContentAddressedBundle(),
        {'not-a-roster': expected},
    )
except subprocess.CalledProcessError as error:
    assert error.returncode == 1
else:
    raise AssertionError('H1 child accepted an unknown roster')
assert 'torch' not in sys.modules
owner.capture_runtime_attestation()
print('NUMPY_PARENT_AND_TORCH_CHILD_BOUNDARY_PASS')
"""
    # When: real attestation surrounds a real Torch child selection refusal, without model work.
    result = subprocess.run(
        [sys.executable, "-B", "-c", script, str(_WORKSPACE)],
        check=True,
        capture_output=True,
        timeout=60,
    )
    # Then: the child failure is propagated and cannot contaminate NumPy producing-process claims.
    assert result.stdout.strip() == b"NUMPY_PARENT_AND_TORCH_CHILD_BOUNDARY_PASS"


def _h1_child_fixture(
    root: Path, fault: str | None
) -> tuple[ContentAddressedBundle, dict[str, ExpectedH1Case], bytes]:
    staged = ContentAddressedBundle()
    authority = generation_source_record(root)
    cases = [
        distinct_case_document(staged, "1a", 1, case_kind="graph_only"),
        distinct_case_document(staged, "2b", 40, case_kind="four_apply"),
    ]
    expected_cases: dict[str, ExpectedH1Case] = {
        "2b": ExpectedH1Case(
            case_manifest_identity=f"{40:064x}",
            case_id="case_2b",
            declared_phase_ids=("apply01", "apply02", "apply03", "apply04"),
            graph_only=False,
        ),
        "1a": ExpectedH1Case(
            case_manifest_identity=f"{1:064x}",
            case_id="case_1a",
            declared_phase_ids=("phase01",),
            graph_only=True,
        ),
    }
    document = h1_manifest_document(cases, implementation=authority)
    first_auth = cast(list[dict[str, object]], cases[0]["input_authorities"])
    first_graph = cast(
        list[dict[str, object]], cast(dict[str, Any], cases[0]["graph_only"])["forward"]
    )
    fault_updates: dict[str, tuple[dict[str, object], str, object]] = {
        "manifest-fields": (document, "unexpected", "1"),
        "evidence-kind": (document, "evidence_kind", "other_evidence_kind"),
        "source": (document, "implementation", {**authority, "source_commit": "b" * 40}),
        "selection-count": (document, "case_count", "3"),
        "selection-roster": (cases[0], "roster_id", "3"),
        "selection-suite": (cases[0], "suite_identity", "9" * 64),
        "selection-manifest": (cases[0], "case_manifest_identity", "9" * 64),
        "selection-case-id": (cases[0], "case_id", "wrong_case"),
        "selection-phases": (cases[0], "declared_phase_ids", ["phase99"]),
        "selection-kind": (cases[0], "graph_only", None),
        "empty-steps": (cases[1], "steps", []),
        "missing-reset": (cases[1], "reset", None),
        "case-extra-field": (cases[0], "unexpected", "1"),
        "unauthenticated-dict": (cases[0], "input", {"bogus": 1}),
        "ref-path-mismatch": (
            first_graph[0],
            "tensorpack",
            {
                **cast(dict[str, object], first_graph[0]["tensorpack"]),
                "path": "objects/00/" + "0" * 64,
            },
        ),
        "ref-non-hex": (
            first_graph[0],
            "tensorpack",
            {**cast(dict[str, object], first_graph[0]["tensorpack"]), "sha256": "not-hex"},
        ),
        "authority-fields": (first_auth[0], "unexpected", "1"),
        "authority": (first_auth[0], "sha256", "1" * 64),
        "carrier": (first_auth[1], "retained_input", first_auth[0]["retained_input"]),
    }
    if fault in fault_updates:
        target, key, value = fault_updates[fault]
        target[key] = value
    return staged, expected_cases, rfc8785.dumps(cast(Any, document))


@pytest.mark.parametrize(
    ("fault", "message"),
    [
        (None, None),
        ("manifest-fields", "H1 manifest fields differ"),
        ("evidence-kind", "H1 evidence kind differs"),
        ("source", "current clean producer source"),
        ("selection-count", "H1 input selection differs"),
        ("selection-roster", "H1 input selection differs"),
        ("selection-suite", "H1 input selection differs"),
        ("selection-manifest", "H1 input selection differs"),
        ("selection-case-id", "H1 input selection differs"),
        ("selection-phases", "H1 input selection differs"),
        ("selection-kind", "H1 input selection differs"),
        ("empty-steps", "training case step count differs"),
        ("missing-reset", "reset presence differs from declared phases"),
        ("case-extra-field", "H1 case fields differ"),
        ("unauthenticated-dict", "H1 stored record fields differ"),
        ("ref-path-mismatch", "calibration reference identity differs"),
        ("ref-non-hex", "lowercase SHA-256"),
        ("missing", "contained regular file"),
        ("corrupt", "object identity differs"),
        ("extra-object", "bundle closure mismatch"),
        ("symlink-object", "unsafe symbolic link"),
        ("non-regular-entry", "non-regular entry"),
        ("authority-fields", "H1 input authority fields differ"),
        ("authority", "input authority identity differs"),
        ("carrier", "carrier identity must not retain undisclosed bytes"),
    ],
    ids=(
        "exact",
        "manifest-fields",
        "bad-evidence-kind",
        "changed-child",
        "selection-count",
        "selection-roster",
        "selection-suite",
        "selection-manifest",
        "selection-case-id",
        "selection-phases",
        "selection-kind",
        "empty-steps",
        "missing-reset",
        "case-extra-field",
        "unauthenticated-dict",
        "renamed-reference",
        "non-hex-digest",
        "missing-object",
        "corrupt-object",
        "extra-child-object",
        "symlink-child-object",
        "non-regular-child-entry",
        "malformed-authority-fields",
        "changed-authority-sha",
        "carrier-with-bytes",
    ),
)
def test_should_bind_h1_child_to_exact_inputs_when_existing_evaluator_is_routed(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    fault: str | None,
    message: str | None,
) -> None:
    # Given: distinct CAS objects at every H1 site so skipping any site breaks bundle closure.
    root, _ = _committed_lifecycle_source(tmp_path / "source")
    staged, expected_cases, raw = _h1_child_fixture(root, fault)

    def child(
        command: list[str], *, check: bool, stdout: int, timeout: int
    ) -> subprocess.CompletedProcess[bytes]:
        output = Path(command[command.index("--objects") + 1])
        assert command == [
            sys.executable,
            "-B",
            "-m",
            "witnesses.pytorch_lifecycle.pytorch_lifecycle_suite",
            "--workspace-root",
            str(root),
            "--expected-suite-sha256",
            "a" * 64,
            "--objects",
            str(output),
            "--roster-id",
            "2b",
            "--roster-id",
            "1a",
        ]
        assert (check, stdout, timeout) == (True, subprocess.PIPE, 600)
        staged.publish(output)
        retained = output / next(iter(staged.snapshot()))
        if fault == "missing":
            retained.unlink()
        elif fault == "corrupt":
            data = retained.read_bytes()
            retained.write_bytes(data[:-1] + bytes((data[-1] ^ 1,)))
        elif fault == "extra-object":
            (output / "extra.bin").write_bytes(b"unreferenced")
        elif fault == "symlink-object":
            (output / "link.bin").symlink_to(retained)
        elif fault == "non-regular-entry":
            os.mkfifo(output / "pipe.bin")
        return subprocess.CompletedProcess(command, 0, raw)

    monkeypatch.setattr(
        collection_owner, "subprocess", SimpleNamespace(run=child, PIPE=subprocess.PIPE)
    )
    retained_bundle = ContentAddressedBundle()
    # When: the parent collects exactly the selected suite and rosters.
    # Then: all 30 distinct child objects enter CAS verbatim and any tamper refuses atomically.
    if message is not None:
        with pytest.raises(ValueError, match=message):
            collection_owner._collect_first_witness(root, "a" * 64, retained_bundle, expected_cases)
        assert not retained_bundle.snapshot()
        return
    result = collection_owner._collect_first_witness(
        root, "a" * 64, retained_bundle, expected_cases
    )
    assert result == raw and retained_bundle.snapshot() == staged.snapshot()
    assert len(retained_bundle.snapshot()) == len(staged.snapshot()) == _TWO_CASE_OBJECT_COUNT


def _stub_bf16_suite(rosters: tuple[str, ...]) -> SimpleNamespace:
    cases = tuple(
        SimpleNamespace(
            manifest_sha256=f"{index + 1:064x}",
            manifest=SimpleNamespace(
                numeric_mode="bf16", roster_id=roster, case_id=f"case_{roster}"
            ),
            configuration=SimpleNamespace(optimizer_configuration=None),
            phases=(SimpleNamespace(phase_id="phase01"),),
        )
        for index, roster in enumerate(rosters)
    )
    return SimpleNamespace(suite_manifest_sha256="a" * 64, cases=cases)


@pytest.mark.parametrize(
    ("fault", "roster_ids", "message"),
    [
        ("dirty-start", ("1a",), "requires a clean committed source"),
        ("missing-case", ("1a",), "requires every current mode case exactly once"),
        ("empty-selection", (), "selection must name distinct current cases"),
        ("duplicate-selection", ("1a", "1a"), "selection must name distinct current cases"),
        ("unknown-selection", ("not-a-roster",), "selection must name distinct current cases"),
        ("dirty-mid-run", ("1a",), "source changed during evaluation"),
    ],
    ids=(
        "dirty-start",
        "incomplete-bf16-suite",
        "empty-selection",
        "duplicate-selection",
        "unknown-selection",
        "dirty-mid-run",
    ),
)
def test_should_refuse_invalid_source_suite_or_selection_when_collection_runs(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    fault: str,
    roster_ids: tuple[str, ...],
    message: str,
) -> None:
    # Given: a real isolated git checkout and one planted source, suite, or selection violation.
    root, _ = _committed_lifecycle_source(tmp_path / "source")
    if fault == "dirty-start":
        (root / "canonical-reference/witnesses/fixture.py").write_text("VALUE = 2\n")
    expected_rosters = tuple(row.roster_id for row in SCENARIO_DEFINITIONS if row.golden_bearing)
    suite_rosters = expected_rosters[:-1] if fault == "missing-case" else expected_rosters

    def _load_suite(_root: Path, *, expected_suite_sha256: str) -> SimpleNamespace:
        suite = _stub_bf16_suite(suite_rosters)
        suite.suite_manifest_sha256 = expected_suite_sha256
        return suite

    monkeypatch.setattr(collection_owner, "load_current_witness_suite", _load_suite)
    if fault == "dirty-mid-run":
        monkeypatch.setattr(collection_owner, "capture_runtime_attestation", SimpleNamespace)
        monkeypatch.setattr(collection_owner, "encode_runtime_attestation", lambda _a: b"{}")
        monkeypatch.setattr(
            collection_owner, "_collect_first_witness", lambda _r, _s, _b, _e, **_kw: b"{}"
        )
        monkeypatch.setattr(collection_owner, "load_tolerance_case", lambda _s, _c: (None, None))

        def dirty_source(_material: object, _inputs: object) -> tuple[CollectedTolerancePhase, ...]:
            (root / "canonical-reference/witnesses/fixture.py").write_text("VALUE = 3\n")
            return ()

        monkeypatch.setattr(collection_owner, "collect_tolerance_case", dirty_source)
    # When: generate_tolerance_collection enforces clean source, suite completeness, and selection.
    # Then: every precondition and mid-run source-change guard refuses with its domain message.
    with pytest.raises(ValueError, match=message):
        generate_tolerance_collection(root, expected_suite_sha256="a" * 64, roster_ids=roster_ids)
