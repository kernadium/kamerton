"""Source-owned current answer membership authenticates suite, selftest, and calibration closure."""

from __future__ import annotations

import hashlib
import json
from types import SimpleNamespace
from typing import Any

import pytest

from kamerton_canonical.runner.artifacts.content_store import BundleError, object_path_for_sha256
from kamerton_canonical.runner.current_answers import inventory as inv_module
from kamerton_canonical.runner.current_answers.inventory import current_answer_objects
from kamerton_canonical.runner.current_answers.placement import ANSWER_ROOTS
from kamerton_canonical.runner.protocol.artifact_identity import (
    CASE_MANIFEST_CONTRACT,
    ArtifactProvenance,
    ArtifactReference,
    SuiteCaseReference,
)

_EXPECTED_SYNTHETIC_OBJECT_COUNT = 4


def _json_bytes(document: object) -> bytes:
    return json.dumps(document, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _cas_ref(payload: bytes, *, root: str | None = None) -> tuple[str, dict[str, object]]:
    digest = hashlib.sha256(payload).hexdigest()
    relative = object_path_for_sha256(digest)
    path = relative if root is None else f"{root}/{relative}"
    return relative, {"path": path, "sha256": digest, "byte_count": len(payload)}


def _minimal_synthetic_store() -> dict[str, bytes]:
    suite_root, centers_root = ANSWER_ROOTS
    child_payload = b"case-artifact-payload"
    child_rel, child_ref = _cas_ref(child_payload)
    case_doc = {
        "schema": "kamerton.canonical-case/v1",
        "roster_id": "1a",
        "case_id": "case-1",
        "numeric_mode": "fp32",
        "artifacts": [
            {
                "role": "input_tensor",
                "media_type": "application/octet-stream",
                "path": child_ref["path"],
                "sha256": child_ref["sha256"],
                "byte_count": child_ref["byte_count"],
            }
        ],
    }
    case_payload = _json_bytes(case_doc)
    case_rel, case_ref = _cas_ref(case_payload)
    suite_doc = {
        "schema": "kamerton.canonical-suite/v1",
        "reference_revision": "1" * 40,
        "cases": [
            {
                "roster_id": "1a",
                "case_id": "case-1",
                "numeric_mode": "fp32",
                "manifest": case_ref,
            }
        ],
        "diagnostics": [],
        "outputs": [case_ref, child_ref],
    }
    suite_payload = _json_bytes(suite_doc)
    suite_rel, suite_ref = _cas_ref(suite_payload, root=suite_root)
    center_payload = b"center-tensorpack"
    center_rel, center_ref = _cas_ref(center_payload)
    calibration_doc = {
        "schema": "kamerton.tolerance-calibration-registry/v1",
        "revision": 1,
        "centers": [{"identity": "center-1", "tensorpack": center_ref, "record_count": 1}],
    }
    selftest_doc = {
        "schema": "kamerton.selftest-fixtures/v1",
        "retained_suite": {"manifest": suite_ref},
        "fixtures": [],
    }
    return {
        "spec/canonical-reference-status.json": _json_bytes({"suite_manifest": suite_ref}),
        "tests/conformance/selftest-fixtures/manifest.json": _json_bytes(selftest_doc),
        "spec/assets/tolerance/calibration.json": _json_bytes(calibration_doc),
        f"{suite_root}/{suite_rel}": suite_payload,
        f"{suite_root}/{case_rel}": case_payload,
        f"{suite_root}/{child_rel}": child_payload,
        f"{centers_root}/{center_rel}": center_payload,
    }


def _rebind_suite(
    store: dict[str, bytes], status: dict[str, Any], suite_doc: dict[str, Any]
) -> None:
    suite_root = ANSWER_ROOTS[0]
    new_suite = _json_bytes(suite_doc)
    rel, ref = _cas_ref(new_suite, root=suite_root)
    store[f"{suite_root}/{rel}"] = new_suite
    status["suite_manifest"] = ref
    store["spec/canonical-reference-status.json"] = _json_bytes(status)
    selftest = json.loads(store["tests/conformance/selftest-fixtures/manifest.json"])
    selftest["retained_suite"]["manifest"] = ref
    store["tests/conformance/selftest-fixtures/manifest.json"] = _json_bytes(selftest)


def _install_synthetic_decoders(
    monkeypatch: pytest.MonkeyPatch, *, centers_override: object | None = None
) -> None:
    provenance = ArtifactProvenance(
        producer_id="synthetic_inventory_fixture_v1",
        input_files=("spec/assets/consumed-versions.json",),
        input_sha256=("1" * 64,),
    )

    def _decode_suite(payload: bytes, **_kwargs: object) -> object:
        doc = json.loads(payload)
        return SimpleNamespace(
            cases=tuple(
                SuiteCaseReference(
                    roster_id=case_entry["roster_id"],
                    numeric_mode=case_entry["numeric_mode"],
                    manifest=ArtifactReference(
                        role="case_manifest",
                        contract_id=CASE_MANIFEST_CONTRACT,
                        media_type="application/json",
                        path=case_entry["manifest"]["path"],
                        sha256=case_entry["manifest"]["sha256"],
                        byte_count=str(case_entry["manifest"]["byte_count"]),
                        provenance=provenance,
                    ),
                )
                for case_entry in doc["cases"]
            ),
            diagnostics=(),
            outputs=tuple(
                SimpleNamespace(
                    path=output_entry["path"],
                    sha256=output_entry["sha256"],
                    byte_count=output_entry["byte_count"],
                )
                for output_entry in doc["outputs"]
            ),
        )

    def _decode_case(payload: bytes, **_kwargs: object) -> object:
        doc = json.loads(payload)
        return SimpleNamespace(
            roster_id=doc["roster_id"],
            numeric_mode=doc["numeric_mode"],
            artifacts=tuple(
                SimpleNamespace(
                    path=artifact["path"],
                    sha256=artifact["sha256"],
                    byte_count=artifact["byte_count"],
                )
                for artifact in doc["artifacts"]
            ),
        )

    monkeypatch.setattr(inv_module, "selftest_manifest_document", lambda doc: doc)
    monkeypatch.setattr(inv_module, "decode_suite_manifest", _decode_suite)
    monkeypatch.setattr(inv_module, "decode_case_manifest", _decode_case)
    monkeypatch.setattr(
        inv_module,
        "_registry_document",
        (lambda _p: (None, centers_override))
        if centers_override is not None
        else (lambda payload: (None, json.loads(payload)["centers"])),
    )


def test_should_select_sorted_unique_answer_objects_when_declarations_agree(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: a complete synthetic current-answer closure whose declarations agree.
    store = _minimal_synthetic_store()
    _install_synthetic_decoders(monkeypatch)
    # When: current answer membership is projected from the source-owned declarations.
    objects = current_answer_objects(store.__getitem__)
    # Then: every selected CAS object is returned once in sorted canonical path order.
    expected_paths = sorted(path for path in store if path.startswith(ANSWER_ROOTS))
    assert [item.path for item in objects] == expected_paths
    assert len(objects) == _EXPECTED_SYNTHETIC_OBJECT_COUNT


@pytest.mark.parametrize(
    ("mutation", "pattern"),
    (
        pytest.param("status-not-object", "not an object", id="status-not-object"),
        pytest.param("wrong-cas-path", "exact CAS path", id="wrong-cas-path"),
        pytest.param("bool-byte-count", "positive byte count", id="bool-byte-count"),
        pytest.param("non-numeric-byte-count", "positive byte count", id="non-numeric-byte-count"),
        pytest.param("zero-byte-count", "positive byte count", id="zero-byte-count"),
        pytest.param("leading-zero-byte-count", "positive byte count", id="leading-zero-count"),
    ),
)
def test_should_refuse_malformed_answer_identity_when_status_locator_is_read(
    mutation: str, pattern: str
) -> None:
    # Given: a synthetic store whose top-level status locator carries one invalid identity field.
    store = _minimal_synthetic_store()
    status: dict[str, Any] = json.loads(store["spec/canonical-reference-status.json"])
    if mutation == "status-not-object":
        store["spec/canonical-reference-status.json"] = b"[]"
    else:
        field_updates: dict[str, tuple[str, object]] = {
            "wrong-cas-path": ("path", f"{ANSWER_ROOTS[0]}/objects/wrong.bin"),
            "bool-byte-count": ("byte_count", True),
            "non-numeric-byte-count": ("byte_count", "not-an-int"),
            "zero-byte-count": ("byte_count", 0),
            "leading-zero-byte-count": ("byte_count", f"0{status['suite_manifest']['byte_count']}"),
        }
        key, value = field_updates[mutation]
        status["suite_manifest"][key] = value
        store["spec/canonical-reference-status.json"] = _json_bytes(status)
    # When: current answer membership authenticates the status locator.
    with pytest.raises(BundleError, match=pattern):
        # Then: non-object status, wrong CAS path, or non-canonical byte counts refuse.
        current_answer_objects(store.__getitem__)


@pytest.mark.parametrize(
    ("mutation", "pattern"),
    (
        pytest.param("selftest-disagrees", "locators disagree", id="selftest-disagrees"),
        pytest.param("case-roster-mismatch", "case identity differs", id="case-roster-mismatch"),
        pytest.param("case-mode-mismatch", "case identity differs", id="case-mode-mismatch"),
        pytest.param("missing-case-child", "omits or contradicts", id="missing-case-child"),
        pytest.param("bad-center-group", "center group fields", id="bad-center-group"),
        pytest.param("bad-center-ref", "center reference fields", id="bad-center-ref"),
        pytest.param("duplicate-path-conflict", "disagree on an object", id="duplicate-conflict"),
    ),
)
def test_should_refuse_inconsistent_closure_when_suite_or_calibration_declarations_conflict(
    monkeypatch: pytest.MonkeyPatch, mutation: str, pattern: str
) -> None:
    # Given: a complete synthetic current-answer closure with one cross-declaration inconsistency.
    store = _minimal_synthetic_store()
    suite_root = ANSWER_ROOTS[0]
    status: dict[str, Any] = json.loads(store["spec/canonical-reference-status.json"])
    suite_doc: dict[str, Any] = json.loads(store[str(status["suite_manifest"]["path"])])
    case_path = f"{suite_root}/{suite_doc['cases'][0]['manifest']['path']}"
    case_doc: dict[str, Any] = json.loads(store[case_path])
    centers_override: object | None = None

    if mutation == "selftest-disagrees":
        _, other_ref = _cas_ref(b"other-suite", root=suite_root)
        selftest = json.loads(store["tests/conformance/selftest-fixtures/manifest.json"])
        selftest["retained_suite"]["manifest"] = other_ref
        store["tests/conformance/selftest-fixtures/manifest.json"] = _json_bytes(selftest)
    elif mutation in ("case-roster-mismatch", "case-mode-mismatch"):
        field, value = (
            ("roster_id", "2a") if mutation == "case-roster-mismatch" else ("numeric_mode", "bf16")
        )
        case_doc[field] = value
        new_case = _json_bytes(case_doc)
        rel, ref = _cas_ref(new_case)
        store[f"{suite_root}/{rel}"] = new_case
        suite_doc["cases"][0]["manifest"] = ref
        suite_doc["outputs"][0] = ref
        _rebind_suite(store, status, suite_doc)
    elif mutation == "missing-case-child":
        suite_doc["outputs"] = [suite_doc["outputs"][0]]
        _rebind_suite(store, status, suite_doc)
    elif mutation == "bad-center-group":
        centers_override = [{"identity": "center-1"}]
    elif mutation == "bad-center-ref":
        centers_override = [
            {"identity": "center-1", "tensorpack": {"path": "x"}, "record_count": 1}
        ]
    elif mutation == "duplicate-path-conflict":
        conflict = {
            **suite_doc["outputs"][0],
            "byte_count": int(suite_doc["outputs"][0]["byte_count"]) + 1,
        }
        suite_doc["outputs"].append(conflict)
        _rebind_suite(store, status, suite_doc)

    _install_synthetic_decoders(monkeypatch, centers_override=centers_override)
    # When: current answer membership projects the conflicting closure.
    with pytest.raises(BundleError, match=pattern):
        # Then: any locator disagreement, missing child, bad center, or conflicting identity fails.
        current_answer_objects(store.__getitem__)
