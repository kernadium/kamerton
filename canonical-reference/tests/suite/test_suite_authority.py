"""Focused exact-byte tests for the suite generation authority identity."""

import hashlib
import json
from pathlib import Path
from typing import Any, cast

import pytest
import rfc8785
from pytest import MonkeyPatch

import witnesses.numerics_study.numerics_configuration_study as study_module
import witnesses.numerics_study.numerics_runtime_attestation as runtime_module
from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.runner.protocol.artifact_identity import PRE_GOLDEN_DECISION_IDS
from kamerton_canonical.runner.suite.suite_authority import (
    CANONICAL_NUMERICS_ID,
    GENERATOR_ID,
    RUNTIME_ATTESTATION_CONTRACT,
    capture_runtime_attestation,
    decode_runtime_attestation,
    encode_runtime_attestation,
    generation_identity_payload,
)
from tests.suite.suite_authority_test_support import (
    REFERENCE_REVISION,
    attestation_payload,
    build_test_generation_identity,
    install_in_memory_committed_source,
    runtime_artifact,
)
from tests.suite.suite_authority_test_support import source_root as make_source_root


@pytest.fixture(autouse=True)
def _use_in_memory_committed_source(monkeypatch: MonkeyPatch) -> None:
    install_in_memory_committed_source(monkeypatch)


class WhenGenerationAuthorityIsDerived:
    def should_name_current_generator_and_semantic_inputs(self, tmp_path: Path) -> None:
        # Given: one complete exact-16 decision tree and one retained runtime attestation
        source_root = make_source_root(tmp_path / "final")

        # When: the complete generation identity is derived
        identity = build_test_generation_identity(
            source_root=source_root,
            reference_revision=REFERENCE_REVISION,
            runtime_attestation_payload=attestation_payload(),
        )

        # Then: the generator names its inputs without duplicating source fingerprints
        assert set(identity.input_files) == {
            *(f"spec/decisions/{decision_id}.json" for decision_id in PRE_GOLDEN_DECISION_IDS),
            "spec/assets/consumed-versions.json",
        }
        assert identity.generator_id == GENERATOR_ID
        assert identity.canonical_numerics_id == CANONICAL_NUMERICS_ID
        assert len(generation_identity_payload(identity)) > 0

    def should_not_fingerprint_an_ordinary_decision_edit(self, tmp_path: Path) -> None:
        # Given: one complete authority identity
        source_root = make_source_root(tmp_path / "final")
        original = build_test_generation_identity(
            source_root=source_root,
            reference_revision=REFERENCE_REVISION,
            runtime_attestation_payload=attestation_payload(),
        )

        # When: one decision is changed through another canonical payload
        path = source_root / "spec" / "decisions" / "SCEN-001.json"
        path.write_bytes(rfc8785.dumps({"decision_id": "SCEN-001", "revision": 9}))
        changed = build_test_generation_identity(
            source_root=source_root,
            reference_revision=REFERENCE_REVISION,
            runtime_attestation_payload=attestation_payload(),
        )

        # Then: the input note stays stable; the edited decision is validated, not byte-pinned
        assert changed == original


class WhenGenerationAuthorityIsIncomplete:
    def should_refuse_a_missing_pre_golden_decision(self, tmp_path: Path) -> None:
        # Given: a decision tree missing the exact final member
        source_root = make_source_root(tmp_path / "final")
        missing = source_root / "spec" / "decisions" / "VOCAB-001.json"
        missing.unlink()

        # When: generation authority is requested
        # Then: no partial exact-16 identity can be formed
        with pytest.raises(CanonicalReferenceError, match="VOCAB-001"):
            build_test_generation_identity(
                source_root=source_root,
                reference_revision=REFERENCE_REVISION,
                runtime_attestation_payload=attestation_payload(),
            )

    def should_refuse_noncanonical_or_misidentified_decision_bytes(self, tmp_path: Path) -> None:
        # Given: one protected file with a foreign identity
        source_root = make_source_root(tmp_path / "final")
        path = source_root / "spec" / "decisions" / "GRAPH-001.json"
        path.write_bytes(rfc8785.dumps({"decision_id": "ARCH-001", "revision": 1}))

        # When: exact identity derivation reaches that file
        # Then: it refuses before hashing an ambiguous authority set
        with pytest.raises(CanonicalReferenceError, match="another decision identity"):
            build_test_generation_identity(
                source_root=source_root,
                reference_revision=REFERENCE_REVISION,
                runtime_attestation_payload=attestation_payload(),
            )

        # Canonical meaning in noncanonical JSON bytes is also refused.
        path.write_bytes(b'{"decision_id": "GRAPH-001", "revision": 1}')
        with pytest.raises(CanonicalReferenceError, match="canonical RFC 8785"):
            build_test_generation_identity(
                source_root=source_root,
                reference_revision=REFERENCE_REVISION,
                runtime_attestation_payload=attestation_payload(),
            )

    def should_refuse_an_empty_runtime_attestation(self, tmp_path: Path) -> None:
        # Given: a complete decision and source tree but no attestation bytes
        source_root = make_source_root(tmp_path / "final")

        # When: generation identity is requested
        # Then: an ordinary absent object cannot be called an attestation
        with pytest.raises(CanonicalReferenceError, match="runtime attestation"):
            build_test_generation_identity(
                source_root=source_root,
                reference_revision=REFERENCE_REVISION,
                runtime_attestation_payload=b"",
            )


class WhenRuntimeAttestationIsRetained:
    def should_authenticate_and_round_trip_only_the_approved_wrapper(self) -> None:
        # Given: helper output validated against the exact pinned request
        payload = encode_runtime_attestation(runtime_artifact())

        # When: a consumer authenticates and decodes the retained object
        decoded = decode_runtime_attestation(
            payload,
            expected_byte_count=len(payload),
            expected_sha256=hashlib.sha256(payload).hexdigest(),
        )

        # Then: the sole approved wrapper and numerics identities round-trip byte exactly
        document = json.loads(payload)
        assert document["contract_id"] == RUNTIME_ATTESTATION_CONTRACT
        assert document["canonical_numerics_id"] == CANONICAL_NUMERICS_ID
        assert encode_runtime_attestation(decoded) == payload

    @pytest.mark.parametrize(
        ("field", "replacement", "message"),
        [
            ("contract_id", "kamerton:runtime_attestation:1.1", "unsupported"),
            ("canonical_numerics_id", "foreign_numerics", "numerics"),
        ],
        ids=("adjacent-contract", "foreign-numerics"),
    )
    def should_refuse_adjacent_or_foreign_wrapper_identity(
        self, field: str, replacement: str, message: str
    ) -> None:
        # Given: authenticated canonical bytes carrying a different wrapper identity
        document = cast(
            dict[str, object], json.loads(encode_runtime_attestation(runtime_artifact()))
        )
        document[field] = replacement
        payload = rfc8785.dumps(cast(Any, document))

        # When: the changed wrapper is authenticated and decoded
        # Then: byte authentication cannot make that contract admissible
        with pytest.raises(CanonicalReferenceError, match=message):
            decode_runtime_attestation(
                payload,
                expected_byte_count=len(payload),
                expected_sha256=hashlib.sha256(payload).hexdigest(),
            )

    def should_refuse_a_self_consistent_but_unpinned_request(self) -> None:
        # Given: a wrapper changed consistently from one to two OpenBLAS threads
        document = cast(
            dict[str, object], json.loads(encode_runtime_attestation(runtime_artifact()))
        )
        environment = cast(dict[str, object], document["requested_environment"])
        environment["OPENBLAS_NUM_THREADS"] = "2"
        resolved = cast(dict[str, object], document["resolved_attestation"])
        cast(dict[str, object], resolved["process_environment"])["OPENBLAS_NUM_THREADS"] = "2"
        cast(dict[str, object], resolved["openblas"])["thread_count"] = 2
        controls = cast(dict[str, object], resolved["controls"])
        cast(dict[str, object], controls["OPENBLAS_NUM_THREADS"])["value"] = 2
        payload = rfc8785.dumps(cast(Any, document))

        # When: the self-consistent but unpinned request is decoded
        # Then: exact byte identity does not authorize a foreign request
        with pytest.raises(CanonicalReferenceError, match="pinned generation request"):
            decode_runtime_attestation(
                payload,
                expected_byte_count=len(payload),
                expected_sha256=hashlib.sha256(payload).hexdigest(),
            )

    def should_refuse_unknown_fields_and_external_identity_drift(self) -> None:
        # Given: one valid retained wrapper
        payload = encode_runtime_attestation(runtime_artifact())
        document = cast(dict[str, object], json.loads(payload))
        document["ordinary_object_claim"] = "attestation"
        unknown = rfc8785.dumps(cast(Any, document))

        # When: the unknown field and mismatched external digest are checked
        # Then: closed fields and external authentication both fail closed
        with pytest.raises(CanonicalReferenceError, match="incomplete or unknown"):
            decode_runtime_attestation(
                unknown,
                expected_byte_count=len(unknown),
                expected_sha256=hashlib.sha256(unknown).hexdigest(),
            )
        with pytest.raises(CanonicalReferenceError, match="external identity mismatched"):
            decode_runtime_attestation(
                payload,
                expected_byte_count=len(payload),
                expected_sha256="0" * 64,
            )


class WhenRuntimeAttestationIsCaptured:
    def should_refuse_drift_between_the_helper_and_byte_producing_process(
        self, monkeypatch: MonkeyPatch
    ) -> None:
        # Given: two individually validated but different resolved runtime records
        parent: dict[str, object] = {"resolved_process": "parent"}
        child: dict[str, object] = {"resolved_process": "isolated_helper"}

        def attest(_: object) -> dict[str, object]:
            return parent

        def validate(value: object, _: object) -> dict[str, object]:
            return cast(dict[str, object], value)

        def study(_: object) -> dict[str, object]:
            return {
                "requested_environment": {},
                "requested_openblas": {},
                "runtime_attestation": child,
            }

        monkeypatch.setattr(runtime_module, "attest_runtime", attest)
        monkeypatch.setattr(runtime_module, "validate_attestation", validate)
        monkeypatch.setattr(study_module, "run_study", study)

        # When: capture compares the helper result with the byte-producing process
        # Then: a child-only attestation cannot be stamped onto parent-produced bytes
        with pytest.raises(CanonicalReferenceError, match="byte-producing process"):
            capture_runtime_attestation()
