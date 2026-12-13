"""Malformed-boundary tests for the suite generation authority identity."""

import hashlib
from dataclasses import replace
from pathlib import Path
from typing import cast

import pytest
from pytest import MonkeyPatch

import kamerton_canonical.runner.suite.suite_authority as authority_module
import witnesses.numerics_study.numerics_runtime_attestation as runtime_module
from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.runner.protocol.artifact_identity import (
    PRE_GOLDEN_DECISION_IDS,
    GenerationIdentity,
)
from kamerton_canonical.runner.suite.generation_source import (
    GenerationSourceError,
    generation_source_payloads,
)
from kamerton_canonical.runner.suite.suite_authority import (
    GenerationProducer,
    RuntimeAttestationArtifact,
    decode_runtime_attestation,
    encode_runtime_attestation,
    generation_identity_payload,
)
from tests.suite.suite_authority_test_support import (
    attestation_payload,
    build_test_generation_identity,
    install_in_memory_committed_source,
    runtime_artifact,
    source_root,
    write_source_closure,
)


@pytest.fixture(autouse=True)
def _use_in_memory_committed_source(monkeypatch: MonkeyPatch) -> None:
    install_in_memory_committed_source(monkeypatch)


class WhenGenerationAuthorityBoundaryInputsAreMalformed:
    @pytest.mark.parametrize(
        "source_paths",
        (
            pytest.param(("/generator/input.json",), id="absolute"),
            pytest.param(("generator/b.json", "generator/a.json"), id="unsorted"),
            pytest.param(("generator/a.json", "generator/a.json"), id="duplicate"),
        ),
    )
    def should_refuse_noncanonical_generator_data_inputs(
        self, source_paths: tuple[str, ...]
    ) -> None:
        # Given: an invalid data-input note, not a manual generator source closure
        # When: a producer is constructed
        # Then: path spelling, order and uniqueness remain unambiguous
        with pytest.raises(CanonicalReferenceError):
            GenerationProducer(
                generator_id="fixture", executing_source_root=Path(), input_files=source_paths
            )

    def should_refuse_a_source_root_other_than_the_executing_checkout(self, tmp_path: Path) -> None:
        # Given: valid authority bytes in one tree but a generator executing from another
        generation_root = source_root(tmp_path / "source-checkout")
        executing_root = tmp_path / "executing-checkout"

        # When: generation identity authenticates the executing source root
        # Then: source provenance cannot be borrowed from the other checkout
        with pytest.raises(CanonicalReferenceError, match="executing generator checkout"):
            build_test_generation_identity(
                source_root=generation_root,
                executing_source_root=executing_root,
                runtime_attestation_payload=attestation_payload(),
            )

    def should_refuse_strict_json_and_incomplete_source_closures(self, tmp_path: Path) -> None:
        # Given: malformed JSON boundaries and incomplete authority/source trees
        malformed = (
            (cast(bytes, object()), "exact bytes"),
            (b'{"x":1,"x":2}', "strict JSON"),
            (b'{"x":NaN}', "strict JSON"),
            (b"\xff", "strict JSON"),
            (b"[]", "one JSON object"),
        )
        decision_root = source_root(tmp_path / "decisions")
        (decision_root / "spec" / "decisions" / "ARCH-001.json").write_bytes(b"")
        absent_source_root = tmp_path / "absent"
        incomplete_source_root = tmp_path / "incomplete"
        complete_source_root = tmp_path / "complete"
        write_source_closure(incomplete_source_root)
        write_source_closure(complete_source_root)
        data_paths = ("spec/assets/consumed-versions.json",)
        missing_source = incomplete_source_root / data_paths[0]
        missing_source.unlink()
        nested_source = complete_source_root / data_paths[0]
        decision_payloads = {
            f"spec/decisions/{decision_id}.json": (
                decision_root / "spec" / "decisions" / f"{decision_id}.json"
            ).read_bytes()
            for decision_id in PRE_GOLDEN_DECISION_IDS
        }

        # When: each strict decoder or closure collector runs
        # Then: no malformed byte object or incomplete closure is admitted
        for payload, message in malformed:
            with pytest.raises(CanonicalReferenceError, match=message):
                authority_module._strict_json_object(payload, "edge")
        with pytest.raises(CanonicalReferenceError, match="is empty"):
            authority_module._decision_payloads(decision_payloads)
        with pytest.raises(GenerationSourceError, match="unavailable"):
            generation_source_payloads(absent_source_root, data_paths)
        with pytest.raises(GenerationSourceError, match=data_paths[0]):
            generation_source_payloads(incomplete_source_root, data_paths)
        source_payloads = generation_source_payloads(complete_source_root, data_paths)
        assert len(source_payloads) == len(data_paths)
        assert nested_source.relative_to(complete_source_root).as_posix() in {
            name for name, _payload in source_payloads
        }
        before = source_payloads
        nested_source.write_text("VALUE = 3\n", encoding="utf-8")
        after = generation_source_payloads(complete_source_root, data_paths)
        assert before != after

    def should_refuse_invalid_runtime_artifact_and_external_identity_types(
        self, monkeypatch: MonkeyPatch
    ) -> None:
        # Given: one valid wrapper plus malformed typed and external identities
        artifact = runtime_artifact()
        payload = encode_runtime_attestation(artifact)

        # When: typed construction, encoding, decoding, and lineage serialization run
        # Then: each exact-type or digest boundary fails closed
        with monkeypatch.context() as scoped:

            def reject_validation(_: object, __: object) -> None:
                raise runtime_module.NumericsRuntimeError("rejected")

            scoped.setattr(runtime_module, "validate_attestation", reject_validation)
            with pytest.raises(CanonicalReferenceError, match="helper validation"):
                replace(artifact)
        with pytest.raises(CanonicalReferenceError, match="one exact object"):
            authority_module._canonical_object_payload([], "edge")
        with pytest.raises(CanonicalReferenceError, match="exact artifact type"):
            encode_runtime_attestation(cast(RuntimeAttestationArtifact, object()))
        with pytest.raises(CanonicalReferenceError, match="external identity is invalid"):
            decode_runtime_attestation(payload, expected_byte_count=-1, expected_sha256="0" * 64)
        with pytest.raises(CanonicalReferenceError, match="exact type"):
            generation_identity_payload(cast(GenerationIdentity, object()))
        monkeypatch.setattr(authority_module, "encode_runtime_attestation", lambda _: b"changed")
        with pytest.raises(CanonicalReferenceError, match="disagree"):
            decode_runtime_attestation(
                payload,
                expected_byte_count=len(payload),
                expected_sha256=hashlib.sha256(payload).hexdigest(),
            )
