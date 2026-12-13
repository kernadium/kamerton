"""Focused refusal and lifecycle edges for the authenticated suite boundary."""

import hashlib
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
import rfc8785
from pytest import MonkeyPatch

import kamerton_canonical.runner.protocol._manifest_wire as manifest_wire_module
import kamerton_canonical.runner.suite.suite_authority as authority_module
import kamerton_canonical.runner.suite.suite_case_material as case_material_module
import kamerton_canonical.runner.suite.suite_records as records_module
import kamerton_canonical.runner.suite.suite_training_artifacts as training_artifacts_module
import kamerton_canonical.runner.suite.suite_training_generation as training_generation_module
import witnesses.numerics_study.numerics_configuration_study as study_module
import witnesses.numerics_study.numerics_runtime_attestation as runtime_module
from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.runner.protocol.artifact_identity import (
    CASE_MANIFEST_CONTRACT,
    SUITE_MANIFEST_CONTRACT,
    GenerationIdentity,
    identity_string_tuple,
)
from kamerton_canonical.runner.protocol.consumed_versions import current_consumed_versions
from kamerton_canonical.runner.scenarios.scenario_execution import GraphPhaseExecution
from kamerton_canonical.runner.suite.suite_artifact_writer import (
    EncodedToleranceArtifact,
    SuiteObjectWriter,
)
from kamerton_canonical.runner.suite.suite_case_material import (
    GraphEvidenceMaterial,
    execute_case_graph,
    materialize_case_inputs,
)
from kamerton_canonical.runner.suite.suite_training_artifacts import add_training_artifacts
from kamerton_canonical.runner.suite.suite_training_generation import (
    EncodedOptimizerState,
    TrainingCaseMaterial,
    execute_training_case,
)


def _identity() -> GenerationIdentity:

    return GenerationIdentity(
        consumed_versions=current_consumed_versions(),
        generator_id="suite_edge_generator",
        canonical_numerics_id="canonical_r32_pinned_numpy_2_5_5_v1",
        input_files=("spec/assets/consumed-versions.json",),
    )


def _encoded_document(document: object) -> bytes:
    return rfc8785.dumps(cast(Any, document))


def _generation_document() -> dict[str, object]:
    return records_module.generation_identity_document(_identity())


def _case_document() -> dict[str, object]:
    return {
        "artifact_set_kind": "mandatory_conformance",
        "artifacts": [],
        "case_id": "edge_case",
        "comparison_sites": ["loss"],
        "contract_id": CASE_MANIFEST_CONTRACT,
        "generation_identity": _generation_document(),
        "golden_status": "v1",
        "numeric_mode": "bf16",
        "roster_id": "1a",
        "variant_id": "benign_mse_output_bias",
    }


def _decode_case_document(document: object) -> None:
    payload = _encoded_document(document)
    records_module.decode_case_manifest(
        payload,
        expected_byte_count=len(payload),
        expected_sha256=hashlib.sha256(payload).hexdigest(),
    )


class WhenTypedSuiteObjectsAreMalformed:
    def should_refuse_invalid_tolerance_role_and_payload_types(self) -> None:
        # Given: a non-tolerance role and an empty typed tolerance payload
        # When: each encoded tolerance carrier is constructed
        # Then: both exact wrapper invariants are enforced
        with pytest.raises(CanonicalReferenceError, match="must end in"):
            EncodedToleranceArtifact(role="forward", payload=b"value", input_sha256=())
        with pytest.raises(CanonicalReferenceError, match="nonempty bytes"):
            EncodedToleranceArtifact(
                role="forward_tolerance",
                payload=b"",
                input_sha256=(),
            )

    def should_refuse_manifest_codec_type_and_json_edges(self) -> None:
        # Given: wrong encoder types, unrepresentable JSON, and strict-reader corruptions
        payload = b"{}"
        digest = hashlib.sha256(payload).hexdigest()

        # When: the manifest codec authenticates each boundary
        # Then: exact types, finite canonical JSON, object roots, and string arrays are required
        with pytest.raises(CanonicalReferenceError, match="case manifest must"):
            records_module.encode_case_manifest(cast(Any, object()))
        with pytest.raises(CanonicalReferenceError, match="suite manifest must"):
            records_module.encode_suite_manifest(cast(Any, object()))
        with pytest.raises(CanonicalReferenceError, match="cannot be represented"):
            manifest_wire_module._canonical_bytes(float("nan"))
        with pytest.raises(CanonicalReferenceError, match="array of strings"):
            identity_string_tuple("not-an-array", "edge")
        with pytest.raises(CanonicalReferenceError, match="non-finite"):
            manifest_wire_module._strict_json_document(b'{"value":NaN}')
        with pytest.raises(CanonicalReferenceError, match="strict UTF-8"):
            manifest_wire_module._strict_json_document(b"\xff")
        with pytest.raises(CanonicalReferenceError, match="root must be an object"):
            manifest_wire_module._strict_json_document(b"[]")
        with pytest.raises(CanonicalReferenceError, match="exact bytes"):
            manifest_wire_module._authenticated_document(
                cast(bytes, object()), expected_byte_count=0, expected_sha256=digest
            )
        with pytest.raises(CanonicalReferenceError, match="must be an integer"):
            manifest_wire_module._authenticated_document(
                payload, expected_byte_count=True, expected_sha256=digest
            )
        with pytest.raises(CanonicalReferenceError, match="exact bytes"):
            records_module.manifest_sha256(cast(bytes, object()))

    def should_refuse_malformed_case_and_suite_document_shapes(self) -> None:
        # Given: closed wrapper fields containing malformed nested array shapes
        artifacts = _case_document()
        artifacts["artifacts"] = "not-an-array"
        bindings = _case_document()
        cast(dict[str, object], bindings["generation_identity"])["input_files"] = {}
        wrong_suite_contract = {
            "cases": [],
            "contract_id": "kamerton:suite_manifest:1.1",
            "diagnostics": [],
            "generation_identity": {},
            "golden_status": "v1",
            "outputs": [],
            "suite_id": "edge_suite",
        }
        wrong_suite_arrays = {**wrong_suite_contract, "contract_id": SUITE_MANIFEST_CONTRACT}
        wrong_suite_arrays["cases"] = "not-an-array"

        # When: each self-authenticated document reaches typed reconstruction
        # Then: artifacts, generation inputs, contract versions, and suite arrays fail closed
        with pytest.raises(CanonicalReferenceError, match="case artifacts"):
            _decode_case_document(artifacts)
        with pytest.raises(CanonicalReferenceError, match="generator input files"):
            _decode_case_document(bindings)
        for document, message in (
            (wrong_suite_contract, "unsupported"),
            (wrong_suite_arrays, "must be arrays"),
        ):
            payload = _encoded_document(document)
            with pytest.raises(CanonicalReferenceError, match=message):
                records_module.decode_suite_manifest(
                    payload,
                    expected_byte_count=len(payload),
                    expected_sha256=hashlib.sha256(payload).hexdigest(),
                )


class WhenRuntimeAttestationCaptureFails:
    def should_translate_helper_capture_and_revalidation_failures(
        self, monkeypatch: MonkeyPatch
    ) -> None:
        # Given: helper failures at initial capture and isolated revalidation
        def reject_capture(_: object) -> dict[str, object]:
            raise runtime_module.NumericsRuntimeError("capture failed")

        monkeypatch.setattr(runtime_module, "attest_runtime", reject_capture)

        # When: the runtime wrapper captures each helper result
        # Then: both helper failure phases are translated to configuration refusal
        with pytest.raises(CanonicalReferenceError, match="capture failed"):
            authority_module.capture_runtime_attestation()

        parent: dict[str, object] = {"process": "parent"}
        child: dict[str, object] = {"process": "child"}
        monkeypatch.setattr(runtime_module, "attest_runtime", lambda _: parent)

        def validate(value: object, _: object) -> dict[str, object]:
            if value is child:
                raise runtime_module.NumericsRuntimeError("revalidation failed")
            return cast(dict[str, object], value)

        monkeypatch.setattr(runtime_module, "validate_attestation", validate)
        monkeypatch.setattr(
            study_module,
            "run_study",
            lambda _: {
                "requested_environment": {},
                "requested_openblas": {},
                "runtime_attestation": child,
            },
        )
        with pytest.raises(CanonicalReferenceError, match="revalidation failed"):
            authority_module.capture_runtime_attestation()

    def should_retain_runtime_attestation_without_a_helper_source_fingerprint(
        self, monkeypatch: MonkeyPatch
    ) -> None:
        # Given: matching validated producing-process and helper runtime observations.
        resolved: dict[str, object] = {"process": "same"}
        monkeypatch.setattr(runtime_module, "attest_runtime", lambda _: resolved)
        monkeypatch.setattr(
            runtime_module,
            "validate_attestation",
            lambda value, _: cast(dict[str, object], value),
        )
        monkeypatch.setattr(
            study_module,
            "run_study",
            lambda _: {
                "requested_environment": {},
                "requested_openblas": {},
                "runtime_attestation": resolved,
            },
        )
        monkeypatch.setattr(
            runtime_module,
            "request_from_record",
            lambda *_: authority_module._runtime_request(),
        )
        # When: actual capture retains the validated requested and resolved documents.
        artifact = authority_module.capture_runtime_attestation()
        # Then: runtime observations remain exact without consulting a helper-source byte pin.
        assert artifact.requested_environment_payload == b"{}"
        assert artifact.requested_openblas_payload == b"{}"
        assert artifact.resolved_attestation_payload == _encoded_document(resolved)


class WhenGoldenlessCaseMaterialIsExecuted:
    def should_retain_actual_observed_bf16_evidence(self) -> None:
        # Given: the governed case-four logical material
        material = materialize_case_inputs("4", "bf16")

        # When: its scale diagnostic graph executes
        evidence = execute_case_graph(material)

        # Then: observed-only evidence has structural trace absence and complete sites
        assert evidence.execution is None
        assert evidence.observed_only is True
        assert {"input_gradient", "logits", "loss"}.issubset(evidence.comparison_sites)

    def should_refuse_hostile_sharing_and_nonmaterialized_numeric_stores(self) -> None:
        # Given: a hostile shared registry, non-bf16 bits, and non-fp32 observed values
        non_bf16 = np.asarray([1.1], dtype=np.float32)
        wrong_dtype = np.asarray([1.0], dtype=np.float64)

        # When: case material or observed records cross their exact storage boundaries
        # Then: all three substitutions are refused
        with pytest.raises(CanonicalReferenceError, match="cannot be replaced"):
            materialize_case_inputs(
                "1-adv",
                "bf16",
                shared_parameters={},
            )
        with pytest.raises(CanonicalReferenceError, match="not a bf16 store"):
            case_material_module._bf16_record("edge", non_bf16)
        with pytest.raises(CanonicalReferenceError, match="finite fp32"):
            case_material_module._fp32_record("edge", cast(Any, wrong_dtype))


class WhenTrainingLifecycleMaterialIsIncomplete:
    def should_refuse_alias_drift_and_outside_apply_numbers(self) -> None:
        # Given: one retained source object and unsupported or mismatched lifecycle aliases
        writer = SuiteObjectWriter(_identity())
        source = writer.add(
            b"source",
            role="source",
            contract_id="kamerton:optimizer_state:1.0",
            media_type="application/json",
        )
        artifacts = {"source": source}

        # When: aliasing and apply-source routing validate their exact bytes and ordinal
        # Then: drift and outside ordinals are refused while apply four resolves exactly
        with pytest.raises(CanonicalReferenceError, match="disagree"):
            training_artifacts_module._checked_alias(artifacts, "source", "destination", b"changed")
        assert training_artifacts_module._starting_source_roles(4) == (
            "apply03_next_parameters",
            "apply03_next_optimizer_state_tensorpack",
            "apply03_next_neuron_reset_ledger",
            "apply03_next_optimizer_state",
        )
        with pytest.raises(CanonicalReferenceError, match="outside SCEN-001"):
            training_artifacts_module._starting_source_roles(5)
        training_artifacts_module._add_composition_aliases(
            {}, cast(Any, SimpleNamespace(apply_number=1))
        )

    def should_refuse_missing_neuron_reset_and_wrong_timeline_count(
        self, monkeypatch: MonkeyPatch
    ) -> None:
        # Given: absent reset material and a two-apply training timeline
        malformed = cast(
            TrainingCaseMaterial,
            SimpleNamespace(
                unfreeze_selection_payload=None, neuron_reset=None, applies=(object(),) * 2
            ),
        )

        # When: lifecycle persistence reaches reset and timeline validation
        # Then: both incomplete shapes are refused
        with pytest.raises(CanonicalReferenceError, match="omitted unfreeze"):
            training_artifacts_module._add_neuron_reset(
                cast(SuiteObjectWriter, object()),
                {},
                cast(Any, object()),
                malformed,
                cast(Any, object()),
            )
        monkeypatch.setattr(training_artifacts_module, "_add_initialization", lambda *_: None)
        with pytest.raises(CanonicalReferenceError, match="one or four"):
            add_training_artifacts(
                cast(SuiteObjectWriter, object()),
                {},
                cast(Any, object()),
                malformed,
                cast(Any, object()),
            )

    def should_refuse_graph_only_training_and_goldenless_optimizer_evidence(
        self, monkeypatch: MonkeyPatch
    ) -> None:
        # Given: graph-only material and a training row whose graph execution is absent
        graph_material = materialize_case_inputs("1a", "bf16")
        training_material = materialize_case_inputs("1-adv", "bf16")
        absent_evidence = cast(
            GraphEvidenceMaterial,
            SimpleNamespace(execution=cast(GraphPhaseExecution | None, None)),
        )

        # When: initialization, apply, neuron reset, and complete timelines are requested
        # Then: optimizer absence and goldenless execution are refused at their own boundaries
        with pytest.raises(CanonicalReferenceError, match="initialization requires"):
            training_generation_module._initialize_training(graph_material)
        with pytest.raises(CanonicalReferenceError, match="training apply requires"):
            training_generation_module._execute_apply(
                graph_material,
                apply_number=1,
                parameters={},
                starting_state=cast(EncodedOptimizerState, object()),
                freeze_selection=cast(Any, object()),
            )
        with pytest.raises(CanonicalReferenceError, match="neuron reset requires"):
            training_generation_module._reset_neurons(
                graph_material,
                cast(Any, object()),
                {},
                cast(EncodedOptimizerState, object()),
            )
        with pytest.raises(CanonicalReferenceError, match="no training timeline"):
            execute_training_case(graph_material)

        monkeypatch.setattr(
            training_generation_module, "execute_case_graph", lambda *_, **__: absent_evidence
        )
        with pytest.raises(CanonicalReferenceError, match="cannot enter optimizer"):
            training_generation_module._execute_apply(
                training_material,
                apply_number=1,
                parameters={},
                starting_state=cast(EncodedOptimizerState, object()),
                freeze_selection=cast(Any, object()),
            )
