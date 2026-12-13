"""Focused case assembly, initialization-DAG, provenance, and timeline checks."""

import pytest

from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.runner.protocol.artifact_identity import (
    ArtifactReference,
    GenerationIdentity,
)
from kamerton_canonical.runner.protocol.consumed_versions import current_consumed_versions
from kamerton_canonical.runner.suite.suite_artifact_writer import (
    CONFIGURATION_CONTRACT,
    EncodedToleranceArtifact,
    SuiteObjectWriter,
    add_json,
    add_tensorpack,
)
from kamerton_canonical.runner.suite.suite_authority import (
    RUNTIME_ATTESTATION_CONTRACT,
    RUNTIME_ATTESTATION_MEDIA_TYPE,
)
from kamerton_canonical.runner.suite.suite_case_generation import (
    CaseExecutionMaterial,
    _add_tolerance_artifacts,
    _expected_tolerance_roles,
    assemble_case_artifacts,
    finalize_case_manifest,
)
from kamerton_canonical.runner.suite.suite_case_material import (
    CaseInputMaterial,
    GraphEvidenceMaterial,
    materialize_case_inputs,
)
from kamerton_canonical.runner.suite.suite_training_artifacts import (
    TrainingBaseReferences,
    add_training_artifacts,
)
from kamerton_canonical.runner.suite.suite_training_generation import execute_training_case

_AUTHORED_INPUT_SHA256 = "d" * 64


def _identity() -> GenerationIdentity:

    return GenerationIdentity(
        consumed_versions=current_consumed_versions(),
        generator_id="suite_test_generator",
        canonical_numerics_id="canonical_r32_pinned_numpy_2_5_5_v1",
        input_files=("spec/assets/consumed-versions.json",),
    )


def _runtime(writer: SuiteObjectWriter) -> ArtifactReference:
    return writer.add(
        b"authenticated-runtime-fixture",
        role="runtime_attestation",
        contract_id=RUNTIME_ATTESTATION_CONTRACT,
        media_type=RUNTIME_ATTESTATION_MEDIA_TYPE,
    )


def _observed_graph() -> GraphEvidenceMaterial:
    return GraphEvidenceMaterial(
        execution=None,
        activation_cache_payload=b"observed-cache",
        forward_output_payload=b"observed-forward",
        forward_pre_round_payload=None,
        backward_output_payload=b"observed-backward",
        backward_pre_round_payload=None,
        gradient_snapshot_payload=b"observed-gradients",
        comparison_sites=("input_gradient", "loss"),
        observed_only=True,
    )


def _typed_fixture(role: str) -> EncodedToleranceArtifact:
    return EncodedToleranceArtifact(
        role=role,
        payload=b'{"typed_tolerance_fixture":true}',
        input_sha256=(_AUTHORED_INPUT_SHA256,),
    )


def _add_training_base(
    writer: SuiteObjectWriter,
    material: CaseInputMaterial,
) -> tuple[dict[str, ArtifactReference], TrainingBaseReferences]:
    artifacts: dict[str, ArtifactReference] = {}
    configuration = add_json(
        writer,
        artifacts,
        "configuration",
        material.configuration_payload,
        CONFIGURATION_CONTRACT,
    )
    effective_input = add_tensorpack(
        writer,
        artifacts,
        "effective_input",
        material.effective_input_payload,
        configuration,
    )
    effective_target = add_tensorpack(
        writer,
        artifacts,
        "effective_target",
        material.effective_target_payload,
        configuration,
    )
    initial_parameters = add_tensorpack(
        writer,
        artifacts,
        "initial_parameters",
        material.initial_parameters_payload,
        configuration,
    )
    return artifacts, (
        configuration,
        effective_input,
        effective_target,
        initial_parameters,
    )


class WhenTheGoldenlessCaseIsAssembled:
    def should_retain_observed_evidence_without_expected_or_tolerance_roles(self) -> None:
        # Given: one goldenless case with retained observed graph evidence
        identity = _identity()
        writer = SuiteObjectWriter(identity)
        material = materialize_case_inputs("4", "bf16")

        # When: its artifacts and manifest are assembled
        pending = assemble_case_artifacts(
            writer,
            CaseExecutionMaterial(
                material=material,
                graph=_observed_graph(),
                training=None,
                tolerances=(),
            ),
            _runtime(writer),
        )
        finalized = finalize_case_manifest(writer, pending, identity)

        # Then: observed evidence is retained without golden-bearing roles
        roles = tuple(reference.role for reference in finalized.manifest.artifacts)
        assert finalized.manifest.artifact_set_kind == "goldenless_scale_diagnostic"
        assert finalized.manifest.golden_status == "absent"
        assert any("observed" in role for role in roles)
        assert not any("expected" in role or role.endswith("_tolerance") for role in roles)

    def should_refuse_even_one_tolerance_payload(self) -> None:
        # Given: one goldenless case and a typed tolerance payload
        identity = _identity()
        writer = SuiteObjectWriter(identity)
        material = materialize_case_inputs("4", "bf16")

        # When: the goldenless case is assembled with that payload
        # Then: its structural tolerance absence is enforced
        with pytest.raises(CanonicalReferenceError, match="tolerance census"):
            assemble_case_artifacts(
                writer,
                CaseExecutionMaterial(
                    material=material,
                    graph=_observed_graph(),
                    training=None,
                    tolerances=(_typed_fixture("phase01_forward_tolerance"),),
                ),
                _runtime(writer),
            )


class WhenTheHostileTrainingCaseIsAssembled:
    def should_bind_raw_inputs_and_preserve_the_initialization_dag(self) -> None:
        # Given: one executed hostile training case
        identity = _identity()
        material = materialize_case_inputs("1-adv", "bf16")
        training = execute_training_case(material)
        writer = SuiteObjectWriter(identity)

        # When: its authenticated artifacts are assembled
        pending = assemble_case_artifacts(
            writer,
            CaseExecutionMaterial(
                material=material,
                graph=None,
                training=training,
                tolerances=tuple(
                    _typed_fixture(f"apply01_{phase}_tolerance")
                    for phase in ("forward", "backward", "optimizer")
                ),
            ),
            _runtime(writer),
        )

        # Then: the raw inputs and initialization DAG remain bound and ordered
        roles = {reference.role: reference for reference in pending.artifacts}
        certificate_inputs = set(roles["failure_certificate"].provenance.input_sha256)
        assert roles["configuration"].sha256 in certificate_inputs
        assert {
            roles["hostile_raw_input"].sha256,
            roles["hostile_raw_parameters"].sha256,
            roles["hostile_raw_target"].sha256,
        }.issubset(certificate_inputs)

        order = writer.emission_order()
        state = roles["initial_optimizer_state_tensorpack"]
        initialization_record = roles["initialization_record"]
        ledger = roles["initial_neuron_reset_ledger"]
        descriptor = roles["initial_optimizer_state"]
        assert (
            order.index(state.path)
            < order.index(initialization_record.path)
            < order.index(ledger.path)
        )
        assert order.index(ledger.path) < order.index(descriptor.path)
        assert {state.sha256, roles["initial_parameters"].sha256}.issubset(
            initialization_record.provenance.input_sha256
        )
        assert (
            roles["apply01_starting_optimizer_state"].sha256
            in roles["apply01_next_parameters"].provenance.input_sha256
        )
        assert (
            roles["apply01_expected_gradient_snapshot"].sha256
            in roles["apply01_next_optimizer_state"].provenance.input_sha256
        )


class WhenTheFourApplyTimelineIsPersisted:
    def should_emit_unfreeze_and_neuron_reset_before_apply_three(self) -> None:
        # Given: one executed four-apply training case
        identity = _identity()
        material = materialize_case_inputs("2a", "bf16")
        training = execute_training_case(material)
        writer = SuiteObjectWriter(identity)
        raw_artifacts, raw_base = _add_training_base(writer, material)
        artifacts = raw_artifacts
        base = raw_base

        # When: its ordered training artifacts are retained
        add_training_artifacts(writer, artifacts, material, training, base)

        # Then: unfreeze and neuron reset precede the third apply
        order = writer.emission_order()
        unfreeze = artifacts["after_apply02_unfreeze_selection"]
        event = artifacts["neuron_reset_event"]
        assert {
            artifacts["apply02_next_parameters"].sha256,
            artifacts["apply02_next_optimizer_state"].sha256,
        }.issubset(unfreeze.provenance.input_sha256)
        assert unfreeze.sha256 in event.provenance.input_sha256
        assert order.index(artifacts["apply02_expected_forward"].path) < order.index(event.path)
        assert order.index(artifacts["neuron_reset_event"].path) < order.index(
            artifacts["apply03_expected_forward"].path
        )


class WhenCaseAssemblyBoundariesAreIncomplete:
    def should_select_graph_only_tolerance_roles_and_refuse_missing_graph_evidence(self) -> None:
        # Given: one graph-only case with no retained execution evidence
        material = materialize_case_inputs("1a", "bf16")
        execution = CaseExecutionMaterial(
            material=material,
            graph=None,
            training=None,
            tolerances=(),
        )
        writer = SuiteObjectWriter(_identity())

        # When: its tolerance census and artifact assembly are requested
        # Then: graph roles are fixed and absent evidence is refused
        assert _expected_tolerance_roles(execution) == (
            "phase01_forward_tolerance",
            "phase01_backward_tolerance",
        )
        with pytest.raises(CanonicalReferenceError, match="omitted its executed graph evidence"):
            assemble_case_artifacts(writer, execution, _runtime(writer))

    def should_refuse_duplicate_tolerance_roles_and_expected_goldenless_payloads(self) -> None:
        # Given: graph and goldenless cases whose existing role maps violate the typed census
        graph_material = materialize_case_inputs("1a", "bf16")
        tolerances = (
            _typed_fixture("phase01_forward_tolerance"),
            _typed_fixture("phase01_backward_tolerance"),
        )
        graph_execution = CaseExecutionMaterial(
            material=graph_material,
            graph=_observed_graph(),
            training=None,
            tolerances=tolerances,
        )
        writer = SuiteObjectWriter(_identity())
        duplicate = writer.add(
            b"prior-tolerance",
            role="phase01_forward_tolerance",
            contract_id="kamerton:tolerance:1.0",
            media_type="application/json",
        )
        goldenless_material = materialize_case_inputs("4", "bf16")
        goldenless_execution = CaseExecutionMaterial(
            material=goldenless_material,
            graph=_observed_graph(),
            training=None,
            tolerances=(),
        )

        # When: tolerance objects are added to each preexisting role map
        # Then: duplicate typed roles and expected goldenless roles are refused
        with pytest.raises(CanonicalReferenceError, match="duplicate typed tolerance"):
            _add_tolerance_artifacts(
                writer,
                {"phase01_forward_tolerance": duplicate},
                graph_execution,
            )
        with pytest.raises(CanonicalReferenceError, match="goldenless case"):
            _add_tolerance_artifacts(
                writer,
                {"phase01_expected_forward": duplicate},
                goldenless_execution,
            )
