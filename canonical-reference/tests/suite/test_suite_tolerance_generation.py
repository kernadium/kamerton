"""Focused checks for suite-owned typed tolerance generation and case-4 absence."""

import hashlib
from dataclasses import replace
from types import SimpleNamespace
from typing import cast

import pytest
from pytest import MonkeyPatch

import kamerton_canonical.runner.suite.suite_tolerance_generation as tolerance_generation_module
from kamerton_canonical.diagnostics.tolerance_asset_codec import decode_tolerance_asset
from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.optimizer.tolerance.tolerance_asset_codec import (
    decode_optimizer_tolerance_asset,
)
from kamerton_canonical.optimizer.tolerance.tolerance_types import OptimizerTensorTolerance
from kamerton_canonical.runner.optimizer_composition.optimizer_composition import (
    zero_optimizer_tolerance_inputs,
)
from kamerton_canonical.runner.protocol.artifact_identity import GenerationIdentity
from kamerton_canonical.runner.protocol.consumed_versions import current_consumed_versions
from kamerton_canonical.runner.scenarios.scenario_execution import GraphPhaseExecution
from kamerton_canonical.runner.suite.suite_artifact_writer import EncodedToleranceArtifact
from kamerton_canonical.runner.suite.suite_case_material import (
    GraphEvidenceMaterial,
    execute_case_graph,
    materialize_case_inputs,
)
from kamerton_canonical.runner.suite.suite_route_catalog import authenticated_seed_catalog_payload
from kamerton_canonical.runner.suite.suite_tolerance_generation import generate_case_tolerances
from kamerton_canonical.runner.suite.suite_training_generation import (
    TrainingCaseMaterial,
    execute_training_case,
)

_CATALOG_PAYLOAD = authenticated_seed_catalog_payload()
_CATALOG_SHA256 = hashlib.sha256(_CATALOG_PAYLOAD).hexdigest()


def _identity() -> GenerationIdentity:

    return GenerationIdentity(
        consumed_versions=current_consumed_versions(),
        generator_id="suite_test_generator",
        canonical_numerics_id="canonical_r32_pinned_numpy_2_5_5_v1",
        input_files=("spec/assets/consumed-versions.json",),
    )


def _goldenless_evidence() -> GraphEvidenceMaterial:
    return GraphEvidenceMaterial(
        execution=None,
        activation_cache_payload=b"observed-cache",
        forward_output_payload=b"observed-forward",
        forward_pre_round_payload=None,
        backward_output_payload=b"observed-backward",
        backward_pre_round_payload=None,
        gradient_snapshot_payload=b"observed-gradient",
        comparison_sites=("loss",),
        observed_only=True,
    )


class WhenGraphToleranceAssetsAreGenerated:
    def should_encode_both_complete_typed_phases(self) -> None:
        # Given: one golden-bearing graph execution with both numeric traces
        material = materialize_case_inputs("1a", "bf16")
        graph = execute_case_graph(material)

        # When: the suite adapter derives its tolerance artifacts
        artifacts = generate_case_tolerances(
            material,
            graph,
            None,
            elementary_envelope_catalog_payload=_CATALOG_PAYLOAD,
        )

        # Then: both shared wrappers authenticate and retain the exact phase identity
        assert tuple(artifact.role for artifact in artifacts) == (
            "phase01_forward_tolerance",
            "phase01_backward_tolerance",
        )
        phases = []
        for artifact in artifacts:
            digest = hashlib.sha256(artifact.payload).hexdigest()
            decoded = decode_tolerance_asset(
                artifact.payload,
                expected_byte_count=len(artifact.payload),
                expected_sha256=digest,
            )
            phases.append(decoded.phase)
            assert decoded.tolerance_decision_id == "TOL-001"
            assert artifact.input_sha256 == tuple(sorted(set(artifact.input_sha256)))
            assert _CATALOG_SHA256 in artifact.input_sha256
        assert tuple(phases) == ("canonical_forward_v1", "canonical_backward_v1")


class WhenTheGoldenlessHedgeIsGenerated:
    def should_emit_no_tolerance_asset(self) -> None:
        # Given: retained direct observed evidence for the governed bf16 hedge
        material = materialize_case_inputs("4", "bf16")

        # When: the TOL adapter generates assets for the hedge
        artifacts = generate_case_tolerances(
            material,
            _goldenless_evidence(),
            None,
            elementary_envelope_catalog_payload=_CATALOG_PAYLOAD,
        )

        # Then: it returns the exact structural absence
        assert artifacts == ()


class WhenThePhaseIsolatedOptimizerToleranceIsGenerated:
    def should_accept_the_authenticated_hostile_gradient_as_an_exact_input(self) -> None:
        # Given: the governed hostile single-apply fp32 diagnostic execution
        material = materialize_case_inputs("1-adv", "fp32")
        training = execute_training_case(material)

        # When: graph and optimizer tolerance assets are generated independently
        artifacts = generate_case_tolerances(
            material,
            None,
            training,
            elementary_envelope_catalog_payload=_CATALOG_PAYLOAD,
        )

        # Then: the optimizer asset exists rather than re-propagating graph-gradient floors
        assert tuple(artifact.role for artifact in artifacts) == (
            "apply01_forward_tolerance",
            "apply01_backward_tolerance",
            "apply01_optimizer_tolerance",
        )
        optimizer = artifacts[-1]
        decoded = decode_optimizer_tolerance_asset(
            optimizer.payload,
            expected_byte_count=len(optimizer.payload),
            expected_sha256=hashlib.sha256(optimizer.payload).hexdigest(),
        )
        assert decoded.exact_update_count == 1
        assert decoded.tolerance_decision_id == "TOL-001"
        assert _CATALOG_SHA256 in optimizer.input_sha256

    def should_chain_all_four_applies_through_the_exact_neuron_reset(self) -> None:
        # Given: one governed four-apply bf16 training execution
        material = materialize_case_inputs("2a", "bf16")
        training = execute_training_case(material)

        # When: its graph and optimizer tolerance chain is generated
        artifacts = generate_case_tolerances(
            material,
            None,
            training,
            elementary_envelope_catalog_payload=_CATALOG_PAYLOAD,
        )

        # Then: every apply retains forward, backward, and optimizer assets in order
        assert tuple(artifact.role for artifact in artifacts) == tuple(
            f"apply{apply_number:02d}_{phase}_tolerance"
            for apply_number in range(1, 5)
            for phase in ("forward", "backward", "optimizer")
        )


class WhenToleranceGenerationInputsAreIncomplete:
    def should_refuse_goldenless_or_untraced_graph_evidence(self) -> None:
        # Given: a golden-bearing material row with absent execution or numeric trace
        material = materialize_case_inputs("1a", "bf16")
        absent = _goldenless_evidence()
        untraced = replace(
            absent,
            execution=cast(
                GraphPhaseExecution,
                SimpleNamespace(
                    forward_result=SimpleNamespace(numeric_trace=None),
                    backward_result=SimpleNamespace(numeric_trace=None),
                ),
            ),
        )

        # When: either evidence object is asked to produce graph tolerances
        # Then: structural execution and trace absence are both refused
        with pytest.raises(CanonicalReferenceError, match="goldenless evidence"):
            tolerance_generation_module._graph_tolerances(
                material, absent, "phase01", material.initial_parameters_payload, _CATALOG_PAYLOAD
            )
        with pytest.raises(CanonicalReferenceError, match="numeric trace"):
            tolerance_generation_module._graph_tolerances(
                material, untraced, "phase01", material.initial_parameters_payload, _CATALOG_PAYLOAD
            )

    def should_omit_absent_pre_round_inputs_without_changing_typed_assets(self) -> None:
        # Given: valid graph evidence whose optional companion payloads are structurally absent
        material = materialize_case_inputs("1a", "fp32")
        evidence = replace(
            execute_case_graph(material),
            forward_pre_round_payload=None,
            backward_pre_round_payload=None,
        )

        # When: typed graph tolerances are generated
        artifacts = generate_case_tolerances(
            material,
            evidence,
            None,
            elementary_envelope_catalog_payload=_CATALOG_PAYLOAD,
        )

        # Then: both required phase assets still exist
        assert tuple(artifact.role for artifact in artifacts) == (
            "phase01_forward_tolerance",
            "phase01_backward_tolerance",
        )

    def should_refuse_wrong_optimizer_row_suffix_and_missing_optimizer(self) -> None:
        # Given: one malformed optimizer row and graph-only case material
        row = cast(
            OptimizerTensorTolerance,
            SimpleNamespace(
                comparison_id="parameter.wrong", per_coordinate_absolute_limits=object()
            ),
        )
        material = materialize_case_inputs("1a", "bf16")

        # When: row chaining or optimizer tolerance generation is requested
        # Then: both closed boundaries refuse their missing identities
        with pytest.raises(CanonicalReferenceError, match="wrong suffix"):
            tolerance_generation_module._row_mapping((row,), ".first_moment")
        with pytest.raises(CanonicalReferenceError, match="requires an optimizer"):
            tolerance_generation_module._optimizer_inputs(
                material, cast(TrainingCaseMaterial, object()), _CATALOG_PAYLOAD
            )

    def should_refuse_invalid_case_shapes_and_apply_evidence(
        self, monkeypatch: MonkeyPatch
    ) -> None:
        # Given: valid graph, training, and goldenless materials with invalid execution pairings
        graph_material = materialize_case_inputs("1a", "bf16")
        graph = execute_case_graph(graph_material)
        training_material = materialize_case_inputs("1-adv", "bf16")
        training = execute_training_case(training_material)
        goldenless = materialize_case_inputs("4", "bf16")

        # When: incompatible execution shapes cross the adapter boundary
        # Then: each structural mismatch is refused
        with pytest.raises(CanonicalReferenceError, match="goldenless diagnostic"):
            generate_case_tolerances(
                goldenless,
                None,
                None,
                elementary_envelope_catalog_payload=_CATALOG_PAYLOAD,
            )
        with pytest.raises(CanonicalReferenceError, match="per-apply"):
            generate_case_tolerances(
                training_material,
                graph,
                training,
                elementary_envelope_catalog_payload=_CATALOG_PAYLOAD,
            )
        with pytest.raises(CanonicalReferenceError, match="omitted its graph evidence"):
            generate_case_tolerances(
                graph_material,
                None,
                None,
                elementary_envelope_catalog_payload=_CATALOG_PAYLOAD,
            )

        fake_assets = (
            EncodedToleranceArtifact(
                role="apply01_forward_tolerance", payload=b"f", input_sha256=()
            ),
            EncodedToleranceArtifact(
                role="apply01_backward_tolerance", payload=b"b", input_sha256=()
            ),
        )
        bad_apply = replace(training.applies[0], graph_evidence=replace(graph, execution=None))
        bad_training = replace(training, applies=(bad_apply,))
        monkeypatch.setattr(
            tolerance_generation_module, "_graph_tolerances", lambda *_: fake_assets
        )
        with pytest.raises(CanonicalReferenceError, match="golden graph execution"):
            tolerance_generation_module._optimizer_inputs(
                training_material, bad_training, _CATALOG_PAYLOAD
            )

    def should_refuse_apply_three_without_neuron_reset_after_transform(
        self, monkeypatch: MonkeyPatch
    ) -> None:
        # Given: one training apply numbered three but no neuron reset transaction
        material = materialize_case_inputs("1-adv", "bf16")
        training = execute_training_case(material)
        apply_three = replace(training.applies[0], apply_number=3)
        malformed = replace(training, applies=(apply_three,), neuron_reset=None)

        with pytest.raises(CanonicalReferenceError, match="chain omitted neuron reset"):
            tolerance_generation_module._after_neuron_reset(
                material,
                malformed,
                zero_optimizer_tolerance_inputs(material.definition.graph_configuration),
            )
        monkeypatch.setattr(
            tolerance_generation_module,
            "_after_neuron_reset",
            lambda _material, _training, inputs: inputs,
        )

        # When: the chained optimizer inputs reach apply three
        # Then: the missing reset transaction is refused
        with pytest.raises(CanonicalReferenceError, match="cannot start without neuron reset"):
            tolerance_generation_module._optimizer_inputs(material, malformed, _CATALOG_PAYLOAD)
