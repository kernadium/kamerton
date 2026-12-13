"""SCEN-001 1-adv raw-fixture and failure-certificate checks."""

import hashlib
import json
import math
from dataclasses import replace
from typing import Any, cast

import numpy as np
import pytest
import rfc8785

from kamerton_canonical.engine import parameter_specs
from kamerton_canonical.engine.inference import (
    CachedForwardRequest,
    ForwardNumericRequest,
    forward,
)
from kamerton_canonical.engine.training import BackwardRequest, backward
from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.runner.scenarios.adversarial_fixture import (
    CertifiedAdversarialFixture,
    ContentAddressedArtifact,
    build_certified_adversarial_fixture,
    validate_certified_adversarial_fixture,
)
from kamerton_canonical.tensorpack import TensorDType, TensorRecord, encode_tensorpack

_CONFIGURATION_SHA256 = "c" * 64
_SPARSE_PROJECTION_NONZERO_COUNT = 2
_COMPARISON_SITE_COUNT = 21

# Authored SCEN-001 1-adv certificate numerics for the pinned adversarial fixture,
# recorded from the canonical reference run without a tolerance field.
_EXPECTED_CERTIFICATE_NUMERICS = {
    "artifacts": {
        "input": {
            "byte_count": 1152,
            "sha256": "6cb76b07847bb4564886fb2e88f5a058ac0dadc71990ab5c2f8cf2e4007a7294",
        },
        "parameters": {
            "byte_count": 296064,
            "sha256": "0f61f075a4499834b2a2b5d618090acf9a49913873b7b107ccfe3df862466cfd",
        },
        "target": {
            "byte_count": 144,
            "sha256": "d6cba4ce5d0ed07145cdd0e3ddc3b43ae6b4dc590c92b81685f44fe3b589ebb8",
        },
    },
    "backward": {
        "all_values_finite": True,
        "backward_result_sha256": (
            "86a7a0d5ac3f8070198ff36c0d2be1539e5f99d9b4d8e1d9ae160b68d9e9d22e"
        ),
    },
    "elementary_function_route": "numpy_2_5_5_binary64_exp_log_branch_stable_v1",
    "forward": {
        "activation_record_sha256": (
            "abd77309d3fb5e7733a3b61be7a946b776f94c2106b47d63210b2f2ddd0376ca"
        ),
        "all_values_finite": True,
        "gate_projection_extreme_bfloat16_bits": {
            "negative": "c440",
            "positive": "4440",
        },
        "gate_projection_tensor_sha256": (
            "9f286b7478a1d6f2c759181540f26b9eba7accc1ab589621496997941e0677e5"
        ),
        "logits_row_index": 3,
        "logits_tensor_sha256": "d04090b62c7c2e88209b8ee3ba673ad11d33c8b1a8f966cfa980e25a1345b4fa",
        "rms_input_mean_square_binary64_bits": [
            "0000000000000000",
            "3e90000000000000",
            "3eb0000000000000",
            "3ed0000000000000",
        ],
        "rms_input_tensor_sha256": (
            "ea1f94601b3679140255853c4313c909b4e5a42a124dee5727aa296d0b1f7950"
        ),
    },
    "loss": {
        "divergence_class": "positive_infinity_minus_finite",
        "exceeds_applicable_bfloat16_gate": True,
        "naive_unshifted_selected_loss_class": "positive_infinity",
        "selected_class_index": 0,
        "selected_row_index": 3,
        "stable_batch_loss_binary32_bits": "445c428b",
        "stable_selected_row_loss_binary64_bits": "4098000000000000",
    },
    "numeric_mode": "bf16",
    "roster_id": "1-adv",
    "schema": "kamerton.scenario-hostile-failure-certificate/v1",
    "sigmoid": {
        "naive_ratio_positive_result_class": "not_a_number",
        "naive_reciprocal_negative_exponential_class": "positive_infinity",
        "negative_gate_bfloat16_bits": "c440",
        "positive_gate_bfloat16_bits": "4440",
        "stable_negative_result_binary64_bits": "0000000000000000",
        "stable_positive_result_binary64_bits": "3ff0000000000000",
    },
}


def _fixture() -> CertifiedAdversarialFixture:
    return build_certified_adversarial_fixture(
        configuration_sha256=_CONFIGURATION_SHA256,
    )


def _certificate_document(fixture: CertifiedAdversarialFixture) -> dict[str, object]:
    return cast(dict[str, object], json.loads(fixture.certificate_artifact.payload))


class WhenTheHostileRawFixtureIsBuilt:
    def should_pin_every_raw_and_certificate_byte_identity(self) -> None:
        # Given: the exact raw-only SCEN-001 adversarial construction
        fixture = _fixture()

        # When: all independently addressed artifacts are observed
        identities = tuple(
            (artifact.role, artifact.byte_count, artifact.sha256)
            for artifact in (
                fixture.input_artifact,
                fixture.parameter_artifact,
                fixture.target_artifact,
            )
        )

        # Then: TensorPack inputs and canonical certificate bytes match their immutable KATs
        assert identities == (
            (
                "input",
                1152,
                "6cb76b07847bb4564886fb2e88f5a058ac0dadc71990ab5c2f8cf2e4007a7294",
            ),
            (
                "parameters",
                296064,
                "0f61f075a4499834b2a2b5d618090acf9a49913873b7b107ccfe3df862466cfd",
            ),
            (
                "target",
                144,
                "d6cba4ce5d0ed07145cdd0e3ddc3b43ae6b4dc590c92b81685f44fe3b589ebb8",
            ),
        )

        certificate = _certificate_document(fixture)
        certificate.pop("comparison_site_tolerance_decision_id")
        assert certificate == _EXPECTED_CERTIFICATE_NUMERICS

    def should_materialize_the_exact_sparse_values_without_a_random_address(self) -> None:
        # Given: raw input, parameters, and integer targets decoded from authenticated bytes
        fixture = _fixture()

        # When: their sparse support and exact values are inspected
        nonzero_input = fixture.input_data[np.nonzero(fixture.input_data)]
        input_projection = fixture.parameters["input_projection.weight"]
        gate_weight = fixture.parameters["blocks.00000000.gate_projection.weight"]
        output_weight = fixture.parameters["output_projection.weight"]

        # Then: only literal dyadics, identities, scales, and exact extreme-producing weights exist
        assert tuple(float(value) for value in nonzero_input) == (2.0**-8, 2.0**-7, 2.0**-6)
        assert np.array_equal(input_projection, np.eye(64, dtype=np.float32))
        assert tuple(float(value) for value in gate_weight[:2, 0]) == (-107.5, 107.5)
        assert tuple(float(value) for value in output_weight[:2, 0]) == (-107.5, 107.5)
        assert np.count_nonzero(gate_weight) == _SPARSE_PROJECTION_NONZERO_COUNT
        assert np.count_nonzero(output_weight) == _SPARSE_PROJECTION_NONZERO_COUNT
        assert tuple(int(value) for value in fixture.target) == (0, 0, 0, 0)
        assert "output_projection.bias" not in fixture.parameters
        assert not fixture.input_data.flags.writeable
        assert not fixture.target.flags.writeable


class WhenTheHostileFixtureRunsThroughCanonicalBfloat16:
    def should_realize_exact_rms_gate_and_logit_adversaries(self) -> None:
        # Given: the authenticated raw fixture and mandatory bf16 execution route
        fixture = _fixture()

        # When: the graph executes and actual retained internals are inspected
        result = forward(
            fixture.definition.graph_configuration,
            fixture.definition.workload_configuration,
            fixture.parameters,
            fixture.input_data,
            CachedForwardRequest(
                "scen001-1-adv-test",
                fixture.configuration_sha256,
                ForwardNumericRequest(numeric_mode="bf16", capture_numeric_trace=True),
            ),
        )
        block = result.activation_record.blocks[0]
        rms_input = block.normalization.residual_stream.astype(np.float64)
        mean_squares = np.sum(rms_input * rms_input, axis=1, dtype=np.float64) / 64

        # Then: the exact epsilon ladder and both exact bf16 extremes occur inside the real graph
        assert tuple(float(value) for value in mean_squares) == (
            0.0,
            2.0**-22,
            2.0**-20,
            2.0**-18,
        )
        assert block.normalized[3, 0] == np.float32(7.15625)
        assert block.gate_projection[3, 0] == np.float32(-768.0)
        assert block.gate_projection[3, 1] == np.float32(768.0)
        assert result.output[3, 0] == np.float32(-768.0)
        assert result.output[3, 1] == np.float32(768.0)

    def should_keep_stable_forward_backward_and_fused_loss_finite(self) -> None:
        # Given: one fresh canonical forward result over the hostile raw tensors
        fixture = _fixture()
        result = forward(
            fixture.definition.graph_configuration,
            fixture.definition.workload_configuration,
            fixture.parameters,
            fixture.input_data,
            CachedForwardRequest(
                "scen001-1-adv-finite",
                fixture.configuration_sha256,
                ForwardNumericRequest(numeric_mode="bf16"),
            ),
        )

        # When: the fused selected loss and complete manual backward are evaluated
        backward_result = backward(
            fixture.definition.graph_configuration,
            fixture.definition.workload_configuration,
            fixture.parameters,
            result,
            BackwardRequest(fixture.target, fixture.configuration_sha256),
        )

        # Then: every required stable-form value is finite despite the deliberate extremes
        assert np.isfinite(result.output).all()
        assert math.isfinite(float(backward_result.loss))
        assert np.isfinite(backward_result.input_gradient).all()
        assert all(
            bool(np.isfinite(gradient).all())
            for gradient in backward_result.gradient_registry.entries.values()
        )
        assert tuple(backward_result.gradient_registry.entries) == tuple(
            spec.name for spec in parameter_specs(fixture.definition.graph_configuration)
        )


class WhenTheFailureCertificateIsInspected:
    def should_bind_actual_stable_and_naive_divergence_bits(self) -> None:
        # Given: a certificate derived from actual forward and backward tensors
        fixture = _fixture()

        # When: its closed canonical JSON evidence is decoded
        document = _certificate_document(fixture)
        forward_evidence = cast(dict[str, object], document["forward"])
        loss_evidence = cast(dict[str, object], document["loss"])
        sigmoid_evidence = cast(dict[str, object], document["sigmoid"])

        # Then: exact RMS, bf16-extreme, stable-loss, and naive-nonfinite outcomes are bound
        assert rfc8785.dumps(cast(Any, document)) == fixture.certificate_artifact.payload
        assert "canonical_numerics_identity" not in document
        assert forward_evidence["rms_input_mean_square_binary64_bits"] == [
            "0000000000000000",
            "3e90000000000000",
            "3eb0000000000000",
            "3ed0000000000000",
        ]
        assert forward_evidence["gate_projection_extreme_bfloat16_bits"] == {
            "negative": "c440",
            "positive": "4440",
        }
        assert loss_evidence["stable_selected_row_loss_binary64_bits"] == "4098000000000000"
        assert loss_evidence["stable_batch_loss_binary32_bits"] == "445c428b"
        assert loss_evidence["naive_unshifted_selected_loss_class"] == "positive_infinity"
        assert sigmoid_evidence["naive_ratio_positive_result_class"] == "not_a_number"
        assert sigmoid_evidence["stable_positive_result_binary64_bits"] == "3ff0000000000000"

    def should_bind_the_tolerance_identity_to_every_protected_comparison_site(self) -> None:
        # Given: one caller-supplied applicable tolerance identity
        fixture = _fixture()

        # When: the per-site certificate bindings are enumerated
        document = _certificate_document(fixture)
        bindings = cast(dict[str, object], document["comparison_site_tolerance_decision_id"])

        # Then: all forward, loss, input-gradient, and eleven parameter-gradient paths bind it
        assert len(bindings) == _COMPARISON_SITE_COUNT
        assert set(bindings.values()) == {"TOL-001"}
        assert "blocks.00000000.gate_projection" in bindings
        assert "logits" in bindings
        assert "loss" in bindings
        assert "input_projection.weight.gradient" in bindings
        assert "output_projection.weight.gradient" in bindings


class WhenHostileFixtureAuthenticationIsViolated:
    @pytest.mark.parametrize(
        "invalid_configuration",
        (
            pytest.param("", id="empty"),
            pytest.param("A" * 64, id="uppercase"),
            pytest.param("0" * 63, id="short"),
            pytest.param(None, id="non-string"),
        ),
    )
    def should_refuse_an_invalid_configuration_identity_before_building(
        self, invalid_configuration: object
    ) -> None:
        # Given: an execution configuration identity that is not exact lowercase SHA-256

        # When: hostile fixture certification is requested
        # Then: no raw or certificate artifact is emitted
        with pytest.raises(CanonicalReferenceError, match="configuration_sha256"):
            build_certified_adversarial_fixture(
                configuration_sha256=cast(str, invalid_configuration),
            )

    def should_refuse_a_semantically_forged_certificate_with_a_valid_new_digest(self) -> None:
        # Given: canonical JSON whose claimed stable finiteness was changed and re-authenticated
        fixture = _fixture()
        document = _certificate_document(fixture)
        backward_evidence = cast(dict[str, object], document["backward"])
        backward_evidence["all_values_finite"] = False
        payload = rfc8785.dumps(cast(Any, document))
        forged_artifact = ContentAddressedArtifact(
            role="failure_certificate",
            payload=payload,
            byte_count=len(payload),
            sha256=hashlib.sha256(payload).hexdigest(),
        )

        # When: the complete fixture is revalidated from actual execution
        # Then: a fresh digest cannot bless false certificate semantics
        with pytest.raises(CanonicalReferenceError, match="certificate bytes"):
            validate_certified_adversarial_fixture(
                replace(fixture, certificate_artifact=forged_artifact)
            )

    @pytest.mark.parametrize(
        "typed_role",
        (
            pytest.param("input", id="input"),
            pytest.param("parameters", id="parameters"),
            pytest.param("target", id="target"),
        ),
    )
    def should_refuse_forged_typed_values_when_raw_bytes_are_unchanged(
        self, typed_role: str
    ) -> None:
        # Given: one exposed typed value drifts while authenticated raw artifacts remain unchanged
        fixture = _fixture()
        changed_input = fixture.input_data.copy()
        changed_input[0, 0] = np.float32(1.0)
        changed_target = fixture.target.copy()
        changed_target[0] = np.uint32(1)
        changed_parameters = dict(fixture.parameters)
        changed_weight = changed_parameters["input_projection.weight"].copy()
        changed_weight[0, 0] = np.float32(2.0)
        changed_parameters["input_projection.weight"] = changed_weight
        replacements = {
            "input": replace(fixture, input_data=changed_input),
            "parameters": replace(fixture, parameters=changed_parameters),
            "target": replace(fixture, target=changed_target),
        }

        # When: typed values are checked against a fresh authenticated decode
        # Then: none can bypass the content-addressed source of truth
        with pytest.raises(CanonicalReferenceError, match="decoded tensors"):
            validate_certified_adversarial_fixture(replacements[typed_role])

    def should_refuse_valid_but_unpinned_raw_tensorpack_bytes(self) -> None:
        # Given: a structurally valid input TensorPack with one changed literal and a fresh digest
        fixture = _fixture()
        changed_input = fixture.input_data.copy()
        changed_input[1, 0] = np.float32(0.0)
        payload = encode_tensorpack(
            (
                TensorRecord(
                    name="input",
                    dtype=TensorDType.FP32,
                    shape=changed_input.shape,
                    payload=changed_input.astype("<f4", copy=False).tobytes(order="C"),
                ),
            )
        )
        changed_artifact = ContentAddressedArtifact(
            role="input",
            payload=payload,
            byte_count=len(payload),
            sha256=hashlib.sha256(payload).hexdigest(),
        )

        # When: the fixture is revalidated with the new content address
        # Then: exact SCEN fixture identity rejects semantic near-misses before graph evaluation
        with pytest.raises(CanonicalReferenceError, match="raw artifact bytes drifted"):
            validate_certified_adversarial_fixture(
                replace(fixture, input_artifact=changed_artifact)
            )

    @pytest.mark.parametrize(
        "invalid_role",
        (
            pytest.param("tensorpack", id="generic-tensorpack"),
            pytest.param("certificate", id="unversioned-certificate"),
        ),
    )
    def should_refuse_an_unsupported_media_neutral_artifact_role(self, invalid_role: str) -> None:
        # Given: authenticated bytes without one of the closed semantic roles
        payload = b""

        # When: the media-neutral content-addressed carrier is constructed
        # Then: an invented role cannot masquerade as a raw TensorPack or failure certificate
        with pytest.raises(CanonicalReferenceError, match="role is unsupported"):
            ContentAddressedArtifact(
                role=invalid_role,
                payload=payload,
                byte_count=0,
                sha256=hashlib.sha256(payload).hexdigest(),
            )
