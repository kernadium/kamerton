"""Refusal edges for the authenticated SCEN-001 hostile fixture."""

import hashlib
import math
from dataclasses import replace
from typing import cast

import numpy as np
import pytest
import rfc8785

from kamerton_canonical.diagnostics import adversarial_certificate as certificate_module
from kamerton_canonical.diagnostics.adversarial_certificate import CertificateEvidence
from kamerton_canonical.engine.inference import (
    CachedForwardRequest,
    ForwardNumericRequest,
    ForwardResult,
    forward,
)
from kamerton_canonical.engine.training import BackwardRequest, backward
from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.runner.scenarios import adversarial_fixture as fixture_module
from kamerton_canonical.runner.scenarios.adversarial_fixture import (
    CertifiedAdversarialFixture,
    ContentAddressedArtifact,
    build_certified_adversarial_fixture,
    validate_certified_adversarial_fixture,
)
from kamerton_canonical.runner.scenarios.scenario_generation import ScenarioDefinition
from kamerton_canonical.tensorpack import TensorDType, TensorRecord, encode_tensorpack

_CONFIGURATION_SHA256 = "c" * 64


def _fixture() -> CertifiedAdversarialFixture:
    return build_certified_adversarial_fixture(
        configuration_sha256=_CONFIGURATION_SHA256,
    )


def _evidence() -> CertificateEvidence:
    fixture = _fixture()
    result = forward(
        fixture.definition.graph_configuration,
        fixture.definition.workload_configuration,
        fixture.parameters,
        fixture.input_data,
        CachedForwardRequest(
            "adversarial-edge",
            fixture.configuration_sha256,
            ForwardNumericRequest("bf16", True),
        ),
    )
    backward_result = backward(
        fixture.definition.graph_configuration,
        fixture.definition.workload_configuration,
        fixture.parameters,
        result,
        BackwardRequest(fixture.target, fixture.configuration_sha256),
    )
    artifacts = (fixture.input_artifact, fixture.parameter_artifact, fixture.target_artifact)
    return CertificateEvidence(
        configuration=fixture.definition.graph_configuration,
        artifact_identities=tuple(
            (artifact.role, artifact.byte_count, artifact.sha256) for artifact in artifacts
        ),
        forward_result=result,
        target=fixture.target,
        backward_result=backward_result,
    )


def _changed_forward(result: ForwardResult, mutation: str) -> ForwardResult:
    record = result.activation_record
    first = record.blocks[0]
    if mutation == "mean-square":
        normalization = replace(
            first.normalization,
            residual_stream=np.zeros_like(first.normalization.residual_stream),
        )
        first = replace(first, normalization=normalization)
        record = replace(record, blocks=(first, *record.blocks[1:]))
    elif mutation == "gate-extremes":
        first = replace(first, gate_projection=np.zeros_like(first.gate_projection))
        record = replace(record, blocks=(first, *record.blocks[1:]))
    elif mutation == "logits":
        return replace(result, output=np.zeros_like(result.output))
    else:
        nonfinite = record.final_normalized.copy()
        nonfinite[0, 0] = np.float32(np.inf)
        record = replace(record, final_normalized=nonfinite)
    return replace(result, activation_record=record)


class WhenAContentAddressedArtifactEnvelopeDrifts:
    @pytest.mark.parametrize(
        "mutation",
        (
            pytest.param("payload", id="mutable-payload"),
            pytest.param("byte-count", id="byte-count"),
            pytest.param("digest", id="digest"),
        ),
    )
    def should_refuse_before_fixture_use(self, mutation: str) -> None:
        # Given: one supported role with one content-address invariant changed
        payload: bytes = b"x"
        byte_count = 1
        digest = hashlib.sha256(payload).hexdigest()
        if mutation == "payload":
            payload = cast(bytes, bytearray(payload))
        elif mutation == "byte-count":
            byte_count = 2
        else:
            digest = "0" * 64

        # When: the content-addressed carrier is constructed
        # Then: it rejects the changed envelope before fixture use
        with pytest.raises(CanonicalReferenceError):
            ContentAddressedArtifact(
                role="input", payload=payload, byte_count=byte_count, sha256=digest
            )


class WhenCertificateEvidenceDrifts:
    @pytest.mark.parametrize(
        "mutation",
        (
            pytest.param("mean-square", id="mean-square"),
            pytest.param("gate-extremes", id="gate-extremes"),
            pytest.param("logits", id="ordered-logits"),
            pytest.param("forward-finite", id="forward-finite"),
            pytest.param("loss", id="stable-loss"),
            pytest.param("backward-finite", id="backward-finite"),
        ),
    )
    def should_refuse_the_changed_numerical_witness(self, mutation: str) -> None:
        # Given: actual hostile evidence with one numerical witness changed
        evidence = _evidence()

        # When: the certificate witness is recomputed
        # Then: the numerical drift is rejected before encoding
        with pytest.raises(CanonicalReferenceError):
            if mutation in {"mean-square", "gate-extremes", "logits", "forward-finite"}:
                changed = _changed_forward(evidence.forward_result, mutation)
                certificate_module._forward_evidence(changed)
            elif mutation == "loss":
                target = evidence.target.copy()
                target[3] = np.uint32(1)
                certificate_module._loss_evidence(replace(evidence, target=target))
            else:
                gradient = evidence.backward_result.input_gradient.copy()
                gradient[0, 0] = np.float32(np.inf)
                changed_backward = replace(evidence.backward_result, input_gradient=gradient)
                certificate_module._certificate_document(
                    replace(evidence, backward_result=changed_backward)
                )


class WhenSigmoidCertificateAssumptionsDrift:
    @pytest.mark.parametrize(
        "mutation",
        (
            pytest.param("stable", id="stable-route"),
            pytest.param("naive", id="naive-discriminator"),
        ),
    )
    def should_refuse_a_non_discriminating_extreme(
        self, mutation: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: one certificate-side sigmoid assumption changed
        if mutation == "stable":
            monkeypatch.setattr(certificate_module, "sigmoid", lambda _values: np.array([0.5, 1.0]))
        else:
            monkeypatch.setattr(math, "isinf", lambda _value: False)

        # When: the hostile sigmoid witness is reconstructed
        # Then: the certificate rejects a non-discriminating extreme
        with pytest.raises(CanonicalReferenceError):
            certificate_module._sigmoid_evidence()


class WhenCertificateEncodingCannotCanonicalize:
    @pytest.mark.parametrize(
        "mutation",
        (
            pytest.param("wrong-type", id="wrong-evidence-type"),
            pytest.param("canonicalization", id="canonicalization-error"),
            pytest.param("bf16", id="inexact-bfloat16"),
        ),
    )
    def should_refuse_without_emitting_bytes(
        self, mutation: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: invalid evidence, a failing canonicalizer, or an inexact bf16 carrier
        evidence = _evidence()
        if mutation == "canonicalization":

            def fail_canonicalization(_document: object) -> bytes:
                raise rfc8785.CanonicalizationError("injected")

            monkeypatch.setattr(rfc8785, "dumps", fail_canonicalization)

        # When: canonical certificate bytes are requested
        # Then: no malformed certificate bytes are emitted
        with pytest.raises(CanonicalReferenceError):
            if mutation == "wrong-type":
                certificate_module.encode_failure_certificate(cast(CertificateEvidence, object()))
            elif mutation == "canonicalization":
                certificate_module.encode_failure_certificate(evidence)
            else:
                certificate_module._bfloat16_bits(np.float32(1.1))


class WhenCertifiedFixtureValidationDrifts:
    @pytest.mark.parametrize(
        "mutation",
        (
            pytest.param("wrong-type", id="wrong-fixture-type"),
            pytest.param("certificate-identity", id="certificate-identity"),
            pytest.param("definition", id="definition"),
        ),
    )
    def should_refuse_the_changed_fixture_binding(self, mutation: str) -> None:
        # Given: one certified fixture with one post-build binding changed
        fixture = _fixture()
        if mutation == "wrong-type":
            fixture = cast(CertifiedAdversarialFixture, object())
        elif mutation == "certificate-identity":
            object.__setattr__(fixture.certificate_artifact, "sha256", "0" * 64)
        else:
            fixture = replace(fixture, definition=cast(ScenarioDefinition, object()))

        # When: the fixture is independently rebuilt and compared
        # Then: the changed binding is rejected
        with pytest.raises(CanonicalReferenceError):
            validate_certified_adversarial_fixture(fixture)


class WhenRawFixtureTensorPackShapeDrifts:
    def should_refuse_before_canonical_execution(self) -> None:
        # Given: authenticated input bytes with the wrong semantic tensor name
        fixture = _fixture()
        payload = encode_tensorpack(
            (
                TensorRecord(
                    name="other",
                    dtype=TensorDType.FP32,
                    shape=fixture.input_data.shape,
                    payload=fixture.input_data.astype("<f4", copy=False).tobytes(order="C"),
                ),
            )
        )
        input_artifact = fixture_module._artifact("input", payload)

        # When: raw fixture records are decoded against the hostile contract
        # Then: graph execution never receives the mismatched record
        with pytest.raises(CanonicalReferenceError, match="TensorPack contract mismatch"):
            fixture_module._decode_raw_fixture(
                fixture.definition.graph_configuration,
                input_artifact,
                fixture.parameter_artifact,
                fixture.target_artifact,
            )


class WhenCertifiedFixtureBindingsRemainExact:
    def should_complete_independent_revalidation(self) -> None:
        # Given: one freshly certified hostile fixture
        fixture = _fixture()
        # When: every raw and derived binding is independently reconstructed
        validate_certified_adversarial_fixture(fixture)
        # Then: successful completion is the closed validation result
        assert fixture.certificate_artifact.byte_count > 0
