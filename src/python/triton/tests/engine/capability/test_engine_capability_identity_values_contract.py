"""Given/When/Then contracts for capability identity, evidence-artifact and topology values.

Capability identities, canonical evidence artifacts, runtime-query bindings and topology fact
slots are immutable value objects that refuse every malformed field at construction. These
tests build real canonical RFC 8785 evidence and assert each refusal message exactly.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from typing import Any, cast

import pytest
import rfc8785

from kamerton_triton.engine.capability.capability_identity import (
    CapabilityDeviceIdentity,
    CapabilityEvidenceArtifact,
    CapabilityPredicateReference,
    CapabilitySnapshotError,
    RuntimeQueryBinding,
    TargetIdentity,
    bind_runtime_query,
)
from kamerton_triton.engine.capability.capability_probe import CapabilityRuntimeDeviceProperties
from kamerton_triton.engine.capability.capability_topology import (
    require_positive_u64,
)

_PRODUCER = "c" * 64
_OTHER_SHA256 = "d" * 64
# Simulated runtime answer: the ISA every synthetic identity in this module reports.
_SIMULATED_GPU_ISA = "gfx1151"
_MATERIAL: dict[str, object] = {"items": [10, 20], "name": _SIMULATED_GPU_ISA, "x/y": 3, "t~": 4}
_TARGET = TargetIdentity("torch_gcn_arch_name", _SIMULATED_GPU_ISA)
_DEVICE = CapabilityDeviceIdentity(
    "python_triton", "gpu_triton", "project_owned_triton", "hip_gpu0", _TARGET
)
_FORGED: Any = ("forged",)


def _artifact_parts(material: dict[str, object]) -> tuple[bytes, str]:
    body = {**material, "producer_identity_sha256": _PRODUCER}
    assessment = hashlib.sha256(rfc8785.dumps(cast(Any, body))).hexdigest()
    return rfc8785.dumps(cast(Any, {**body, "assessment_identity": assessment})), assessment


_CANONICAL, _ASSESSMENT = _artifact_parts(_MATERIAL)


def _artifact() -> CapabilityEvidenceArtifact:
    return CapabilityEvidenceArtifact(_CANONICAL, _ASSESSMENT, _PRODUCER)


def _query() -> RuntimeQueryBinding:
    return bind_runtime_query(_artifact(), "/items/1", _DEVICE)


class WhenAnEvidenceArtifactIsConstructed:
    @pytest.mark.parametrize(
        ("canonical", "assessment", "producer", "message"),
        (
            pytest.param(
                b"",
                _ASSESSMENT,
                _PRODUCER,
                "capability evidence must be nonempty exact bytes",
                id="empty",
            ),
            pytest.param(
                bytearray(_CANONICAL),
                _ASSESSMENT,
                _PRODUCER,
                "capability evidence must be nonempty exact bytes",
                id="bytearray",
            ),
            pytest.param(
                _CANONICAL,
                _ASSESSMENT.upper(),
                _PRODUCER,
                "assessment identity must be lowercase SHA-256",
                id="uppercase-assessment",
            ),
            pytest.param(
                b'{"a":1,"a":2}',
                _ASSESSMENT,
                _PRODUCER,
                "duplicate capability evidence field: a",
                id="duplicate-field",
            ),
            pytest.param(
                b'{"a":NaN}',
                _ASSESSMENT,
                _PRODUCER,
                "capability evidence contains non-finite JSON: NaN",
                id="non-finite",
            ),
            pytest.param(
                b'{"a": 1}',
                _ASSESSMENT,
                _PRODUCER,
                "capability evidence is not RFC 8785 canonical",
                id="whitespace",
            ),
            pytest.param(
                b"[1]",
                _ASSESSMENT,
                _PRODUCER,
                "capability evidence must be one JSON object",
                id="array",
            ),
            pytest.param(
                _CANONICAL,
                _OTHER_SHA256,
                _PRODUCER,
                "artifact assessment identity field mismatched",
                id="assessment-field",
            ),
            pytest.param(
                _CANONICAL,
                _ASSESSMENT,
                _OTHER_SHA256,
                "artifact producer identity field mismatched",
                id="producer-field",
            ),
        ),
    )
    def should_refuse_bytes_or_identities_that_do_not_authenticate(
        self, canonical: bytes, assessment: str, producer: str, message: str
    ) -> None:
        # Given: evidence bytes and identities that break one authentication rule
        arguments = (canonical, assessment, producer)

        # When: the artifact is constructed
        with pytest.raises(CapabilitySnapshotError) as refused:
            CapabilityEvidenceArtifact(*arguments)

        # Then: the broken rule is named exactly
        assert str(refused.value) == message


class WhenAnEvidencePointerIsResolved:
    @pytest.mark.parametrize(
        ("pointer", "expected"),
        (
            pytest.param("/items/1", 20, id="array-element"),
            pytest.param("/x~1y", 3, id="escaped-slash"),
            pytest.param("/t~0", 4, id="escaped-tilde"),
            pytest.param("", json.loads(_CANONICAL), id="whole-document"),
        ),
    )
    def should_return_exactly_the_addressed_value(self, pointer: str, expected: object) -> None:
        # Given: one authenticated canonical artifact
        artifact = _artifact()

        # When: an RFC 6901 pointer is resolved inside it
        observed = artifact.resolve_json_pointer(pointer)

        # Then: exactly the addressed JSON value is returned
        assert (type(observed), observed) == (type(expected), expected)

    @pytest.mark.parametrize(
        ("pointer", "message"),
        (
            pytest.param("/missing", "evidence JSON pointer does not resolve", id="missing-key"),
            pytest.param(
                "/items/01", "evidence JSON pointer array index is invalid", id="leading-zero"
            ),
            pytest.param("/items/-", "evidence JSON pointer array index is invalid", id="dash"),
            pytest.param("/items/2", "evidence JSON pointer does not resolve", id="past-end"),
            pytest.param(
                "/items/" + "1" * 5000,
                "evidence JSON pointer does not resolve",
                id="index-beyond-conversion",
            ),
            pytest.param("/name/x", "evidence JSON pointer traverses a scalar", id="scalar"),
            pytest.param("items", "evidence JSON pointer must be RFC 6901 syntax", id="relative"),
            pytest.param("/t~2", "evidence JSON pointer has an invalid escape", id="bad-escape"),
            pytest.param("/t~", "evidence JSON pointer has an invalid escape", id="open-escape"),
        ),
    )
    def should_refuse_a_pointer_that_does_not_address_one_value(
        self, pointer: str, message: str
    ) -> None:
        # Given: one authenticated canonical artifact
        artifact = _artifact()

        # When: a malformed or unresolvable pointer is resolved
        with pytest.raises(CapabilitySnapshotError) as refused:
            artifact.resolve_json_pointer(pointer)

        # Then: the refusal says why the pointer cannot address a value
        assert str(refused.value) == message


class WhenARuntimeQueryIsBound:
    def should_authenticate_the_exact_bound_value(self) -> None:
        # Given: an artifact and a binding of its second array element to one executed device
        artifact = _artifact()

        # When: the binding is created and its value authenticated
        binding = bind_runtime_query(artifact, "/items/1", _DEVICE)
        binding.authenticate_value(artifact, 20)

        # Then: the binding carries the artifact's exact identity and extent
        assert (
            binding.assessment_identity,
            binding.evidence_byte_count,
            binding.evidence_sha256,
        ) == (_ASSESSMENT, len(_CANONICAL), hashlib.sha256(_CANONICAL).hexdigest())

    @pytest.mark.parametrize(
        ("action", "message"),
        (
            pytest.param(
                lambda artifact: _query().authenticate_value(artifact, 20.0),
                "runtime query evidence value mismatched",
                id="float-for-integer",
            ),
            pytest.param(
                lambda artifact: _query().authenticate_value(artifact, 21),
                "runtime query evidence value mismatched",
                id="other-integer",
            ),
            pytest.param(
                lambda _artifact: _query().authenticate_artifact(_FORGED),
                "runtime query requires exact capability evidence",
                id="forged-artifact",
            ),
            pytest.param(
                lambda _artifact: _query().authenticate_artifact(
                    CapabilityEvidenceArtifact(*_other_artifact_arguments())
                ),
                "runtime query evidence identity mismatched",
                id="other-artifact",
            ),
            pytest.param(
                lambda _artifact: bind_runtime_query(_FORGED, "/items/1", _DEVICE),
                "runtime query requires exact capability evidence",
                id="bind-forged-artifact",
            ),
            pytest.param(
                lambda artifact: bind_runtime_query(artifact, "/items/1", _FORGED),
                "runtime query requires exact device identity",
                id="bind-forged-device",
            ),
            pytest.param(
                lambda _artifact: RuntimeQueryBinding(
                    _ASSESSMENT, 0, _OTHER_SHA256, "/items/1", _DEVICE
                ),
                "evidence byte count must be positive",
                id="zero-extent",
            ),
            pytest.param(
                lambda _artifact: RuntimeQueryBinding(
                    _ASSESSMENT, 5, _OTHER_SHA256, "/items/1", _FORGED
                ),
                "runtime query must bind an exact executed device identity",
                id="forged-executed-device",
            ),
        ),
    )
    def should_refuse_a_binding_that_does_not_match_its_evidence(
        self, action: Callable[[CapabilityEvidenceArtifact], object], message: str
    ) -> None:
        # Given: one authenticated artifact
        artifact = _artifact()

        # When: a binding is created or authenticated against mismatched inputs
        with pytest.raises(CapabilitySnapshotError) as refused:
            action(artifact)

        # Then: the mismatch is refused with its exact reason
        assert str(refused.value) == message


def _other_artifact_arguments() -> tuple[bytes, str, str]:
    canonical, assessment = _artifact_parts({"items": [10, 20, 30]})
    return canonical, assessment, _PRODUCER


class WhenIdentityValuesAreConstructed:
    @pytest.mark.parametrize(
        ("build", "message"),
        (
            pytest.param(
                lambda: TargetIdentity("", _SIMULATED_GPU_ISA),
                "target identity scheme must be a nonempty identity token",
                id="empty-scheme",
            ),
            pytest.param(
                lambda: TargetIdentity("torch_gcn_arch_name", "gfx 1151"),
                "target identity value must be a nonempty identity token",
                id="spaced-value",
            ),
            pytest.param(
                lambda: CapabilityDeviceIdentity(
                    "python_triton", "gpu_triton", "project_owned_triton", "hip_gpu0", _FORGED
                ),
                "target_identity must be an exact TargetIdentity",
                id="forged-target",
            ),
            pytest.param(
                lambda: CapabilityPredicateReference("predicate", cast(Any, 1)),
                "predicate_value must be boolean",
                id="integer-predicate",
            ),
        ),
    )
    def should_refuse_a_malformed_identity(self, build: Callable[[], object], message: str) -> None:
        # Given: one identity construction with a malformed field
        construction = build

        # When: it runs
        with pytest.raises(CapabilitySnapshotError) as refused:
            construction()

        # Then: the malformed field is named
        assert str(refused.value) == message

    @pytest.mark.parametrize(
        ("target", "compute_units", "message"),
        (
            pytest.param(
                "gfx 1151",
                20,
                "runtime target identity must be one nonempty token",
                id="spaced-target",
            ),
            pytest.param(
                "", 20, "runtime target identity must be one nonempty token", id="empty-target"
            ),
            pytest.param(
                _SIMULATED_GPU_ISA,
                0,
                "exposed capability runtime integers must be positive",
                id="zero-compute-units",
            ),
            pytest.param(
                _SIMULATED_GPU_ISA,
                True,
                "exposed capability runtime integers must be positive",
                id="boolean-compute-units",
            ),
        ),
    )
    def should_refuse_runtime_properties_outside_their_domain(
        self, target: str, compute_units: int, message: str
    ) -> None:
        # Given: runtime device properties with one malformed observation
        observation = (target, compute_units, 32, 65536, 2097152)

        # When: the properties are constructed
        with pytest.raises(RuntimeError) as refused:
            CapabilityRuntimeDeviceProperties(*observation)

        # Then: the target or integer rule is refused exactly
        assert str(refused.value) == message


class WhenPositiveUnsigned64TextIsAdmitted:
    @pytest.mark.parametrize(
        ("value", "message"),
        (
            pytest.param("0", "tile must be canonical positive-u64 text", id="zero"),
            pytest.param("01", "tile must be canonical positive-u64 text", id="leading-zero"),
            pytest.param("x1", "tile must be canonical positive-u64 text", id="letter"),
            pytest.param("١٢", "tile must be canonical positive-u64 text", id="non-ascii-digits"),
            pytest.param(12, "tile must be canonical positive-u64 text", id="integer"),
            pytest.param("18446744073709551616", "tile exceeds unsigned-64 range", id="overflow"),
        ),
    )
    def should_refuse_text_outside_the_protocol_grammar(self, value: object, message: str) -> None:
        # Given: a value that is not canonical positive unsigned-64 text
        candidate = value

        # When: it is admitted
        with pytest.raises(CapabilitySnapshotError) as refused:
            require_positive_u64(candidate, "tile")

        # Then: the refusal names the role and the broken rule
        assert str(refused.value) == message

    def should_admit_the_largest_unsigned_64_value(self) -> None:
        # Given: the largest unsigned-64 value as canonical text
        value = "18446744073709551615"

        # When: it is admitted
        admitted = require_positive_u64(value, "tile")

        # Then: the exact text is returned
        assert admitted == value
