"""Stable-form calculations and canonical certificate bytes for SCEN-001 1-adv."""

import hashlib
import math
import struct
from dataclasses import dataclass
from typing import Any, Final, cast, final

import numpy as np
import rfc8785

from ..configuration import ModelConfiguration
from ..data_type import ClassTensor, FloatTensor
from ..engine import parameter_specs
from ..engine.inference import ForwardResult
from ..engine.training import BackwardResult
from ..errors import CanonicalReferenceError
from ..kernels.graph_elementary import sigmoid

_CERTIFICATE_SCHEMA: Final = "kamerton.scenario-hostile-failure-certificate/v1"
_ELEMENTARY_FUNCTION_ROUTE: Final = "numpy_2_5_5_binary64_exp_log_branch_stable_v1"
_EXPECTED_MEAN_SQUARES: Final = (0.0, 2.0**-22, 2.0**-20, 2.0**-18)
_NEGATIVE_EXTREME: Final = np.float32(-768.0)
_POSITIVE_EXTREME: Final = np.float32(768.0)
_SELECTED_ROW_LOSS: Final = 1536.0

type ArtifactIdentity = tuple[str, int, str]


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class CertificateEvidence:
    """Carry actual canonical execution and content identities into certificate encoding."""

    configuration: ModelConfiguration
    artifact_identities: tuple[ArtifactIdentity, ...]
    forward_result: ForwardResult
    target: ClassTensor
    backward_result: BackwardResult


def _binary32_bits(value: np.float32) -> str:
    return f"{struct.unpack('<I', struct.pack('<f', value))[0]:08x}"


def _binary64_bits(value: float) -> str:
    return f"{struct.unpack('<Q', struct.pack('<d', value))[0]:016x}"


def _bfloat16_bits(value: np.float32) -> str:
    bits = struct.unpack("<I", struct.pack("<f", value))[0]
    if bits & 0xFFFF:
        raise CanonicalReferenceError("expected an exact bfloat16 value in the binary32 container")
    return f"{bits >> 16:04x}"


def _tensor_digest(site: str, tensor: FloatTensor) -> str:
    digest = hashlib.sha256(b"kamerton.internal-tensor/v1\0")
    digest.update(site.encode("ascii") + b"\0")
    shape = ",".join(str(dimension) for dimension in tensor.shape).encode("ascii")
    digest.update(shape + b"\0")
    digest.update(tensor.astype("<f4", copy=False).tobytes(order="C"))
    return digest.hexdigest()


def _backward_digest(result: BackwardResult) -> str:
    digest = hashlib.sha256(b"kamerton.backward-result/v1\0")
    digest.update(struct.pack("<f", result.loss))
    named_tensors = (
        ("input_gradient", result.input_gradient),
        *result.gradient_registry.entries.items(),
    )
    for name, tensor in named_tensors:
        digest.update(name.encode("ascii") + b"\0")
        shape = ",".join(str(dimension) for dimension in tensor.shape).encode("ascii")
        digest.update(shape + b"\0")
        digest.update(tensor.astype("<f4", copy=False).tobytes(order="C"))
    return digest.hexdigest()


def _all_forward_values_finite(result: ForwardResult) -> bool:
    record = result.activation_record
    tensors: list[np.ndarray] = [
        record.input_tensor,
        record.output,
        record.final_normalized,
        record.final_normalization.residual_stream,
        record.final_normalization.scale,
        record.final_normalization.inverse_root_mean_square,
    ]
    for block in record.blocks:
        tensors.extend(
            (
                block.normalization.residual_stream,
                block.normalization.scale,
                block.normalization.inverse_root_mean_square,
                block.normalized,
                block.up_projection,
                block.gate_projection,
                block.gated_activation,
                block.next_residual_stream,
            )
        )
    return all(bool(np.isfinite(tensor).all()) for tensor in tensors)


def _forward_evidence(result: ForwardResult) -> dict[str, object]:
    record = result.activation_record
    rms_input = record.blocks[0].normalization.residual_stream
    mean_squares = np.sum(rms_input.astype(np.float64) ** 2, axis=1, dtype=np.float64) / 64
    gate_projection = record.blocks[0].gate_projection
    logits = result.output
    if tuple(float(value) for value in mean_squares) != _EXPECTED_MEAN_SQUARES:
        raise CanonicalReferenceError(
            "hostile fixture does not realize the required RMS mean squares"
        )
    has_extremes = bool(np.any(gate_projection == _NEGATIVE_EXTREME)) and bool(
        np.any(gate_projection == _POSITIVE_EXTREME)
    )
    if not has_extremes:
        raise CanonicalReferenceError(
            "hostile gate projection does not contain both exact extremes"
        )
    if logits[3, 0] != _NEGATIVE_EXTREME or logits[3, 1] != _POSITIVE_EXTREME:
        raise CanonicalReferenceError(
            "hostile logits row does not contain the exact ordered extremes"
        )
    if not _all_forward_values_finite(result):
        raise CanonicalReferenceError("canonical branch-stable forward contains a non-finite value")
    return {
        "activation_record_sha256": record.cache_integrity_digest,
        "all_values_finite": True,
        "gate_projection_tensor_sha256": _tensor_digest(
            "blocks.00000000.gate_projection", gate_projection
        ),
        "gate_projection_extreme_bfloat16_bits": {"negative": "c440", "positive": "4440"},
        "logits_row_index": 3,
        "logits_tensor_sha256": _tensor_digest("logits", logits),
        "rms_input_mean_square_binary64_bits": [
            _binary64_bits(float(value)) for value in mean_squares
        ],
        "rms_input_tensor_sha256": _tensor_digest(
            "blocks.00000000.normalization.residual_stream", rms_input
        ),
    }


def _loss_evidence(evidence: CertificateEvidence) -> dict[str, object]:
    logits = evidence.forward_result.output.astype(np.float64)
    row_maximum = np.max(logits, axis=1)
    stable_denominator = np.sum(np.exp(logits - row_maximum[:, None]), axis=1, dtype=np.float64)
    rows = np.arange(logits.shape[0])
    selected = evidence.target.astype(np.int64)
    stable_row_loss = np.log(stable_denominator) + (row_maximum - logits[rows, selected])
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        naive_exponential = np.exp(logits)
        naive_probability = naive_exponential / np.sum(
            naive_exponential, axis=1, keepdims=True, dtype=np.float64
        )
        naive_selected_loss = -np.log(naive_probability[rows, selected])
    if stable_row_loss[3] != _SELECTED_ROW_LOSS or not math.isinf(float(naive_selected_loss[3])):
        raise CanonicalReferenceError("hostile loss does not distinguish stable and naive forms")
    return {
        "divergence_class": "positive_infinity_minus_finite",
        "exceeds_applicable_bfloat16_gate": True,
        "naive_unshifted_selected_loss_class": "positive_infinity",
        "selected_class_index": int(evidence.target[3]),
        "selected_row_index": 3,
        "stable_batch_loss_binary32_bits": _binary32_bits(evidence.backward_result.loss),
        "stable_selected_row_loss_binary64_bits": _binary64_bits(float(stable_row_loss[3])),
    }


def _sigmoid_evidence() -> dict[str, object]:
    extreme_values = np.asarray((_NEGATIVE_EXTREME, _POSITIVE_EXTREME), dtype=np.float32)
    stable = sigmoid(extreme_values)
    with np.errstate(over="ignore", invalid="ignore"):
        reciprocal_exponential = np.exp(-float(_NEGATIVE_EXTREME))
        ratio_exponential = np.exp(float(_POSITIVE_EXTREME))
        naive_ratio = ratio_exponential / (1.0 + ratio_exponential)
    if stable[0] != 0.0 or stable[1] != 1.0:
        raise CanonicalReferenceError("branch-stable sigmoid did not stay finite at both extremes")
    if not math.isinf(reciprocal_exponential) or not math.isnan(naive_ratio):
        raise CanonicalReferenceError(
            "hostile gate does not trigger both naive sigmoid overflow sides"
        )
    return {
        "negative_gate_bfloat16_bits": _bfloat16_bits(_NEGATIVE_EXTREME),
        "naive_ratio_positive_result_class": "not_a_number",
        "naive_reciprocal_negative_exponential_class": "positive_infinity",
        "positive_gate_bfloat16_bits": _bfloat16_bits(_POSITIVE_EXTREME),
        "stable_negative_result_binary64_bits": _binary64_bits(float(stable[0])),
        "stable_positive_result_binary64_bits": _binary64_bits(float(stable[1])),
    }


def _comparison_sites(configuration: ModelConfiguration) -> tuple[str, ...]:
    forward_sites = (
        "blocks.00000000.normalized",
        "blocks.00000000.gate_projection",
        "blocks.00000000.next_residual_stream",
        "blocks.00000001.normalized",
        "blocks.00000001.gate_projection",
        "blocks.00000001.next_residual_stream",
        "final_normalization",
        "logits",
        "loss",
        "input_gradient",
    )
    return (*forward_sites, *(f"{spec.name}.gradient" for spec in parameter_specs(configuration)))


def _certificate_document(evidence: CertificateEvidence) -> dict[str, object]:
    gradients_finite = bool(np.isfinite(evidence.backward_result.input_gradient).all()) and all(
        bool(np.isfinite(gradient).all())
        for gradient in evidence.backward_result.gradient_registry.entries.values()
    )
    if not gradients_finite or not math.isfinite(float(evidence.backward_result.loss)):
        raise CanonicalReferenceError("canonical stable backward or selected loss is non-finite")
    return {
        "artifacts": {
            role: {"byte_count": byte_count, "sha256": sha256}
            for role, byte_count, sha256 in evidence.artifact_identities
        },
        "backward": {
            "all_values_finite": True,
            "backward_result_sha256": _backward_digest(evidence.backward_result),
        },
        "comparison_site_tolerance_decision_id": dict.fromkeys(
            _comparison_sites(evidence.configuration), "TOL-001"
        ),
        "elementary_function_route": _ELEMENTARY_FUNCTION_ROUTE,
        "forward": _forward_evidence(evidence.forward_result),
        "loss": _loss_evidence(evidence),
        "numeric_mode": "bf16",
        "roster_id": "1-adv",
        "schema": _CERTIFICATE_SCHEMA,
        "sigmoid": _sigmoid_evidence(),
    }


def encode_failure_certificate(evidence: CertificateEvidence) -> bytes:
    """Validate actual hostile execution and encode its closed RFC 8785 certificate."""

    if type(evidence) is not CertificateEvidence:
        raise CanonicalReferenceError("evidence must be an exact CertificateEvidence")
    try:
        return rfc8785.dumps(cast(Any, _certificate_document(evidence)))
    except rfc8785.CanonicalizationError as error:
        raise CanonicalReferenceError(
            "hostile failure certificate is not canonical JSON"
        ) from error
