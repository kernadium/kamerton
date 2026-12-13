"""Generate the bounded scalar-conversion KAT as one authenticated CAS object."""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, cast, final

import numpy as np
import rfc8785

from ...data_type import bfloat16_bits_from_float64, store_float_tensor
from ...errors import CanonicalReferenceError
from ..artifacts.content_store import ContentAddressedBundle, object_path_for_sha256
from ..protocol.artifact_identity import ArtifactReference, GenerationIdentity
from .suite_artifact_writer import JSON_MEDIA_TYPE, SuiteObjectWriter
from .suite_authority import (
    GenerationProducer,
    build_generation_identity,
    generation_identity_payload,
)

CONVERSION_KAT_CONTRACT: Final = "kamerton:scalar_conversion_kat:1.0"
CONVERSION_KAT_SCHEMA: Final = "kamerton.scalar-conversion-kat/v1"
CONVERSION_KAT_ASSET_ID: Final = "scalar_conversion_direct_rne_v1"
CONVERSION_KAT_GENERATOR_ID: Final = "canonical_scalar_conversion_kat_generator_v1"
BF16_ROUTE_ID: Final = "fp64_to_bf16_direct_rne_v1"
FP32_ROUTE_ID: Final = "fp64_to_fp32_direct_rne_v1"

_ROUNDING: Final = "round_to_nearest_ties_to_even"
_BF16_WIDTH: Final = 4
_FP32_WIDTH: Final = 8
_FP64_WIDTH: Final = 16


@final
@dataclass(frozen=True, slots=True)
class _VectorSpec:
    case_id: str
    source_bits: int


_FP32_VECTOR_SPECS: Final = (
    _VectorSpec("positive_zero", 0x0000000000000000),
    _VectorSpec("negative_zero", 0x8000000000000000),
    _VectorSpec("below_even_midpoint", 0x3FF000000FFFFFFF),
    _VectorSpec("even_midpoint", 0x3FF0000010000000),
    _VectorSpec("above_even_midpoint", 0x3FF0000010000001),
    _VectorSpec("odd_lower_midpoint", 0x3FF0000030000000),
    _VectorSpec("negative_even_midpoint", 0xBFF0000010000000),
    _VectorSpec("zero_subnormal_midpoint", 0x3690000000000000),
    _VectorSpec("above_zero_subnormal_midpoint", 0x3690000000000001),
    _VectorSpec("below_subnormal_normal_midpoint", 0x380FFFFFDFFFFFFF),
    _VectorSpec("subnormal_normal_midpoint", 0x380FFFFFE0000000),
    _VectorSpec("above_subnormal_normal_midpoint", 0x380FFFFFE0000001),
    _VectorSpec("normal_carry", 0x3FFFFFFFFFFFFFFF),
    _VectorSpec("below_finite_overflow_midpoint", 0x47EFFFFFEFFFFFFF),
    _VectorSpec("finite_overflow_midpoint", 0x47EFFFFFF0000000),
)

_BF16_VECTOR_SPECS: Final = (
    _VectorSpec("positive_zero", 0x0000000000000000),
    _VectorSpec("negative_zero", 0x8000000000000000),
    _VectorSpec("below_even_midpoint", 0x3FF00FFFFFFFFFFF),
    _VectorSpec("even_midpoint", 0x3FF0100000000000),
    _VectorSpec("above_even_midpoint", 0x3FF0100000000001),
    _VectorSpec("odd_lower_midpoint", 0x3FF0300000000000),
    _VectorSpec("negative_even_midpoint", 0xBFF0100000000000),
    _VectorSpec("zero_subnormal_midpoint", 0x3790000000000000),
    _VectorSpec("above_zero_subnormal_midpoint", 0x3790000000000001),
    _VectorSpec("below_subnormal_normal_midpoint", 0x380FDFFFFFFFFFFF),
    _VectorSpec("subnormal_normal_midpoint", 0x380FE00000000000),
    _VectorSpec("above_subnormal_normal_midpoint", 0x380FE00000000001),
    _VectorSpec("normal_carry", 0x3FFFFFFFFFFFFFFF),
    _VectorSpec("finite_overflow_midpoint", 0x47EFF00000000000),
)

_BF16_NEGATIVE_SPECS: Final = (
    _VectorSpec("above_even_midpoint_erased_by_fp32", 0x3FF0100008000000),
    _VectorSpec("below_odd_midpoint_erased_by_fp32", 0x3FF02FFFF8000000),
    _VectorSpec("above_zero_subnormal_midpoint_erased_by_fp32", 0x3790000800000000),
)


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class GeneratedConversionKat:
    """Carry one independently generated conversion-KAT object image."""

    generation_identity: GenerationIdentity
    bundle: ContentAddressedBundle
    asset_reference: ArtifactReference
    emission_order: tuple[str, ...]

    def snapshot(self) -> dict[str, bytes]:
        """Return one isolated exact image for replay, checking, or publication."""

        return self.bundle.snapshot()


def _binary64_from_bits(bits: int) -> float:
    return cast(float, struct.unpack("<d", struct.pack("<Q", bits))[0])


def _fixed_width_bits(bits: int, width: int) -> str:
    encoded = f"{bits:0{width}x}"
    if len(encoded) != width:
        raise CanonicalReferenceError("conversion KAT bits exceed their fixed-width field")
    return encoded


def _store_fp32(value: float) -> np.float32:
    source = np.asarray([value], dtype=np.float64)
    with np.errstate(over="ignore"):
        stored = store_float_tensor(source, "fp32")
    return np.float32(stored[0])


def _fp32_bits(value: float) -> int:
    stored = _store_fp32(value)
    return cast(int, struct.unpack("<I", struct.pack("<f", stored))[0])


def _vector_document(specification: _VectorSpec, destination_dtype: str) -> dict[str, object]:
    value = _binary64_from_bits(specification.source_bits)
    if destination_dtype == "bf16":
        expected_bits = bfloat16_bits_from_float64(value)
        width = _BF16_WIDTH
    elif destination_dtype == "fp32":
        expected_bits = _fp32_bits(value)
        width = _FP32_WIDTH
    else:
        raise CanonicalReferenceError("conversion KAT destination dtype is not admitted")
    return {
        "case_id": specification.case_id,
        "expected_destination_bits": _fixed_width_bits(expected_bits, width),
        "source_bits": _fixed_width_bits(specification.source_bits, _FP64_WIDTH),
    }


def _route_document(
    route_id: str,
    destination_dtype: str,
    specifications: tuple[_VectorSpec, ...],
) -> dict[str, object]:
    return {
        "destination_dtype": destination_dtype,
        "intermediate_dtypes": [],
        "rounding": _ROUNDING,
        "route_id": route_id,
        "source_dtype": "fp64",
        "vectors": [
            _vector_document(specification, destination_dtype) for specification in specifications
        ],
    }


def _negative_witness_document(specification: _VectorSpec) -> dict[str, object]:
    value = _binary64_from_bits(specification.source_bits)
    direct_bits = bfloat16_bits_from_float64(value)
    via_fp32_bits = bfloat16_bits_from_float64(float(_store_fp32(value)))
    if direct_bits == via_fp32_bits:
        raise CanonicalReferenceError("bf16 negative witness does not distinguish direct rounding")
    return {
        "case_id": specification.case_id,
        "comparison_path": ["fp64", "fp32", "bf16"],
        "direct_destination_bits": _fixed_width_bits(direct_bits, _BF16_WIDTH),
        "outputs_differ": direct_bits != via_fp32_bits,
        "source_bits": _fixed_width_bits(specification.source_bits, _FP64_WIDTH),
        "via_fp32_destination_bits": _fixed_width_bits(via_fp32_bits, _BF16_WIDTH),
    }


def _generation_document(identity: GenerationIdentity) -> dict[str, object]:
    try:
        document = cast(object, json.loads(generation_identity_payload(identity)))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise CanonicalReferenceError("generation identity payload is not strict JSON") from error
    if type(document) is not dict:
        raise CanonicalReferenceError("generation identity payload is not one JSON object")
    return cast(dict[str, object], document)


def _encode_asset(identity: GenerationIdentity) -> bytes:
    routes = {
        BF16_ROUTE_ID: _route_document(BF16_ROUTE_ID, "bf16", _BF16_VECTOR_SPECS),
        FP32_ROUTE_ID: _route_document(FP32_ROUTE_ID, "fp32", _FP32_VECTOR_SPECS),
    }
    if frozenset(routes) != frozenset((BF16_ROUTE_ID, FP32_ROUTE_ID)) or any(
        route["route_id"] != route_id for route_id, route in routes.items()
    ):
        raise CanonicalReferenceError("conversion KAT route keys are not the exact admitted set")
    document = {
        "asset_id": CONVERSION_KAT_ASSET_ID,
        "contract_id": CONVERSION_KAT_CONTRACT,
        "generation_identity": _generation_document(identity),
        "golden_status": "v1",
        "negative_witnesses": {
            BF16_ROUTE_ID: [
                _negative_witness_document(specification) for specification in _BF16_NEGATIVE_SPECS
            ]
        },
        "routes": routes,
        "schema": CONVERSION_KAT_SCHEMA,
    }
    try:
        return rfc8785.dumps(cast(Any, document))
    except rfc8785.CanonicalizationError as error:
        raise CanonicalReferenceError("conversion KAT cannot be canonicalized") from error


def generate_scalar_conversion_kat(
    *,
    source_root: Path,
    reference_revision: str | None,
    runtime_attestation_payload: bytes,
) -> GeneratedConversionKat:
    """Generate the sole provisional scalar-conversion KAT object in memory."""

    identity = build_generation_identity(
        source_root=source_root,
        reference_revision=reference_revision,
        runtime_attestation_payload=runtime_attestation_payload,
        producer=GenerationProducer(
            generator_id=CONVERSION_KAT_GENERATOR_ID,
            executing_source_root=Path(__file__).resolve().parents[5],
        ),
    )
    writer = SuiteObjectWriter(identity)
    asset_reference = writer.add(
        _encode_asset(identity),
        role="scalar_conversion_kat",
        contract_id=CONVERSION_KAT_CONTRACT,
        media_type=JSON_MEDIA_TYPE,
    )
    emission_order = writer.emission_order()
    if (
        asset_reference.path != object_path_for_sha256(asset_reference.sha256)
        or emission_order != (asset_reference.path,)
        or writer.references() != (asset_reference,)
    ):
        raise CanonicalReferenceError("conversion KAT object image is not an exact one-object CAS")
    return GeneratedConversionKat(
        generation_identity=identity,
        bundle=writer.bundle,
        asset_reference=asset_reference,
        emission_order=emission_order,
    )


def verify_conversion_kat_replay(
    first: GeneratedConversionKat,
    second: GeneratedConversionKat,
) -> None:
    """Require two independently generated conversion-KAT images to match exactly."""

    if type(first) is not GeneratedConversionKat or type(second) is not GeneratedConversionKat:
        raise CanonicalReferenceError("replay requires two exact generated conversion KATs")
    if (
        first.snapshot() != second.snapshot()
        or first.emission_order != second.emission_order
        or first.asset_reference != second.asset_reference
    ):
        raise CanonicalReferenceError("conversion KAT scratch generation is not byte-clean")


__all__ = [
    "BF16_ROUTE_ID",
    "CONVERSION_KAT_ASSET_ID",
    "CONVERSION_KAT_CONTRACT",
    "CONVERSION_KAT_GENERATOR_ID",
    "CONVERSION_KAT_SCHEMA",
    "FP32_ROUTE_ID",
    "GeneratedConversionKat",
    "generate_scalar_conversion_kat",
    "verify_conversion_kat_replay",
]
