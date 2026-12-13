"""Behavior tests for closed dtype identity and direct scalar conversion."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import cast

import pytest

from kamerton_triton.data_type import (
    ElementDataType,
    convert_scalar,
)
from tests.architecture.test_canonical_call_closure import _traced

_FINAL_ROOT = Path(__file__).resolve().parents[5]
_KAT_PATH = _FINAL_ROOT / "spec/assets/conversion-kat/scalar-conversion-kat.v1.json"


def _mapping(value: object) -> Mapping[str, object]:
    assert isinstance(value, dict)
    return cast("Mapping[str, object]", value)


def _sequence(value: object) -> Sequence[object]:
    assert isinstance(value, list)
    return cast("Sequence[object]", value)


class WhenElementDataTypeIdentifiersAreResolved:
    def should_preserve_identity_and_width_when_each_semantic_type_is_admitted(self) -> None:
        # Given: every closed numerical dtype identifier and byte width
        identities = (
            ("fp32", 4),
            ("fp64", 8),
            ("fp16", 2),
            ("bf16", 2),
            ("uint8", 1),
            ("int8", 1),
            ("uint32", 4),
            ("uint64", 8),
        )

        # When: each semantic identity is resolved without a wire format
        observed = tuple(
            ElementDataType.from_identifier(identifier) for identifier, _ in identities
        )

        # Then: identifier and numerical storage width are preserved and unknown names fail
        assert tuple(data_type.identifier for data_type in observed) == tuple(
            identifier for identifier, _ in identities
        )
        assert tuple(data_type.byte_count for data_type in observed) == tuple(
            byte_count for _, byte_count in identities
        )
        with pytest.raises(ValueError, match="unknown"):
            ElementDataType.from_identifier("float32")


class WhenTheRetainedScalarConversionKatIsExecuted:
    def should_match_every_direct_route_when_binary64_bits_are_supplied(self) -> None:
        # Given: the retained scalar-conversion vectors and direct route implementations
        document = _mapping(json.loads(_KAT_PATH.read_bytes()))
        assert document["contract_id"] == "kamerton:scalar_conversion_kat:1.0"
        routes = _mapping(document["routes"])
        route_destinations = {
            "fp64_to_fp32_direct_rne_v1": ElementDataType.FP32,
            "fp64_to_bf16_direct_rne_v1": ElementDataType.BF16,
        }

        # When: every retained source bit pattern is converted by its named route
        # Then: each direct result exactly matches its expected destination bits
        for route_identifier, destination_dtype in route_destinations.items():
            route = _mapping(routes[route_identifier])
            for raw_vector in _sequence(route["vectors"]):
                vector = _mapping(raw_vector)
                source = int(cast("str", vector["source_bits"]), 16)
                expected = int(cast("str", vector["expected_destination_bits"]), 16)
                assert convert_scalar(source, destination_dtype) == expected

    def should_avoid_double_rounding_when_negative_witnesses_are_supplied(self) -> None:
        # Given: retained binary64-to-bfloat16 negative double-rounding witnesses
        document = _mapping(json.loads(_KAT_PATH.read_bytes()))
        witnesses = _mapping(document["negative_witnesses"])

        # When: each witness is converted directly to bfloat16
        # Then: the result matches the KAT and differs from the double-rounded value
        for raw_witness in _sequence(witnesses["fp64_to_bf16_direct_rne_v1"]):
            witness = _mapping(raw_witness)
            source = int(cast("str", witness["source_bits"]), 16)
            direct = int(cast("str", witness["direct_destination_bits"]), 16)
            via_binary32 = int(cast("str", witness["via_fp32_destination_bits"]), 16)
            assert convert_scalar(source, ElementDataType.BF16) == direct
            assert direct != via_binary32

    def should_refuse_when_the_destination_is_outside_the_direct_routes(self) -> None:
        # Given: exact finite binary64 bits and an unsupported fp16 destination

        # When: the public scalar operation resolves its destination route
        def convert() -> object:
            return convert_scalar(0x3FF0_0000_0000_0000, ElementDataType.FP16)

        # Then: no destination representation is published
        with pytest.raises(ValueError, match="destination must be fp32 or bf16"):
            convert()


class WhenTheEngineConversionAuthorityRunsInAFreshTracedInterpreter:
    def should_convert_every_retained_vector_without_loading_or_calling_canonical_code(
        self,
    ) -> None:
        # Given: every retained direct-route vector and double-rounding witness of the KAT asset
        document = json.loads(_KAT_PATH.read_bytes())
        vectors = [
            (vector["source_bits"], vector["expected_destination_bits"], route["destination_dtype"])
            for route in document["routes"].values()
            for vector in route["vectors"]
        ] + [
            (witness["source_bits"], witness["direct_destination_bits"], "bf16")
            for witness in document["negative_witnesses"]["fp64_to_bf16_direct_rne_v1"]
        ]

        # When: Triton's scalar authority converts them and resolves both direct tensor bindings
        trace = _traced({"mode": "conversion", "vectors": vectors})

        # Then: every result is exact and the conversion authority never touches canonical code
        assert trace["outcome"] == {
            "matched": len(vectors),
            "routes": ["fp64_to_fp32_direct_rne_v1", "fp64_to_bf16_direct_rne_v1"],
        }
        assert trace["calls"] == []
        assert trace["loaded"] == []
