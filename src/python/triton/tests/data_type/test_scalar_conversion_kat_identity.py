"""Bind python_triton's source locator and independently authored numerical route known answers.

The route vector hashes identify the numerical data; the runtime checks its binding.
Conversion itself never reads the repository asset.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import fields
from pathlib import Path
from typing import Final

import pytest
import rfc8785

from kamerton_triton.data_type import ElementDataType
from kamerton_triton.data_type.conversion_binding import (
    _resolved_conversion_route_identity,
)

_REPOSITORY_ROOT: Final = Path(__file__).resolve().parents[5]


class WhenTheDeclaredKatSourceLocatorIsCompared:
    def should_name_the_current_asset_when_every_route_discloses_its_source(self) -> None:
        # Given: the source locators disclosed by both direct conversion routes.
        disclosed = {
            _resolved_conversion_route_identity(destination).asset_identity
            for destination in (ElementDataType.FP32, ElementDataType.BF16)
        }

        # When: the current generator-owned asset is read from that source locator.
        (declared,) = disclosed
        document = json.loads((_REPOSITORY_ROOT / declared.source_path).read_bytes())
        # Then: the locator is exact, with no compiled outer generation-metadata fingerprint.
        assert declared.source_path == "spec/assets/conversion-kat/scalar-conversion-kat.v1.json"
        assert tuple(field.name for field in fields(declared)) == ("source_path",)
        assert document["contract_id"] == "kamerton:scalar_conversion_kat:1.0"
        assert set(document["routes"]) == {
            "fp64_to_fp32_direct_rne_v1",
            "fp64_to_bf16_direct_rne_v1",
        }


class WhenADeclaredRoutePayloadIdentityIsCompared:
    @pytest.mark.parametrize(
        "destination", (ElementDataType.FP32, ElementDataType.BF16), ids=("fp32", "bf16")
    )
    def should_detect_a_changed_answer_when_an_authored_route_vector_is_tampered(
        self, destination: ElementDataType
    ) -> None:
        # Given: a declared route whose positive-zero answer is independently fixed at zero.
        route = _resolved_conversion_route_identity(destination)
        document = json.loads((_REPOSITORY_ROOT / route.asset_identity.source_path).read_bytes())
        record = document["routes"][route.route_identity.route_id]
        vector = next(row for row in record["vectors"] if row["case_id"] == "positive_zero")
        assert vector["source_bits"] == "0000000000000000"
        assert int(vector["expected_destination_bits"], 16) == 0
        # When: only that numerical answer changes; no outer metadata identity participates.
        vector["expected_destination_bits"] = "1".rjust(
            len(vector["expected_destination_bits"]), "0"
        )
        # Then: the unchanged authored route hash detects the wrong answer.
        assert (
            hashlib.sha256(rfc8785.dumps(record)).hexdigest() != route.route_identity.payload_sha256
        )

    @pytest.mark.parametrize(
        "destination",
        (
            pytest.param(ElementDataType.FP32, id="fp32"),
            pytest.param(ElementDataType.BF16, id="bf16"),
        ),
    )
    def should_equal_the_route_bytes_inside_the_asset_when_a_direct_route_resolves(
        self, destination: ElementDataType
    ) -> None:
        # Given: the declared identity of one direct binary64 route
        route = _resolved_conversion_route_identity(destination)
        payload = (_REPOSITORY_ROOT / route.asset_identity.source_path).read_bytes()
        document = json.loads(payload)

        # When: the canonical asset's route object is re-encoded as its exact RFC 8785 bytes
        record = document["routes"][route.route_identity.route_id]
        route_bytes = rfc8785.dumps(record)

        # Then: those bytes lie inside the canonical asset and carry the declared route identity
        assert rfc8785.dumps(document) == payload and route_bytes in payload
        assert hashlib.sha256(route_bytes).hexdigest() == route.route_identity.payload_sha256
        assert document["contract_id"] == "kamerton:scalar_conversion_kat:1.0"
        assert (record["source_dtype"], record["destination_dtype"], record["rounding"]) == (
            route.route_identity.source_dtype.value,
            route.route_identity.destination_dtype.value,
            route.route_identity.rounding,
        )
