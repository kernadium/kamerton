"""Focused retention checks for the elementary-route seed catalog."""

import pytest
from pytest import MonkeyPatch

import kamerton_canonical.runner.suite.suite_route_catalog as route_catalog_module
from kamerton_canonical.diagnostics.elementary_envelope_codec import (
    decode_elementary_envelope_catalog,
    elementary_envelope_catalog_sha256,
)
from kamerton_canonical.diagnostics.tolerance_contract import (
    ELEMENTARY_ENVELOPE_CATALOG_KIND,
    TOLERANCE_CONTRACT_ID,
)
from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.runner.protocol.artifact_identity import GenerationIdentity
from kamerton_canonical.runner.protocol.consumed_versions import current_consumed_versions
from kamerton_canonical.runner.suite.suite_artifact_writer import SuiteObjectWriter
from kamerton_canonical.runner.suite.suite_route_catalog import (
    add_seed_catalog,
    authenticated_seed_catalog_payload,
)

# Derived from independent authenticated known-answer payload, not candidate output.
_SEED_BYTE_COUNT = 996
_SEED_SHA256 = "a09863a997fd72ee78da26e4e9f3b1e9ec875af545f5686c22b8776ed2de079e"


def _identity() -> GenerationIdentity:

    return GenerationIdentity(
        consumed_versions=current_consumed_versions(),
        generator_id="suite_test_generator",
        canonical_numerics_id="canonical_r32_pinned_numpy_2_5_5_v1",
        input_files=("spec/assets/consumed-versions.json",),
    )


class WhenTheSeedCatalogIsRetained:
    def should_authenticate_one_exact_tolerance_family_object(self) -> None:
        # Given: the canonical elementary-envelope seed catalog bytes
        payload = authenticated_seed_catalog_payload()
        assert len(payload) == _SEED_BYTE_COUNT
        assert elementary_envelope_catalog_sha256(payload) == _SEED_SHA256
        decoded = decode_elementary_envelope_catalog(
            payload,
            expected_byte_count=_SEED_BYTE_COUNT,
            expected_sha256=_SEED_SHA256,
        )

        # When: the catalog is retained through the suite object writer
        writer = SuiteObjectWriter(_identity())
        reference = add_seed_catalog(writer, payload)

        # Then: its contract, identity, and retained bytes remain exact
        assert decoded.routes
        assert reference.role == ELEMENTARY_ENVELOPE_CATALOG_KIND
        assert reference.contract_id == TOLERANCE_CONTRACT_ID
        assert reference.sha256 == _SEED_SHA256
        assert writer.bundle.snapshot()[reference.path] == payload

    def should_refuse_changed_catalog_bytes_before_retention(self) -> None:
        # Given: changed bytes adjacent to the authenticated seed catalog
        payload = authenticated_seed_catalog_payload()
        writer = SuiteObjectWriter(_identity())

        # When: retention authenticates those bytes
        # Then: it refuses without retaining an object
        with pytest.raises(CanonicalReferenceError):
            add_seed_catalog(writer, payload + b"\n")

        assert writer.bundle.snapshot() == {}

    def should_refuse_a_typed_round_trip_that_changes_the_catalog(
        self, monkeypatch: MonkeyPatch
    ) -> None:
        # Given: a codec result different from the catalog that was encoded
        monkeypatch.setattr(
            route_catalog_module,
            "decode_elementary_envelope_catalog",
            lambda *_, **__: object(),
        )

        # When: the governed seed catalog is authenticated
        # Then: typed round-trip disagreement is refused
        with pytest.raises(CanonicalReferenceError, match="round-trip changed"):
            authenticated_seed_catalog_payload()
