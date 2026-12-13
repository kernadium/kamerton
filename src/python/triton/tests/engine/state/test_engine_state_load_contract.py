"""Given/When/Then host-boundary controls for the engine-state load operation."""

from __future__ import annotations

from io import BytesIO
from typing import cast

import pytest
import torch

from kamerton_triton.engine import (
    EngineStateArtifact,
    EngineStateLoadError,
    EngineStateLoadErrorCode,
    load_state,
)
from tests.random_number_generation.parameter_initialization_test_support import (
    admitted_configuration,
    device_anchor,
    torch_engine_device,
)

_SHA256 = "a" * 64


class WhenEngineStateArtifactsAreConstructed:
    @pytest.mark.parametrize(
        (
            "byte_count",
            "sha256",
            "parameter_generation_id",
            "parameter_fingerprint",
            "expected_message",
        ),
        (
            pytest.param(
                True,
                _SHA256,
                _SHA256,
                _SHA256,
                "engine-state byte_count must be a positive unsigned-64 value",
                id="boolean_extent",
            ),
            pytest.param(
                0,
                _SHA256,
                _SHA256,
                _SHA256,
                "engine-state byte_count must be a positive unsigned-64 value",
                id="empty_extent",
            ),
            pytest.param(
                1,
                _SHA256.upper(),
                _SHA256,
                _SHA256,
                "engine-state sha256 must be lowercase SHA-256",
                id="uppercase_digest",
            ),
            pytest.param(
                1,
                _SHA256,
                "not-a-generation",
                _SHA256,
                "engine-state parameter_generation_id must be lowercase SHA-256",
                id="invalid_generation",
            ),
            pytest.param(
                1,
                _SHA256,
                _SHA256,
                "not-a-fingerprint",
                "engine-state parameter_fingerprint must be lowercase SHA-256",
                id="invalid_fingerprint",
            ),
        ),
    )
    def should_refuse_inexact_or_noncanonical_external_identities(
        self,
        byte_count: object,
        sha256: object,
        parameter_generation_id: object,
        parameter_fingerprint: object,
        expected_message: str,
    ) -> None:
        # Given: one inexact or noncanonical field in an external artifact identity
        # When: a caller attempts to construct the immutable typed value
        # Then: the malformed identity never becomes an engine-state artifact
        with pytest.raises(ValueError, match=expected_message):
            EngineStateArtifact(
                cast(int, byte_count),
                cast(str, sha256),
                cast(str, parameter_generation_id),
                cast(str, parameter_fingerprint),
            )


class WhenEngineStateLoadAuthenticatesItsArtifact:
    def should_refuse_a_stale_artifact_before_device_or_source_access(self) -> None:
        # Given: a once-valid artifact whose retained digest was changed after construction
        artifact = EngineStateArtifact(1, _SHA256, _SHA256, _SHA256)
        object.__setattr__(artifact, "sha256", "stale")
        source = BytesIO(b"")
        anchor = device_anchor(torch.device("cpu"))

        # When: engine.load_state reauthenticates the artifact at its public boundary
        with pytest.raises(EngineStateLoadError) as captured:
            load_state(admitted_configuration(), source, artifact, torch_engine_device(anchor))

        # Then: the typed refusal occurs without reading the source or selecting the GPU route
        assert captured.value.code is EngineStateLoadErrorCode.INVALID_ARTIFACT
        assert source.tell() == 0

    def should_refuse_a_foreign_artifact_before_device_or_source_access(self) -> None:
        # Given: a foreign object posing as an engine-state artifact
        source = BytesIO(b"")
        anchor = device_anchor(torch.device("cpu"))

        # When: it attempts to cross the engine.load_state boundary
        with pytest.raises(EngineStateLoadError) as captured:
            load_state(
                admitted_configuration(),
                source,
                cast(EngineStateArtifact, object()),
                torch_engine_device(anchor),
            )

        # Then: exact-type authentication rejects it without touching the source
        assert captured.value.code is EngineStateLoadErrorCode.INVALID_ARTIFACT
        assert source.tell() == 0
