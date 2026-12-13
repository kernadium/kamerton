"""Given/When/Then identity controls for python_jax engine.load_state."""

from __future__ import annotations

from io import BytesIO
from typing import cast

import pytest
from kamerton_python_test_support.tensorpack import MemoryStagedSink

from engine.graph_test_support import (
    graph_configuration,
    initialize_graph_for_test,
    require_rocm_anchor,
)
from kamerton_jax._internal import jax_backend
from kamerton_jax.engine import (
    EngineStateArtifact,
    EngineStateLoadError,
    EngineStateLoadErrorCode,
    dump_state,
    load_state,
)
from kamerton_jax.tensorpack import TensorPackResourceBudget


def _budget() -> TensorPackResourceBudget:
    return TensorPackResourceBudget(
        maximum_file_byte_count=1 << 20,
        maximum_tensor_count=64,
        maximum_total_payload_byte_count=1 << 18,
    )


class WhenEngineStateArtifactsAreConstructed:
    @pytest.mark.parametrize(
        ("byte_count", "sha256", "generation_id"),
        (
            pytest.param(True, "a" * 64, "b" * 64, id="boolean_extent"),
            pytest.param(0, "a" * 64, "b" * 64, id="empty_extent"),
            pytest.param(1, "A" * 64, "b" * 64, id="uppercase_digest"),
            pytest.param(1, "a" * 64, "foreign", id="foreign_generation"),
        ),
    )
    def should_refuse_inexact_identity_when_external_metadata_is_invalid(
        self,
        byte_count: object,
        sha256: object,
        generation_id: object,
    ) -> None:
        # Given: one inexact or noncanonical external artifact field
        # When: the field set attempts to become an immutable engine artifact
        # Then: no malformed identity reaches a state-load source or device
        with pytest.raises(
            ValueError,
            match=(
                "engine-state artifact needs a positive u64 extent and three lowercase SHA-256 "
                "identities"
            ),
        ):
            EngineStateArtifact(
                byte_count=cast(int, byte_count),
                sha256=cast(str, sha256),
                parameter_generation_id=cast(str, generation_id),
                parameter_fingerprint="b" * 64,
            )


@pytest.mark.rocm
class WhenLoadedParameterGenerationIsAuthenticatedOnRocm:
    def should_refuse_fingerprint_mismatch_when_tensorpack_bytes_are_exact(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: exact state bytes paired with a different content fingerprint
        configuration = graph_configuration()
        anchor = require_rocm_anchor()
        registry = initialize_graph_for_test(configuration, anchor)
        sink = MemoryStagedSink()
        artifact = dump_state(configuration, registry, sink, resource_budget=_budget())
        assert sink.published is not None
        wrong_generation = "0" * 64
        if wrong_generation == artifact.parameter_generation_id:
            wrong_generation = "1" * 64
        forged = EngineStateArtifact(
            byte_count=artifact.byte_count,
            sha256=artifact.sha256,
            parameter_generation_id=artifact.parameter_generation_id,
            parameter_fingerprint=wrong_generation,
        )
        monkeypatch.setattr(
            jax_backend,
            "admit_host_array_on_device",
            lambda *_arguments: pytest.fail("generation mismatch reached device upload"),
        )

        # When: fingerprint is recomputed independently of the transaction generation
        with pytest.raises(EngineStateLoadError) as captured:
            load_state(
                configuration,
                BytesIO(sink.published),
                forged,
                anchor,
                resource_budget=_budget(),
            )

        # Then: mismatch is typed before any fresh JAX parameter allocation
        assert captured.value.code is EngineStateLoadErrorCode.PARAMETER_FINGERPRINT_MISMATCH
