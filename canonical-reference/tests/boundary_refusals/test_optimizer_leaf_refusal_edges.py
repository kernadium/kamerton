"""Optimizer leaf refusals: binary32 stores, generation contexts, ports and descriptor limits."""

from __future__ import annotations

import math
from typing import Any, cast

import numpy as np
import pytest

from kamerton_canonical.configuration.consumed_versions import (
    ConsumedVersions,
    current_consumed_versions,
)
from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.optimizer import ports as ports_module
from kamerton_canonical.optimizer.ports import (
    OptimizerError,
    authenticated_optimizer_gradients,
    optimizer_reset_prng_semantics_id,
)
from kamerton_canonical.optimizer.state_persistence.state_artifact import (
    MAXIMUM_REGISTERED_OPTIMIZER_STATE_DESCRIPTOR_BYTE_COUNT,
    OptimizerStateArtifact,
    decode_optimizer_state_artifact,
)
from kamerton_canonical.optimizer.state_persistence.state_codec import (
    OptimizerStateArtifactPayloads,
)
from kamerton_canonical.optimizer.update import reference_update, update
from kamerton_canonical.optimizer.update.transaction_generation import (
    OptimizerPhaseContext,
    apply_generation,
)

_DIGEST = "0" * 64
_OVERSIZED_DESCRIPTOR = b"x" * (MAXIMUM_REGISTERED_OPTIMIZER_STATE_DESCRIPTOR_BYTE_COUNT + 1)


@pytest.mark.parametrize(
    ("value", "message"),
    [
        pytest.param(1e39, "does not fit finite binary32", id="overflowing-binary64"),
        pytest.param("one", "does not fit finite binary32", id="non-numeric-text"),
        pytest.param(math.inf, "must be finite binary32", id="infinite-value"),
    ],
)
@pytest.mark.parametrize(
    "owner",
    [
        pytest.param("update", id="native-update-store"),
        pytest.param("reference_update", id="diagnostic-update-store"),
    ],
)
def test_should_refuse_a_scalar_store_when_it_is_not_a_finite_binary32_value(
    owner: str, value: object, message: str
) -> None:
    # Given: the native or diagnostic optimizer scalar store and one non-storable value.
    store = update._round_binary32 if owner == "update" else reference_update._round_binary32
    # When: the value is rounded at the binary32 optimizer store.
    # Then: overflow, non-numeric and infinite values are refused instead of stored.
    with pytest.raises(OptimizerError, match=message):
        store(cast(float, value), role="learning rate")


def test_should_refuse_a_diagnostic_tensor_store_when_an_element_is_not_finite() -> None:
    # Given: an intermediate optimizer tensor holding one infinite element.
    intermediate = np.asarray([1.0, np.inf], dtype=np.float64)
    # When: the diagnostic evaluator rounds it at a binary32 store.
    # Then: the non-finite element is refused as an optimizer error.
    with pytest.raises(OptimizerError, match="first moment"):
        reference_update._round_tensor(intermediate, role="first moment")


def test_should_refuse_diagnostic_evaluation_when_high_precision_is_not_selected() -> None:
    # Given: a diagnostic update context that leaves high-precision evaluation unselected.
    context = update._ParameterUpdateContext(
        cohort_layout=cast(Any, None),
        optimizer_configuration=cast(Any, None),
        cohort_ages=cast(Any, None),
        frozen_cohorts=frozenset(),
    )
    # When: the diagnostic evaluator is asked to update one parameter.
    # Then: it refuses instead of silently running the binary32 native order.
    with pytest.raises(OptimizerError, match="explicit high-precision evaluation"):
        reference_update._update_parameter(
            context=context, spec=cast(Any, None), operands=cast(Any, ())
        )


@pytest.mark.parametrize(
    ("context", "message"),
    [
        pytest.param(object(), "exact OptimizerPhaseContext", id="foreign-context"),
        pytest.param(
            object.__new__(OptimizerPhaseContext), "must be complete", id="unassigned-context"
        ),
    ],
)
def test_should_refuse_an_apply_generation_when_its_phase_context_is_not_complete(
    context: object, message: str
) -> None:
    # Given: a foreign object, or an exact context record whose identities were never assigned.
    # When: one apply transaction is chained from the prior generation.
    # Then: only a complete authenticated phase context can identify the transaction.
    with pytest.raises(OptimizerError, match=message):
        apply_generation(_DIGEST, cast(OptimizerPhaseContext, context), _DIGEST, _DIGEST)


def test_should_refuse_gradients_when_the_registry_does_not_implement_its_port() -> None:
    # Given: a gradient registry that is a plain object rather than the registry port.
    # When: optimizer gradients are authenticated for the current parameter generation.
    # Then: the foreign registry is refused before any gradient is copied.
    with pytest.raises(OptimizerError, match="must implement OptimizerGradientRegistryPort"):
        authenticated_optimizer_gradients(
            parameter_plan=cast(Any, None),
            gradient_registry=cast(Any, object()),
            current_parameter_generation_id=_DIGEST,
        )


def test_should_refuse_the_reset_law_when_the_declaration_lacks_its_prng_meaning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: a well-formed declaration without the neuron reset PRNG meaning.
    current = current_consumed_versions()
    incomplete = ConsumedVersions(
        spec_versions=tuple(
            pair for pair in current.spec_versions if pair[0] != "neuron_reset_prng"
        ),
        file_format_versions=current.file_format_versions,
        protocol_versions=current.protocol_versions,
    )
    monkeypatch.setattr(ports_module, "current_consumed_versions", lambda: incomplete)
    # When: the reset address and distribution law is read.
    # Then: the missing meaning is a typed refusal, never an assumed default law.
    with pytest.raises(CanonicalReferenceError, match="reset PRNG semantic declaration"):
        optimizer_reset_prng_semantics_id()


def test_should_refuse_whole_byte_payloads_when_the_descriptor_exceeds_its_metadata_limit() -> None:
    # Given: a descriptor one byte longer than its fixed metadata limit.
    # When: the three resident optimizer-state payloads are bundled.
    # Then: the oversized descriptor is refused before any adapter reads it.
    with pytest.raises(OptimizerError, match="descriptor_bytes exceeds"):
        OptimizerStateArtifactPayloads(
            descriptor_bytes=_OVERSIZED_DESCRIPTOR,
            state_tensorpack_bytes=b"x",
            neuron_reset_generation_ledger_bytes=b"x",
        )


def test_should_refuse_a_descriptor_decode_when_the_payload_exceeds_its_metadata_limit() -> None:
    # Given: a payload larger than any authenticated optimizer-state descriptor.
    # When: the descriptor is decoded with an otherwise admissible expected extent.
    # Then: the oversized payload is refused before its digest is computed.
    with pytest.raises(CanonicalReferenceError, match="exceeds its fixed metadata limit"):
        decode_optimizer_state_artifact(
            _OVERSIZED_DESCRIPTOR, expected_byte_count=1, expected_sha256=_DIGEST
        )


def test_should_refuse_a_state_artifact_when_its_compatibility_is_not_the_exact_record() -> None:
    # Given: a configuration identity beside a compatibility value of a foreign type.
    # When: the optimizer-state artifact record is constructed.
    # Then: the foreign compatibility is refused before any other identity is trusted.
    with pytest.raises(CanonicalReferenceError, match="must use its exact record type"):
        OptimizerStateArtifact(
            configuration_sha256=_DIGEST,
            optimizer_state_compatibility=cast(Any, object()),
            optimizer_state_compatibility_sha256=_DIGEST,
            optimizer_variant=cast(Any, None),
            parameter_generation_id=_DIGEST,
            state_tensorpack=cast(Any, None),
            neuron_reset_generation_ledger=cast(Any, None),
        )
