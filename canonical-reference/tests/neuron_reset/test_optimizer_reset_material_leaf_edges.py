"""Focused lifecycle and refusal leaves for canonical reset-material adaptation."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from types import SimpleNamespace
from typing import cast

import numpy as np
import pytest

from kamerton_canonical.configuration import plan_parameter_shapes
from kamerton_canonical.engine import NeuronResetSliceAddress, NeuronResetWeightSlices
from kamerton_canonical.optimizer.ports import (
    OptimizerResetMaterialError,
    OptimizerResetMaterialProviderPort,
    OptimizerResetMaterialRequest,
    OptimizerResetSelection,
    OptimizerResetSliceMaterial,
    optimizer_parameter_specifications,
)
from kamerton_canonical.runner.optimizer_composition import (
    optimizer_reset_material as reset_material,
)
from tests.configuration.configuration_authority_support import (
    produced_initialization_record_authority,
    produced_optimizer_reset_authority,
)
from tests.neuron_reset import test_optimizer_reset_material_boundary as reset_support
from tests.neuron_reset.reset_configuration_support import reset_graph, reset_optimizer

_FLOAT32_PAIR_BYTE_COUNT = 8
_EXPECTED_PARTIAL_CREATION_CALLS = 2


class _CloseTracker:
    def __init__(self) -> None:
        self.call_count = 0

    def close(self) -> None:
        self.call_count += 1


def _valid_provider_request() -> tuple[
    OptimizerResetMaterialProviderPort, OptimizerResetMaterialRequest
]:
    context = reset_support._context()
    provider = reset_support._provider(context[0], context[1])
    capturing = reset_support._CapturingProvider(provider)
    reset_support._execute(context, reset_support._request(context), capturing)
    assert capturing.observed_request is not None
    assert capturing.observed_result is not None
    for materialized_slice in capturing.observed_result.slices:
        reset_material._close_slice_sources(materialized_slice)
    return provider, capturing.observed_request


def test_should_report_exact_extent_when_reset_source_is_live() -> None:
    # Given: one live reset tensor source over two binary32 values
    tensor = np.asarray((1.0, -2.0), dtype=np.float32)
    source = reset_material._Float32Source(tensor)

    # When: its encoded extent is requested
    byte_count = source.byte_count

    # Then: the extent contains exactly two binary32 values
    assert byte_count == _FLOAT32_PAIR_BYTE_COUNT
    source.close()


def test_should_read_exact_bytes_when_reset_stream_is_live() -> None:
    # Given: one live stream over reset tensor bytes
    tensor = np.asarray((1.0, -2.0), dtype=np.float32)
    source = reset_material._Float32Source(tensor)
    stream = source.open_source()

    # When: its first byte is read
    payload = stream.read(1)

    # Then: the stream exposes the exact little-endian tensor byte
    assert payload == tensor.astype("<f4", copy=False).tobytes()[:1]
    stream.close()
    source.close()


def test_should_refuse_reads_when_reset_stream_is_closed() -> None:
    # Given: one reset tensor stream that has already been closed
    tensor = np.asarray((1.0, -2.0), dtype=np.float32)
    source = reset_material._Float32Source(tensor)
    stream = source.open_source()
    stream.close()

    # When: another byte is requested
    # Then: the closed stream refuses disclosure
    with pytest.raises(ValueError, match="closed reset tensor source"):
        stream.read(1)
    source.close()


def test_should_refuse_reopen_when_reset_source_is_closed() -> None:
    # Given: one reset tensor source that has already been closed
    tensor = np.asarray((1.0, -2.0), dtype=np.float32)
    source = reset_material._Float32Source(tensor)
    source.close()

    # When: another stream is requested
    # Then: the closed source refuses disclosure
    with pytest.raises(OptimizerResetMaterialError, match="reset tensor source is closed"):
        source.open_source()


def test_should_zeroize_owned_tensor_when_reset_source_is_closed() -> None:
    # Given: one live reset tensor source retaining caller-visible storage
    tensor = np.asarray((1.0, -2.0), dtype=np.float32)
    source = reset_material._Float32Source(tensor)

    # When: the source lifetime ends
    source.close()

    # Then: every retained value is zeroized
    assert np.array_equal(tensor, np.zeros(2, dtype=np.float32))


def test_should_preserve_zeroization_when_reset_source_close_repeats() -> None:
    # Given: one already-closed reset tensor source with zeroized storage
    tensor = np.asarray((1.0, -2.0), dtype=np.float32)
    source = reset_material._Float32Source(tensor)
    source.close()
    zeroized = tensor.copy()

    # When: source cleanup is requested again
    source.close()

    # Then: the zeroized storage remains unchanged
    assert np.array_equal(tensor, zeroized)


def test_should_refuse_graph_only_configuration_when_reset_provider_is_composed() -> None:
    # Given: an authenticated graph-only configuration without optimizer authority
    record = replace(
        reset_support._configuration_record(reset_graph(), reset_optimizer("adamw32")),
        optimizer_configuration=None,
    )
    # When: optimizer reset-provider composition authenticates the configuration
    # Then: graph-only execution cannot masquerade as a training operation
    with pytest.raises(OptimizerResetMaterialError, match="requires a training"):
        reset_material.canonical_optimizer_reset_material_provider(
            authority=produced_optimizer_reset_authority(record),
        )


def test_should_authenticate_initialization_record_when_provider_is_published() -> None:
    # Given: one valid training configuration and matching initialization-record bytes
    graph = reset_graph()
    optimizer = reset_optimizer("adamw32")
    configuration = reset_support._configuration_record(graph, optimizer)
    authority = produced_optimizer_reset_authority(configuration)

    # When: the record's claimed external digest is foreign
    # Then: provider publication refuses before any reset request can be sampled
    with pytest.raises(OptimizerResetMaterialError, match="record authentication failed"):
        reset_material.canonical_optimizer_reset_material_provider(
            authority=replace(authority, initialization_record_digest="f" * 64),
        )


@pytest.mark.parametrize("foreign_branch", ("model", "state"), ids=("model", "state"))
def test_should_refuse_initialization_record_when_model_or_state_branch_differs(
    foreign_branch: str,
) -> None:
    # Given: an authenticated training configuration and a valid but foreign lineage record
    graph = reset_graph()
    optimizer = reset_optimizer("adamw32")
    configuration = reset_support._configuration_record(graph, optimizer)
    authority = produced_optimizer_reset_authority(configuration)
    lineage_configuration = (
        reset_support._configuration_record(replace(graph, output_bias=True), optimizer)
        if foreign_branch == "model"
        else replace(configuration, optimizer_configuration=None)
    )
    initialization_payload, initialization_count, initialization_digest = (
        produced_initialization_record_authority(lineage_configuration)
    )

    # When: the foreign record reaches the reset-provider composition boundary
    # Then: its model or optimizer-state branch cannot authorize reset material
    with pytest.raises(OptimizerResetMaterialError):
        reset_material.canonical_optimizer_reset_material_provider(
            authority=replace(
                authority,
                initialization_record_payload=initialization_payload,
                initialization_record_byte_count=initialization_count,
                initialization_record_digest=initialization_digest,
            ),
        )


def test_should_zeroize_tensor_source_when_material_dto_construction_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: writable reset values and a fault at the DTO publication boundary
    tensor = np.asarray((1.0, -2.0, 3.0), dtype=np.float32)

    def reject_publication(**_fields: object) -> None:
        raise RuntimeError("injected publication failure")

    monkeypatch.setattr(reset_material, "OptimizerResetTensorMaterial", reject_publication)

    # When: private tensor material cannot be published
    with pytest.raises(RuntimeError, match="injected publication failure"):
        reset_material._tensor_material(
            parameter_name="block.0.up_projection.weight",
            axis=0,
            fixed_index=0,
            tensor=tensor,
        )

    # Then: the unpublished source is still closed and zeroized
    assert np.array_equal(tensor, np.zeros(3, dtype=np.float32))


def test_should_close_partial_slice_material_when_later_tensor_creation_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: one created tensor material followed by a fault on the next tensor
    tracker = _CloseTracker()
    first_material = SimpleNamespace(little_endian_fp32_source=tracker)
    call_count = 0

    def create_then_fail(**_fields: object) -> object:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return first_material
        raise RuntimeError("injected tensor creation failure")

    monkeypatch.setattr(reset_material, "_tensor_material", create_then_fail)
    selection = OptimizerResetSelection(
        block_number=0,
        intermediate_index=0,
        update_cohort_ordinal=0,
        neuron_reset_generation=1,
    )
    materialized = NeuronResetWeightSlices(
        slice_address=NeuronResetSliceAddress(
            block_number=0,
            intermediate_index=0,
            neuron_reset_generation=1,
        ),
        up_projection_row=np.ones(2, dtype=np.float32),
        gate_projection_row=np.ones(2, dtype=np.float32),
        down_projection_column=np.ones(2, dtype=np.float32),
    )

    # When: construction fails after publishing only a partial private slice
    with pytest.raises(RuntimeError, match="injected tensor creation failure"):
        reset_material._slice_material(
            specifications=optimizer_parameter_specifications(plan_parameter_shapes(reset_graph())),
            selection=selection,
            materialized=materialized,
        )

    # Then: every already-created source is closed before the failure escapes
    assert call_count == _EXPECTED_PARTIAL_CREATION_CALLS
    assert tracker.call_count == 1


def test_should_attempt_every_slice_cleanup_when_sources_are_released() -> None:
    # Given: one materialized slice with three independently owned sources
    trackers = tuple(_CloseTracker() for _ in range(3))
    materialized_slice = SimpleNamespace(
        up_projection_row=SimpleNamespace(little_endian_fp32_source=trackers[0]),
        gate_projection_row=SimpleNamespace(little_endian_fp32_source=trackers[1]),
        down_projection_column=SimpleNamespace(little_endian_fp32_source=trackers[2]),
    )

    # When: the slice lifetime ends
    reset_material._close_slice_sources(cast(OptimizerResetSliceMaterial, materialized_slice))

    # Then: cleanup is complete rather than stopping after one source
    assert tuple(tracker.call_count for tracker in trackers) == (1, 1, 1)


def test_should_refuse_foreign_request_type_when_provider_entry_is_called() -> None:
    # Given: a valid provider but a foreign request object
    context = reset_support._context()
    provider = reset_support._provider(context[0], context[1])

    # When: the foreign object reaches the exact request boundary
    # Then: refusal occurs before field access or random materialization
    with pytest.raises(OptimizerResetMaterialError, match="exact OptimizerResetMaterialRequest"):
        provider.materialize_reset_material(cast(OptimizerResetMaterialRequest, object()))


@pytest.mark.parametrize(
    ("mutate", "message"),
    (
        pytest.param(
            lambda request: replace(request, configuration_digest="ff" * 32),
            "configuration digest",
            id="digest",
        ),
        pytest.param(
            lambda request: replace(request, parameter_seed_identity="0x0000000000000000"),
            "parameter seed differs",
            id="seed",
        ),
        pytest.param(
            lambda request: replace(request, initialization_lineage_identity_sha256="f" * 64),
            "initialization lineage",
            id="lineage",
        ),
    ),
)
def test_should_refuse_mismatched_authority_when_valid_request_is_rebound(
    mutate: Callable[[OptimizerResetMaterialRequest], OptimizerResetMaterialRequest],
    message: str,
) -> None:
    # Given: an otherwise valid request whose provider-owned authority field is rebound
    provider, request = _valid_provider_request()
    malformed = mutate(request)

    # When: the provider compares request authority with its authenticated configuration
    # Then: syntactically valid but foreign authority is refused before sampling
    with pytest.raises(OptimizerResetMaterialError, match=message):
        provider.materialize_reset_material(malformed)
