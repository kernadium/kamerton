"""Given/When/Then physical-GPU proofs for atomic engine-state dumping."""

from __future__ import annotations

from collections.abc import Iterator
from io import BytesIO
from pathlib import Path

import pytest

from kamerton_triton._internal import torch_backend
from kamerton_triton.configuration import plan_parameter_shapes
from kamerton_triton.data_type import TensorView
from kamerton_triton.engine import (
    EngineStateDumpError,
    EngineStateDumpErrorCode,
    ParameterRegistry,
    dump_state,
    initialize,
    load_state,
)
from tests.engine.state.engine_state_test_support import checkpoint, registry_bits
from tests.random_number_generation.initialization_authority_test_support import (
    initialization_configuration,
    initialization_input,
)
from tests.random_number_generation.parameter_initialization_test_support import (
    admitted_configuration,
    require_gpu_anchor,
    torch_engine_device,
)

pytestmark = pytest.mark.rocm


class WhenEngineStateIsDumpedFromGpu:
    def should_publish_the_canonical_inverse_consumed_by_load_state(self, tmp_path: Path) -> None:
        # Given: one complete GPU registry and the independent TensorPack fixture projection
        configuration = admitted_configuration()
        anchor = require_gpu_anchor()
        parameters = initialize(
            initialization_configuration(configuration),
            torch_engine_device(anchor),
            initialization_input=initialization_input(),
        )
        expected_payload, expected_artifact = checkpoint(parameters)
        destination = tmp_path / "parameters.tpk"

        # When: engine.dump_state snapshots and create-once publishes the registry
        artifact = dump_state(configuration, parameters, destination)

        # Then: canonical bytes/identity are exact and engine.load_state consumes the inverse
        assert artifact == expected_artifact
        assert destination.read_bytes() == expected_payload
        loaded = load_state(
            configuration, BytesIO(expected_payload), artifact, torch_engine_device(anchor)
        )
        assert registry_bits(loaded.parameters) == registry_bits(parameters)
        assert loaded.parameters.parameter_generation_id == parameters.parameter_generation_id

    def should_refuse_mutation_during_capture_before_publication_and_allow_retry(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: a registry whose first payload read experiences a restored in-place mutation
        configuration = admitted_configuration()
        anchor = require_gpu_anchor()
        parameters = initialize(
            initialization_configuration(configuration),
            torch_engine_device(anchor),
            initialization_input=initialization_input(),
        )
        baseline = registry_bits(parameters)
        destination = tmp_path / "parameters.tpk"
        original_reader = torch_backend.iter_tensor_payload_bits
        read_count = 0

        def mutate_during_first_read(view: TensorView) -> Iterator[int]:
            nonlocal read_count
            read_count += 1
            yield from original_reader(view)
            if read_count == 1:
                tensor = torch_backend.logical_tensor(view)
                tensor.add_(0.0)

        # When: the source mutation epoch changes before the private snapshot completes
        with monkeypatch.context() as context:
            context.setattr(torch_backend, "iter_tensor_payload_bits", mutate_during_first_read)
            with pytest.raises(EngineStateDumpError) as captured:
                dump_state(configuration, parameters, destination)

        # Then: nothing is published, exact bytes remain, and a clean retry succeeds
        assert captured.value.code is EngineStateDumpErrorCode.BORROWED_VALUE_CHANGED
        assert not destination.exists()
        assert registry_bits(parameters) == baseline
        artifact = dump_state(configuration, parameters, destination)
        assert artifact.parameter_generation_id == parameters.parameter_generation_id
        assert destination.exists()

    def should_preserve_an_existing_destination_and_allow_fresh_path_retry(
        self,
        tmp_path: Path,
    ) -> None:
        # Given: a valid GPU registry and an occupied create-once destination
        configuration = admitted_configuration()
        anchor = require_gpu_anchor()
        parameters = initialize(
            initialization_configuration(configuration),
            torch_engine_device(anchor),
            initialization_input=initialization_input(),
        )
        baseline = registry_bits(parameters)
        occupied = tmp_path / "occupied.tpk"
        occupied.write_bytes(b"preexisting owner bytes")

        # When: engine.dump_state reaches shared TensorPack create-once publication
        with pytest.raises(EngineStateDumpError) as captured:
            dump_state(configuration, parameters, occupied)

        # Then: existing bytes and source stay exact while a fresh-path retry publishes
        assert captured.value.code is EngineStateDumpErrorCode.TENSORPACK_PUBLICATION_FAILED
        assert occupied.read_bytes() == b"preexisting owner bytes"
        assert registry_bits(parameters) == baseline
        retry = tmp_path / "retry.tpk"
        artifact = dump_state(configuration, parameters, retry)
        assert retry.exists()
        assert artifact.parameter_generation_id == parameters.parameter_generation_id

    def should_preserve_generation_separately_from_fingerprint_when_state_round_trips(
        self,
        tmp_path: Path,
    ) -> None:
        # Given: a resident post-apply registry whose freshness ID is not its payload fingerprint
        configuration = admitted_configuration()
        anchor = require_gpu_anchor()
        parameters = initialize(
            initialization_configuration(configuration),
            torch_engine_device(anchor),
            initialization_input=initialization_input(),
        )
        derived_generation = "d" * 64
        if derived_generation == parameters.parameter_generation_id:
            derived_generation = "e" * 64
        post_apply = ParameterRegistry._create(
            plan_parameter_shapes(configuration.model_configuration),
            tuple(entry.tensor_view for entry in parameters),
            derived_generation,
            torch_engine_device(anchor),
        )
        first_destination = tmp_path / "post-apply.tpk"
        second_destination = tmp_path / "round-trip.tpk"

        # When: dump computes an exact fingerprint and load adopts the persisted generation
        first_artifact = dump_state(configuration, post_apply, first_destination)
        loaded = load_state(
            configuration,
            BytesIO(first_destination.read_bytes()),
            first_artifact,
            torch_engine_device(anchor),
        )
        second_artifact = dump_state(configuration, loaded.parameters, second_destination)

        # Then: dump-load-dump retains both distinct identities and canonical parameter bytes
        assert first_artifact.parameter_generation_id == derived_generation
        assert first_artifact.parameter_fingerprint == parameters.parameter_generation_id
        assert first_artifact.parameter_generation_id != first_artifact.parameter_fingerprint
        assert loaded.parameters.parameter_generation_id == derived_generation
        assert second_artifact == first_artifact
        assert second_destination.read_bytes() == first_destination.read_bytes()
