"""Given/When/Then coverage for atomic python_jax engine.load_state."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import partial
from io import BytesIO
from typing import cast

import numpy as np
import pytest
from kamerton_canonical.configuration import ConfigurationRecord
from kamerton_python_test_support.tensorpack import MemoryStagedSink
from optimizer.step.optimizer_step_jax_test_support import registry_parameters

from engine.graph_test_support import (
    graph_configuration,
    graph_input,
    graph_target,
    initialize_graph_for_test,
    require_rocm_anchor,
)
from kamerton_jax import kernels
from kamerton_jax._internal import jax_backend
from kamerton_jax.data_type import TensorView
from kamerton_jax.engine import (
    EngineStateArtifact,
    EngineStateLoadError,
    EngineStateLoadErrorCode,
    EngineStateLoadResult,
    ParameterRegistry,
    backward,
    dump_state,
    forward,
    load_state,
)
from kamerton_jax.tensorpack import (
    TensorDType,
    TensorPackResourceBudget,
    TensorRecord,
    TensorRecordSource,
    read_tensor_pack,
    write_tensor_pack,
)

_EXPECTED_BYTE_COUNT = 1824
_EXPECTED_SHA256 = "15b226707990737f15d58dd88d0802456777c94b288fe035acecb1a4747f52b3"
_EXPECTED_GENERATION = "629841843d1c8d9abb64dd154ed8cd5a670f72a3c52c8507f281d2c5dea6bcb6"


def _budget() -> TensorPackResourceBudget:
    return TensorPackResourceBudget(
        maximum_file_byte_count=1 << 20,
        maximum_tensor_count=64,
        maximum_total_payload_byte_count=1 << 18,
    )


def _checkpoint(
    configuration: ConfigurationRecord,
    registry: ParameterRegistry,
) -> tuple[bytes, EngineStateArtifact]:
    sink = MemoryStagedSink()
    artifact = dump_state(configuration, registry, sink, resource_budget=_budget())
    assert sink.published is not None
    return sink.published, artifact


def _records(payload: bytes, artifact: EngineStateArtifact) -> tuple[TensorRecord, ...]:
    return read_tensor_pack(
        BytesIO(payload),
        expected_file_byte_count=artifact.byte_count,
        expected_sha256=artifact.sha256,
        resource_budget=_budget(),
    )


def _checkpoint_from_records(
    records: Sequence[TensorRecord],
    generation_id: str,
) -> tuple[bytes, EngineStateArtifact]:
    sources = tuple(
        TensorRecordSource(
            name=record.name,
            dtype=record.dtype,
            shape=record.shape,
            payload_byte_count=len(record.payload),
            open_payload=partial(BytesIO, record.payload),
        )
        for record in records
    )
    sink = MemoryStagedSink()
    receipt = write_tensor_pack(sink, sources, resource_budget=_budget())
    assert sink.published is not None
    return sink.published, EngineStateArtifact(
        byte_count=receipt.file_byte_count,
        sha256=receipt.sha256,
        parameter_generation_id=generation_id,
        parameter_fingerprint=generation_id,
    )


def _capture_load_error(action: Callable[[], object]) -> EngineStateLoadError:
    try:
        action()
    except EngineStateLoadError as error:
        return error
    raise AssertionError("expected engine.load_state to refuse")


class WhenEngineStateLoadAuthenticatesItsEnvelope:
    def should_refuse_configuration_when_any_foreign_input_is_supplied(self) -> None:
        # Given: a foreign configuration and a source whose position proves it was untouched
        source = BytesIO(b"not inspected")

        # When: engine.load_state authenticates dependency inputs in order
        error = _capture_load_error(
            lambda: load_state(
                cast(ConfigurationRecord, object()),
                source,
                cast(EngineStateArtifact, object()),
                cast(TensorView, object()),
                resource_budget=_budget(),
            )
        )

        # Then: configuration refusal precedes artifact, device, and source inspection
        assert error.code is EngineStateLoadErrorCode.INVALID_CONFIGURATION
        assert source.tell() == 0

    def should_refuse_a_changed_artifact_when_source_and_device_are_foreign(self) -> None:
        # Given: an exact artifact whose public digest was hostilely changed after construction
        artifact = EngineStateArtifact(
            byte_count=1,
            sha256="a" * 64,
            parameter_generation_id="b" * 64,
            parameter_fingerprint="b" * 64,
        )
        object.__setattr__(artifact, "sha256", "stale")
        source = BytesIO(b"not inspected")

        # When: the load boundary reauthenticates the external envelope
        error = _capture_load_error(
            lambda: load_state(
                graph_configuration(),
                source,
                artifact,
                cast(TensorView, object()),
                resource_budget=_budget(),
            )
        )

        # Then: artifact refusal occurs before source reads or device authentication
        assert error.code is EngineStateLoadErrorCode.INVALID_ARTIFACT
        assert source.tell() == 0


@pytest.mark.rocm
class WhenEngineParameterStateIsLoadedOnRocm:
    def should_round_trip_the_exact_known_checkpoint_when_every_identity_authenticates(
        self,
    ) -> None:
        # Given: the fixed asymmetric graph generation and its canonical TensorPack checkpoint
        configuration = graph_configuration()
        anchor = require_rocm_anchor()
        source_registry = initialize_graph_for_test(configuration, anchor)
        payload, artifact = _checkpoint(configuration, source_registry)
        expected = registry_parameters(source_registry)
        source_identities = {
            entry.tensor_view.descriptor.storage_identity for entry in source_registry
        }
        assert artifact.byte_count == _EXPECTED_BYTE_COUNT
        assert artifact.sha256 == _EXPECTED_SHA256
        assert artifact.parameter_generation_id == _EXPECTED_GENERATION

        # When: shared decoding and private device upload produce one load candidate
        loaded = load_state(
            configuration,
            BytesIO(payload),
            artifact,
            anchor,
            resource_budget=_budget(),
        )

        # Then: exact bits, identities, inventory, and fresh ownership form one immutable result
        assert type(loaded) is EngineStateLoadResult
        assert loaded.artifact == artifact
        assert loaded.artifact is not artifact
        assert loaded.parameters.parameter_generation_id == _EXPECTED_GENERATION
        observed = registry_parameters(loaded.parameters)
        assert tuple(observed) == tuple(expected)
        assert all(
            observed[name].view(np.uint32).tobytes() == value.view(np.uint32).tobytes()
            for name, value in expected.items()
        )
        loaded_identities = {
            entry.tensor_view.descriptor.storage_identity for entry in loaded.parameters
        }
        assert loaded_identities.isdisjoint(source_identities)
        assert anchor.descriptor.storage_identity not in loaded_identities

    @pytest.mark.parametrize(
        "mutation",
        (
            pytest.param("missing", id="missing_parameter"),
            pytest.param("foreign", id="foreign_parameter"),
            pytest.param("dtype", id="wrong_dtype"),
        ),
    )
    def should_refuse_foreign_inventory_when_authenticated_records_differ_from_the_plan(
        self,
        mutation: str,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: authenticated TensorPack bytes with a missing, extra, or mistyped record
        configuration = graph_configuration()
        anchor = require_rocm_anchor()
        registry = initialize_graph_for_test(configuration, anchor)
        payload, artifact = _checkpoint(configuration, registry)
        records = list(_records(payload, artifact))
        if mutation == "missing":
            records.pop()
        elif mutation == "foreign":
            records.append(
                TensorRecord(
                    name="zz_foreign",
                    dtype=TensorDType.FP32,
                    shape=(1,),
                    payload=np.asarray((1.0,), dtype="<f4").tobytes(),
                )
            )
        else:
            first = records[0]
            records[0] = TensorRecord(
                name=first.name,
                dtype=TensorDType.UINT32,
                shape=first.shape,
                payload=first.payload,
            )
        changed, changed_artifact = _checkpoint_from_records(
            records,
            artifact.parameter_generation_id,
        )
        monkeypatch.setattr(
            jax_backend,
            "admit_host_array_on_device",
            lambda *_arguments: pytest.fail("invalid inventory reached device upload"),
        )

        # When: load authenticates the complete semantic inventory before device work
        error = _capture_load_error(
            lambda: load_state(
                configuration,
                BytesIO(changed),
                changed_artifact,
                anchor,
                resource_budget=_budget(),
            )
        )

        # Then: no partial parameter allocation or result crosses the public boundary
        assert error.code is EngineStateLoadErrorCode.INVENTORY_MISMATCH

    def should_refuse_nonfinite_payload_when_wire_identity_is_valid(self) -> None:
        # Given: a canonical authenticated TensorPack whose first fp32 value is positive infinity
        configuration = graph_configuration()
        anchor = require_rocm_anchor()
        registry = initialize_graph_for_test(configuration, anchor)
        payload, artifact = _checkpoint(configuration, registry)
        records = list(_records(payload, artifact))
        first = records[0]
        records[0] = TensorRecord(
            name=first.name,
            dtype=first.dtype,
            shape=first.shape,
            payload=(0x7F80_0000).to_bytes(4, "little") + first.payload[4:],
        )
        changed, changed_artifact = _checkpoint_from_records(
            records,
            artifact.parameter_generation_id,
        )

        # When: load validates host values before generation identity or device upload
        error = _capture_load_error(
            lambda: load_state(
                configuration,
                BytesIO(changed),
                changed_artifact,
                anchor,
                resource_budget=_budget(),
            )
        )

        # Then: finiteness refuses the complete unpublished candidate
        assert error.code is EngineStateLoadErrorCode.NONFINITE_VALUE

    @pytest.mark.parametrize(
        "damage",
        (
            pytest.param("malformed", id="malformed_header"),
            pytest.param("truncated", id="truncated_payload"),
        ),
    )
    def should_allow_retry_when_tensorpack_authentication_fails(
        self,
        damage: str,
    ) -> None:
        # Given: one exact checkpoint and a separately damaged source stream
        configuration = graph_configuration()
        anchor = require_rocm_anchor()
        registry = initialize_graph_for_test(configuration, anchor)
        payload, artifact = _checkpoint(configuration, registry)
        damaged = bytearray(payload)
        if damage == "malformed":
            damaged[0] ^= 0x01
        else:
            damaged.pop()

        # When: the damaged attempt refuses and a fresh stream retries the same envelope
        error = _capture_load_error(
            lambda: load_state(
                configuration,
                BytesIO(damaged),
                artifact,
                anchor,
                resource_budget=_budget(),
            )
        )
        retry = load_state(
            configuration,
            BytesIO(payload),
            artifact,
            anchor,
            resource_budget=_budget(),
        )

        # Then: authentication returned no partial state and retry publishes the exact generation
        assert error.code is EngineStateLoadErrorCode.TENSORPACK_AUTHENTICATION_FAILED
        assert retry.parameters.parameter_generation_id == registry.parameter_generation_id

    def should_preserve_prior_state_and_cache_when_late_device_upload_fails(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: live prior state/cache and a different valid checkpoint whose fourth upload fails
        target_configuration = graph_configuration()
        source_configuration = graph_configuration()
        anchor = require_rocm_anchor()
        prior = initialize_graph_for_test(target_configuration, anchor)
        prior_values = registry_parameters(prior)
        input_tensor = graph_input(anchor)
        forward_result = forward(
            target_configuration,
            prior,
            input_tensor,
            batch_identity="load_failure_retry",
        )
        target = graph_target("mean_squared_error", anchor)
        source_registry = initialize_graph_for_test(
            source_configuration, anchor, parameter_seed=0xDEAD_BEEF
        )
        payload, artifact = _checkpoint(source_configuration, source_registry)
        original_upload = jax_backend.admit_host_array_on_device
        upload_count = 0

        def fail_fourth_upload(values: object, reference: TensorView) -> TensorView:
            nonlocal upload_count
            upload_count += 1
            if upload_count == 4:
                raise RuntimeError("injected late state upload failure")
            return original_upload(values, reference)

        # When: private construction fails after three uploads, then old work and load retry run
        with monkeypatch.context() as context:
            context.setattr(jax_backend, "admit_host_array_on_device", fail_fourth_upload)
            error = _capture_load_error(
                lambda: load_state(
                    target_configuration,
                    BytesIO(payload),
                    artifact,
                    anchor,
                    resource_budget=_budget(),
                )
            )
        old_backward = backward(target_configuration, prior, forward_result, target)
        retry = load_state(
            target_configuration,
            BytesIO(payload),
            artifact,
            anchor,
            resource_budget=_budget(),
        )

        # Then: failure changed no prior bytes/cache and only the clean retry is publishable
        assert error.code is EngineStateLoadErrorCode.ALLOCATION_FAILED
        assert upload_count == 4
        assert old_backward.gradient_registry.source_parameter_generation_id == (
            prior.parameter_generation_id
        )
        observed_prior = registry_parameters(prior)
        assert all(
            observed_prior[name].view(np.uint32).tobytes() == value.view(np.uint32).tobytes()
            for name, value in prior_values.items()
        )
        assert retry.parameters.parameter_generation_id == source_registry.parameter_generation_id

    def should_reject_old_cache_when_a_different_generation_is_adopted(self) -> None:
        # Given: an old generation cache and a fully authenticated different generation checkpoint
        configuration = graph_configuration()
        source_configuration = graph_configuration()
        anchor = require_rocm_anchor()
        prior = initialize_graph_for_test(configuration, anchor)
        forward_result = forward(
            configuration,
            prior,
            graph_input(anchor),
            batch_identity="before_load",
        )
        source = initialize_graph_for_test(source_configuration, anchor, parameter_seed=0xDEAD_BEEF)
        payload, artifact = _checkpoint(source_configuration, source)
        target = graph_target("mean_squared_error", anchor)

        # When: the caller adopts the successful result and tries the prior cache against it
        loaded = load_state(
            configuration,
            BytesIO(payload),
            artifact,
            anchor,
            resource_budget=_budget(),
        )
        with pytest.raises(kernels.KernelError) as stale:
            backward(configuration, loaded.parameters, forward_result, target)

        # Then: the existing generation-bound cache contract rejects the replaced generation
        assert prior.parameter_generation_id != loaded.parameters.parameter_generation_id
        assert stale.value.code is kernels.KernelErrorCode.STALE_OR_MISSING_CACHE
