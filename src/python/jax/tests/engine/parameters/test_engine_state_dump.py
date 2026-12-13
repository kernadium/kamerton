"""Given/When/Then coverage for python_jax engine.dump_state."""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from io import BytesIO
from typing import cast

import numpy as np
import pytest
from kamerton_canonical.configuration import ConfigurationRecord, plan_parameter_shapes
from kamerton_python_test_support.tensorpack import MemoryStagedSink
from optimizer.step.optimizer_step_jax_test_support import registry_parameters

from engine.graph_test_support import (
    graph_configuration,
    initialize_graph_for_test,
    require_rocm_anchor,
)
from kamerton_jax._internal import jax_backend
from kamerton_jax.data_type import TensorView
from kamerton_jax.engine import (
    EngineStateArtifact,
    EngineStateDumpError,
    EngineStateDumpErrorCode,
    ParameterRegistry,
    dump_state,
)
from kamerton_jax.engine.parameters.state_dump import _stable_host_value
from kamerton_jax.tensorpack import (
    TensorDType,
    TensorPackResourceBudget,
    read_tensor_pack,
)


def _budget() -> TensorPackResourceBudget:
    return TensorPackResourceBudget(
        maximum_file_byte_count=1 << 20,
        maximum_tensor_count=64,
        maximum_total_payload_byte_count=1 << 18,
    )


def _capture_dump_error(action: Callable[[], object]) -> EngineStateDumpError:
    try:
        action()
    except EngineStateDumpError as error:
        return error
    raise AssertionError("expected engine.dump_state to refuse")


class WhenEngineStateDumpAuthenticatesItsInputs:
    def should_retain_exact_fp32_bits_when_the_private_host_snapshot_reads_cpu_storage(
        self,
    ) -> None:
        # Given: native admitted CPU storage including signed zero and a finite subnormal.
        descriptor = plan_parameter_shapes(graph_configuration().model_configuration)[0]
        words = np.resize(
            np.asarray((0x8000_0000, 0x0000_0001, 0x3F80_0000), dtype=np.uint32),
            descriptor.shape.checked_element_count,
        )
        values = words.view(np.float32).reshape(descriptor.shape.dimensions)
        view = jax_backend.admit_host_array(values)
        # When: the existing private dump capture reads actual storage, not a graph oracle.
        stable, payload = _stable_host_value(descriptor, view)
        # Then: little-endian bits are retained without casts, tolerances or GPU qualification.
        assert payload == words.astype("<u4", copy=False).tobytes()
        assert stable.dtype == np.dtype(np.float32)
        assert stable.shape == descriptor.shape.dimensions
        assert stable.view(np.uint32).tobytes() == words.tobytes()

    def should_refuse_configuration_before_inspecting_registry_or_destination(self) -> None:
        # Given: a foreign configuration, registry, and untouched create-once destination
        sink = MemoryStagedSink()

        # When: dump_state authenticates its inputs in dependency order
        error = _capture_dump_error(
            lambda: dump_state(
                cast(ConfigurationRecord, object()),
                cast(ParameterRegistry, object()),
                sink,
                resource_budget=_budget(),
            )
        )

        # Then: the stable typed refusal precedes any registry transfer or staging
        assert error.code is EngineStateDumpErrorCode.INVALID_CONFIGURATION
        assert sink.staging_open_count == 0
        assert sink.publish_count == 0

    def should_refuse_registry_before_opening_the_destination(self) -> None:
        # Given: one valid graph configuration and a foreign parameter registry
        sink = MemoryStagedSink()

        # When: dump_state authenticates the full engine-owned inventory
        error = _capture_dump_error(
            lambda: dump_state(
                graph_configuration(),
                cast(ParameterRegistry, object()),
                sink,
                resource_budget=_budget(),
            )
        )

        # Then: no foreign parameter or private destination state is exposed
        assert error.code is EngineStateDumpErrorCode.INVALID_PARAMETER_REGISTRY
        assert sink.staging_open_count == 0
        assert sink.publish_count == 0


@pytest.mark.rocm
class WhenEngineParameterStateIsDumpedOnRocm:
    @pytest.mark.parametrize("output_bias", (False, True), ids=("bias_free", "with_bias"))
    def should_publish_the_complete_exact_generation_when_state_is_valid(
        self,
        output_bias: bool,
    ) -> None:
        # Given: one initialized asymmetric GPU registry and a caller-owned bounded destination
        configuration = graph_configuration(output_bias=output_bias)
        assert configuration.execution_configuration.materialization_permission == "none"
        registry = initialize_graph_for_test(configuration, require_rocm_anchor())
        expected = registry_parameters(registry)
        sink = MemoryStagedSink()
        budget = _budget()

        # When: dump_state snapshots, verifies, and create-once publishes its TensorPack
        artifact = dump_state(configuration, registry, sink, resource_budget=budget)
        assert sink.published is not None
        records = read_tensor_pack(
            BytesIO(sink.published),
            expected_file_byte_count=artifact.byte_count,
            expected_sha256=artifact.sha256,
            resource_budget=budget,
        )

        # Then: artifact identity, inventory, shapes, dtypes, and little-endian bytes are exact
        plan = plan_parameter_shapes(configuration.model_configuration)
        descriptors = {descriptor.name.canonical_name: descriptor for descriptor in plan}
        assert type(artifact) is EngineStateArtifact
        assert artifact.parameter_generation_id == registry.parameter_generation_id
        assert artifact.byte_count == len(sink.published)
        assert artifact.sha256 == hashlib.sha256(sink.published).hexdigest()
        assert tuple(record.name for record in records) == tuple(sorted(expected))
        assert set(descriptors) == set(expected)
        for record in records:
            descriptor = descriptors[record.name]
            assert record.dtype is TensorDType.FP32
            assert record.shape == descriptor.shape.dimensions
            assert record.payload == expected[record.name].astype("<f4", copy=False).tobytes(
                order="C"
            )
        assert sink.publish_count == 1
        assert sink.abort_count == 0
        observed_after = registry_parameters(registry)
        assert all(
            observed_after[name].tobytes(order="C") == value.tobytes(order="C")
            for name, value in expected.items()
        )

    def should_refuse_changed_generation_before_opening_the_destination(self) -> None:
        # Given: valid GPU bytes whose private declared generation was hostilely replaced
        configuration = graph_configuration()
        registry = initialize_graph_for_test(configuration, require_rocm_anchor())
        object.__setattr__(registry, "_parameter_generation_id", "0" * 64)
        sink = MemoryStagedSink()

        # When: dump_state recomputes identity from its complete stable private snapshot
        error = _capture_dump_error(
            lambda: dump_state(configuration, registry, sink, resource_budget=_budget())
        )

        # Then: the mismatch publishes no bytes and never opens external staging
        assert error.code is EngineStateDumpErrorCode.PARAMETER_GENERATION_MISMATCH
        assert sink.staging_open_count == 0
        assert sink.published is None

    def should_refuse_nonfinite_captured_bytes_before_opening_the_destination(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: a valid GPU registry and an injected nonfinite result from explicit D2H capture
        configuration = graph_configuration()
        registry = initialize_graph_for_test(configuration, require_rocm_anchor())
        sink = MemoryStagedSink()

        def nonfinite_copy(view: TensorView) -> object:
            return np.full(view.descriptor.shape_dimensions, np.nan, dtype=np.float32)

        monkeypatch.setattr(jax_backend, "copy_to_host", nonfinite_copy)

        # When: dump_state validates private host bytes before creating record sources
        error = _capture_dump_error(
            lambda: dump_state(configuration, registry, sink, resource_budget=_budget())
        )

        # Then: nonfinite refusal occurs before any artifact byte is staged
        assert error.code is EngineStateDumpErrorCode.NONFINITE_VALUE
        assert sink.staging_open_count == 0
        assert sink.published is None

    def should_abort_failed_publication_and_allow_a_clean_retry(self) -> None:
        # Given: one stable GPU registry and a destination that rejects create-once publication
        configuration = graph_configuration()
        registry = initialize_graph_for_test(configuration, require_rocm_anchor())
        occupied = MemoryStagedSink(reject_publication=True)

        # When: shared TensorPack publication refuses and the same registry is retried
        error = _capture_dump_error(
            lambda: dump_state(configuration, registry, occupied, resource_budget=_budget())
        )
        retry = MemoryStagedSink()
        artifact = dump_state(configuration, registry, retry, resource_budget=_budget())

        # Then: the first stage is discarded and only the clean retry publishes exact state
        assert error.code is EngineStateDumpErrorCode.TENSORPACK_PUBLICATION_FAILED
        assert occupied.captured == []
        assert occupied.published is None
        assert occupied.abort_count == 1
        assert retry.published is not None
        assert artifact.parameter_generation_id == registry.parameter_generation_id
