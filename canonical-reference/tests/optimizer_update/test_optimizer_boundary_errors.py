"""Exact error translation checks at optimizer/data-type delegation boundaries."""

from copy import replace
from io import BytesIO
from typing import BinaryIO

import numpy as np
import pytest

from kamerton_canonical.configuration import (
    ModelConfiguration,
    OptimizerConfiguration,
    OptimizerVariant,
    OptimizerVariantPayload,
    plan_parameter_shapes,
)
from kamerton_canonical.data_type import DataTypeError, FloatTensor, require_finite
from kamerton_canonical.engine import GradientRegistry, initialize_parameters
from kamerton_canonical.optimizer.cohorts import ALL_COHORTS_ACTIVE
from kamerton_canonical.optimizer.ports import (
    OptimizerError,
    optimizer_parameter_specifications,
)
from kamerton_canonical.optimizer.state_persistence import state_streaming as streaming_core
from kamerton_canonical.optimizer.state_persistence import storage as optimizer_storage
from kamerton_canonical.optimizer.state_persistence.state_artifact import (
    MAXIMUM_REGISTERED_OPTIMIZER_STATE_DESCRIPTOR_BYTE_COUNT,
)
from kamerton_canonical.optimizer.state_persistence.state_streaming import (
    OptimizerStateArtifactSources,
)
from kamerton_canonical.optimizer.update import core as optimizer_module
from kamerton_canonical.optimizer.update import update as optimizer_update
from kamerton_canonical.optimizer.update.core import OptimizerStepRequest
from kamerton_canonical.optimizer.update.transaction_generation import OptimizerOnlyContext
from kamerton_canonical.runner.optimizer_composition.optimizer_registry_adapter import (
    canonical_optimizer_parameter_registry_port,
)
from tests.configuration.configuration_authority_support import authenticated_initialization_input


def _graph(*, width: int = 2) -> ModelConfiguration:
    return ModelConfiguration(
        input_width=width,
        model_width=width,
        intermediate_width=width,
        block_count=1,
        output_width=1,
        rms_epsilon=1.0e-6,
        output_bias=True,
    )


def _optimizer(variant: OptimizerVariant = "adamw32") -> OptimizerConfiguration:
    return OptimizerConfiguration(
        optimizer_variant=variant,
        learning_rate=0.01,
        beta_one=0.9,
        beta_two=0.999,
        optimizer_epsilon=1.0e-8,
        weight_decay=0.1,
        variant_payload=OptimizerVariantPayload(),
    )


def _assert_data_type_cause(error: pytest.ExceptionInfo[OptimizerError]) -> None:
    assert type(error.value) is OptimizerError
    assert type(error.value.__cause__) is DataTypeError


class WhenAnOptimizerStateAgeHasTheWrongDataType:
    def should_raise_the_exact_public_optimizer_error_with_the_owned_cause(self) -> None:
        # Given: a valid state whose first cohort-product vector is replaced by fp64
        graph = _graph()
        configuration = _optimizer()
        port = canonical_optimizer_parameter_registry_port()
        parameter_plan = plan_parameter_shapes(graph)
        parameters = initialize_parameters(graph, authenticated_initialization_input())
        state = optimizer_module.create_state(
            parameter_plan=parameter_plan,
            optimizer_configuration=configuration,
            parameter_registry=parameters,
            parameter_registry_port=port,
        )
        invalid_state = replace(
            state,
            cohort_ages=replace(
                state.cohort_ages,
                first_beta_product=state.cohort_ages.first_beta_product.astype(np.float64),
            ),
        )

        # When: the public optimizer state boundary validates the candidate
        with pytest.raises(OptimizerError, match="first_beta_product") as error:
            optimizer_module.validate_optimizer_state(
                parameter_plan=parameter_plan,
                optimizer_configuration=configuration,
                parameter_registry=parameters,
                optimizer_state=invalid_state,
                parameter_registry_port=port,
            )

        # Then: the optimizer translates, chains, and owns the public refusal
        _assert_data_type_cause(error)


class WhenUpdateArithmeticProducesADataTypeRefusal:
    def should_translate_it_at_the_public_apply_boundary(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: a valid request and a poisoned first update-rounding operation
        graph = _graph()
        configuration = _optimizer()
        port = canonical_optimizer_parameter_registry_port()
        parameter_plan = plan_parameter_shapes(graph)
        parameters = initialize_parameters(graph, authenticated_initialization_input())
        state = optimizer_module.create_state(
            parameter_plan=parameter_plan,
            optimizer_configuration=configuration,
            parameter_registry=parameters,
            parameter_registry_port=port,
        )
        gradients = {name: np.ones_like(value) for name, value in parameters.items()}

        def reject_update(value: FloatTensor, role: str) -> None:
            if role == "first bias correction":
                raise DataTypeError("poison update arithmetic")
            require_finite(value, role)

        monkeypatch.setattr(optimizer_update, "require_finite", reject_update)

        # When: the public optimizer applies the candidate step
        with pytest.raises(OptimizerError, match="poison update arithmetic") as error:
            optimizer_module.apply_step(
                parameter_plan=parameter_plan,
                optimizer_configuration=configuration,
                request=OptimizerStepRequest(
                    phase_context=OptimizerOnlyContext(),
                    parameter_registry=parameters,
                    gradient_registry=GradientRegistry(
                        entries=gradients,
                        source_parameter_generation_id=state.parameter_generation_id,
                    ),
                    optimizer_state=state,
                    freeze_selection=ALL_COHORTS_ACTIVE,
                ),
                parameter_registry_port=port,
            )

        # Then: data-type details remain the chained cause, not the public error type
        _assert_data_type_cause(error)

    def should_translate_real_finite_gradient_square_overflow(self) -> None:
        # Given: finite fp32 gradients whose canonical fp32 square overflows to infinity
        graph = _graph()
        configuration = _optimizer()
        port = canonical_optimizer_parameter_registry_port()
        parameter_plan = plan_parameter_shapes(graph)
        parameters = initialize_parameters(graph, authenticated_initialization_input())
        state = optimizer_module.create_state(
            parameter_plan=parameter_plan,
            optimizer_configuration=configuration,
            parameter_registry=parameters,
            parameter_registry_port=port,
        )
        maximum = np.float32(np.finfo(np.float32).max)
        gradients = {
            name: np.full(value.shape, maximum, dtype=np.float32)
            for name, value in parameters.items()
        }

        # When: real AdamW update arithmetic computes gradient squared in fp32
        with pytest.raises(OptimizerError, match="gradient square") as error:
            optimizer_module.apply_step(
                parameter_plan=parameter_plan,
                optimizer_configuration=configuration,
                request=OptimizerStepRequest(
                    phase_context=OptimizerOnlyContext(),
                    parameter_registry=parameters,
                    gradient_registry=GradientRegistry(
                        entries=gradients,
                        source_parameter_generation_id=state.parameter_generation_id,
                    ),
                    optimizer_state=state,
                    freeze_selection=ALL_COHORTS_ACTIVE,
                ),
                parameter_registry_port=port,
            )

        # Then: the exact public optimizer type chains the numerical owner's refusal
        _assert_data_type_cause(error)


class WhenFp32OptimizerStorageReceivesTheWrongDataType:
    def should_translate_it_at_the_storage_boundary(self) -> None:
        # Given: complete logical moment maps with one fp64 tensor
        graph = _graph()
        parameter_plan = plan_parameter_shapes(graph)
        specifications = optimizer_parameter_specifications(parameter_plan)
        first = {spec.name: np.zeros(spec.shape, dtype=np.float32) for spec in specifications}
        second = {spec.name: np.zeros(spec.shape, dtype=np.float32) for spec in specifications}
        first[specifications[0].name] = first[specifications[0].name].astype(np.float64)

        # When: the public storage operation validates the maps
        with pytest.raises(OptimizerError, match="first_moment") as error:
            optimizer_storage.store_payload(
                parameter_plan=parameter_plan,
                optimizer_variant="adamw32",
                first_moment=first,
                second_moment=second,
            )

        # Then: storage preserves the owned data-type error as the exact cause
        _assert_data_type_cause(error)


class WhenQ8OptimizerStorageProducesADataTypeRefusal:
    def should_translate_it_at_the_storage_boundary(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # Given: a valid q8 payload whose decoded finite-value check is poisoned
        graph = _graph(width=64)
        configuration = _optimizer("hybrid_blockwise_adamw8bit")
        port = canonical_optimizer_parameter_registry_port()
        parameter_plan = plan_parameter_shapes(graph)
        parameters = initialize_parameters(graph, authenticated_initialization_input())
        state = optimizer_module.create_state(
            parameter_plan=parameter_plan,
            optimizer_configuration=configuration,
            parameter_registry=parameters,
            parameter_registry_port=port,
        )

        def reject_decoded(_value: FloatTensor, role: str) -> None:
            raise DataTypeError(f"poison q8 {role}")

        monkeypatch.setattr(optimizer_storage, "require_finite", reject_decoded)

        # When: the persisted storage payload is decoded through its public boundary
        with pytest.raises(OptimizerError, match="poison q8") as error:
            optimizer_storage.validate_and_decode_payload(
                parameter_plan=parameter_plan,
                optimizer_variant=configuration.optimizer_variant,
                payload=state.payload,
            )

        # Then: the optimizer/storage facade owns the refusal and retains its cause
        _assert_data_type_cause(error)


class _MemorySource:
    def __init__(
        self,
        payload: bytes,
        *,
        declared_byte_count: int | None = None,
        empty_reads: bool = False,
        open_failure: bool = False,
    ) -> None:
        self.payload = payload
        self.byte_count = len(payload) if declared_byte_count is None else declared_byte_count
        self.empty_reads = empty_reads
        self.open_failure = open_failure
        self.closed = False

    def open_source(self) -> BinaryIO:
        if self.open_failure:
            raise OSError("injected source-open failure")
        if self.empty_reads:
            return _EmptyReadStream(self.payload)
        return BytesIO(self.payload)

    def close(self) -> None:
        self.closed = True


class _EmptyReadStream(BytesIO):
    def read(self, size: int | None = -1) -> bytes:
        del size
        return b""


class _NoProgressSink:
    def write(self, payload: bytes | bytearray | memoryview, /) -> int:
        del payload
        return 0

    def close(self) -> None:
        pass


class WhenStreamedArtifactPortsReceiveForeignValues:
    def should_refuse_a_non_source_object(self) -> None:
        # Given: an object that does not implement the bounded source port
        # When: source admission authenticates the port
        # Then: it refuses before reading any extent
        with pytest.raises(OptimizerError, match="must implement"):
            streaming_core._source(object(), "test source")

    def should_refuse_a_source_with_a_nonpositive_extent(self) -> None:
        # Given: a structurally valid source whose declared extent is zero
        source = _MemorySource(b"x", declared_byte_count=0)
        # When: source admission authenticates its unsigned-u64 extent
        # Then: it refuses without opening the source
        with pytest.raises(OptimizerError, match="positive unsigned u64"):
            streaming_core._source(source, "test source")

    def should_return_no_cleanups_for_a_foreign_source_set(self) -> None:
        # Given: an object outside the exact artifact-source record
        # When: best-effort cleanup discovery examines it
        cleanups = streaming_core._artifact_source_cleanups(object())
        # Then: no foreign callback is invoked or retained
        assert cleanups == ()

    def should_skip_missing_fields_on_an_incomplete_exact_source_set(self) -> None:
        # Given: an exact source-set instance forged without any fields
        incomplete = object.__new__(OptimizerStateArtifactSources)
        # When: cleanup discovery scans its two known slots
        cleanups = streaming_core._artifact_source_cleanups(incomplete)
        # Then: missing fields cannot prevent best-effort discovery completion
        assert cleanups == ()

    def should_deduplicate_aliasing_source_cleanups(self) -> None:
        # Given: both source roles aliasing the same operation-lifetime source
        source = _MemorySource(b"x")
        sources = OptimizerStateArtifactSources(
            descriptor_bytes=b"x",
            state_tensorpack_source=source,
            neuron_reset_generation_ledger_source=source,
        )
        # When: cleanup discovery walks both roles
        cleanups = streaming_core._artifact_source_cleanups(sources)
        # Then: the shared source is closed exactly once
        assert len(cleanups) == 1

    def should_refuse_a_foreign_source_set_snapshot(self) -> None:
        # Given: an object outside the exact source-set record
        # When: load attempts to snapshot it
        # Then: foreign runtime types refuse before field access
        with pytest.raises(OptimizerError, match="exact OptimizerStateArtifactSources"):
            streaming_core._snapshot_sources(object())

    def should_translate_an_incomplete_exact_source_set_snapshot(self) -> None:
        # Given: an exact source-set instance forged without mandatory slots
        incomplete = object.__new__(OptimizerStateArtifactSources)
        # When: a defensive snapshot is attempted
        # Then: incomplete state is translated to the optimizer boundary
        with pytest.raises(OptimizerError, match="complete OptimizerStateArtifactSources"):
            streaming_core._snapshot_sources(incomplete)


class WhenTinyStreamLeavesViolateProgressOrExtent:
    def should_refuse_a_sink_that_makes_no_forward_progress(self) -> None:
        # Given: a sink that accepts a call but reports zero bytes written
        # When: exact write completion is required
        # Then: the loop refuses rather than spinning
        with pytest.raises(OptimizerError, match="no forward progress"):
            streaming_core._write_all(_NoProgressSink(), b"x")

    def should_refuse_a_descriptor_extent_above_its_fixed_cap(self) -> None:
        # Given: a source declaring one byte above the descriptor cap
        source = _MemorySource(
            b"x",
            declared_byte_count=MAXIMUM_REGISTERED_OPTIMIZER_STATE_DESCRIPTOR_BYTE_COUNT + 1,
            open_failure=True,
        )
        # When: bounded descriptor reading authenticates its extent
        # Then: it refuses before opening the source
        with pytest.raises(OptimizerError, match="authenticated registered metadata cap"):
            streaming_core._read_descriptor(source)

    @pytest.mark.parametrize(
        ("payload", "empty_reads", "message"),
        [
            pytest.param(b"x", True, "violates its exact byte count", id="no-read-progress"),
            pytest.param(b"xy", False, "beyond its authenticated extent", id="hidden-byte"),
        ],
    )
    def should_refuse_descriptor_sources_that_break_exact_extent(
        self, payload: bytes, empty_reads: bool, message: str
    ) -> None:
        # Given: a source that either stalls or hides bytes behind a one-byte extent
        source = _MemorySource(payload, declared_byte_count=1, empty_reads=empty_reads)
        # When: bounded descriptor reading authenticates the declared extent
        # Then: exact extent enforcement refuses the malformed source without looping
        with pytest.raises(OptimizerError, match=message):
            streaming_core._read_descriptor(source)
