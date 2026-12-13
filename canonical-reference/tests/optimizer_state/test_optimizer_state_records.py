"""Optimizer-state record round trips and semantic corruption controls."""

from collections.abc import Mapping
from dataclasses import replace
from typing import cast

import numpy as np
import pytest

from kamerton_canonical.configuration import (
    ModelConfiguration,
    OptimizerConfiguration,
    OptimizerVariant,
    OptimizerVariantPayload,
)
from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.optimizer.state_persistence import (
    state_records as optimizer_state_records_module,
)
from kamerton_canonical.optimizer.update.core import OptimizerState, UpdateCohortAgeState
from kamerton_canonical.runner.artifacts.artifact_records import (
    optimizer_state_records,
    optimizer_state_tensors_from_records,
)
from kamerton_canonical.runner.optimizer_composition.optimizer_composition import create_state
from kamerton_canonical.tensorpack import TensorDType, TensorRecord
from tests.protocol.test_artifact_records import (
    _assert_immutable,
    _graph_configuration,
    _registry,
    _wire_round_trip,
)


def _optimizer_configuration(optimizer_variant: OptimizerVariant) -> OptimizerConfiguration:
    return OptimizerConfiguration(
        optimizer_variant=optimizer_variant,
        learning_rate=0.01,
        beta_one=0.9,
        beta_two=0.99,
        optimizer_epsilon=1.0e-8,
        weight_decay=0.01,
        variant_payload=OptimizerVariantPayload(),
    )


def _adamw32_state(configuration: ModelConfiguration) -> OptimizerState:
    return create_state(
        graph_configuration=configuration,
        optimizer_configuration=_optimizer_configuration("adamw32"),
        parameter_registry=_registry(configuration),
    )


def _assert_payloads_match(
    records: tuple[TensorRecord, ...], tensors: Mapping[str, np.ndarray]
) -> None:
    for record in records:
        tensor = tensors[record.name]
        _assert_immutable(tensor)
        if record.dtype is TensorDType.FP32:
            observed = tensor.astype("<f4", copy=False).tobytes(order="C")
        elif record.dtype is TensorDType.UINT64:
            observed = tensor.astype("<u8", copy=False).tobytes(order="C")
        else:
            assert record.dtype is TensorDType.UINT8
            observed = tensor.tobytes(order="C")
        assert observed == record.payload


def _replace_first_fp32_value(
    records: tuple[TensorRecord, ...], name_suffix: str, value: float
) -> tuple[TensorRecord, ...]:
    record_number = next(
        number for number, record in enumerate(records) if record.name.endswith(name_suffix)
    )
    record = records[record_number]
    assert record.dtype is TensorDType.FP32
    values = np.frombuffer(record.payload, dtype="<f4").copy()
    values[0] = np.float32(value)
    changed = list(records)
    changed[record_number] = replace(record, payload=values.tobytes(order="C"))
    return _wire_round_trip(tuple(changed))


class WhenOptimizerStateArtifactsRoundTrip:
    @pytest.mark.parametrize(
        "optimizer_variant",
        (
            pytest.param("adamw32", id="adamw32"),
            pytest.param("hybrid_blockwise_adamw8bit", id="hybrid-q8"),
        ),
    )
    def should_preserve_the_exact_stamped_storage_variant(
        self, optimizer_variant: OptimizerVariant
    ) -> None:
        # Given: fresh state for one exact optimizer storage variant
        configuration = _graph_configuration()
        parameters = _registry(configuration)
        state = create_state(
            graph_configuration=configuration,
            optimizer_configuration=_optimizer_configuration(optimizer_variant),
            parameter_registry=parameters,
        )

        # When: its authenticated records round-trip and decode
        decoded_records = _wire_round_trip(optimizer_state_records(configuration, state))
        tensors = optimizer_state_tensors_from_records(
            configuration, decoded_records, optimizer_variant=optimizer_variant
        )

        # Then: payload bytes, age state, and variant-specific q8 records remain exact
        _assert_payloads_match(decoded_records, tensors)
        assert tensors["optimizer_state.update_count"].shape == ()
        assert int(tensors["optimizer_state.update_count"].item()) == 0
        q8_names = [name for name in tensors if name.endswith(".moment_code")]
        assert bool(q8_names) is (optimizer_variant == "hybrid_blockwise_adamw8bit")


class WhenOptimizerStateRecordsAreSemanticallyCorrupt:
    def should_refuse_noncanonical_hybrid_zero_block_codes(self) -> None:
        # Given: an authenticated hybrid pack whose zero-scale first-moment block has a wrong code
        configuration = _graph_configuration()
        parameters = _registry(configuration)
        state = create_state(
            graph_configuration=configuration,
            optimizer_configuration=_optimizer_configuration("hybrid_blockwise_adamw8bit"),
            parameter_registry=parameters,
        )
        records = list(_wire_round_trip(optimizer_state_records(configuration, state)))
        record_number = next(
            number
            for number, record in enumerate(records)
            if record.name.endswith(".first_moment.moment_code")
        )
        corrupt_payload = bytearray(records[record_number].payload)
        corrupt_payload[0] = 0
        records[record_number] = replace(records[record_number], payload=bytes(corrupt_payload))
        decoded = _wire_round_trip(tuple(records))

        # When: the artifact mapper admits the authenticated but noncanonical q8 state
        # Then: it applies q8 semantic validation and refuses the wrong zero-block code
        with pytest.raises(CanonicalReferenceError, match="zero-scale block"):
            optimizer_state_tensors_from_records(
                configuration,
                decoded,
                optimizer_variant="hybrid_blockwise_adamw8bit",
            )

    def should_refuse_invalid_age_state_before_encoding(self) -> None:
        # Given: valid optimizer state with either an out-of-domain product or boolean count
        configuration = _graph_configuration()
        state = _adamw32_state(configuration)
        bad_product = replace(
            state,
            cohort_ages=replace(
                state.cohort_ages,
                first_beta_product=np.full(
                    state.cohort_ages.first_beta_product.shape, 1.25, dtype=np.float32
                ),
            ),
        )
        bad_count = replace(state, cohort_ages=replace(state.cohort_ages, update_count=True))

        # When: the state is mapped to TensorPack records
        # Then: both semantic violations refuse before records are returned
        with pytest.raises(CanonicalReferenceError, match="entries must be in"):
            optimizer_state_records(configuration, bad_product)
        with pytest.raises(CanonicalReferenceError, match="fit uint64"):
            optimizer_state_records(configuration, bad_count)

    @pytest.mark.parametrize(
        ("record_suffix", "value", "expected_error"),
        (
            pytest.param(".second_moment", -1.0, "nonnegative", id="negative-second-moment"),
            pytest.param(
                "optimizer_state.first_beta_product",
                1.25,
                "positive-zero values",
                id="beta-product-above-one",
            ),
            pytest.param(
                "optimizer_state.second_beta_product",
                -0.0,
                "positive-zero values",
                id="beta-product-negative-zero",
            ),
            pytest.param(".first_moment", float("nan"), "non-finite", id="nonfinite-moment"),
        ),
    )
    def should_refuse_invalid_decoded_fp32_optimizer_state(
        self, record_suffix: str, value: float, expected_error: str
    ) -> None:
        # Given: authenticated AdamW records with one semantically invalid fp32 state value
        configuration = _graph_configuration()
        state = create_state(
            graph_configuration=configuration,
            optimizer_configuration=_optimizer_configuration("adamw32"),
            parameter_registry=_registry(configuration),
        )
        records = optimizer_state_records(configuration, state)
        corrupt_records = _replace_first_fp32_value(records, record_suffix, value)

        # When: the mapper decodes and validates the complete optimizer inventory
        # Then: it rejects the invalid logical moment or cohort product
        with pytest.raises(CanonicalReferenceError, match=expected_error):
            optimizer_state_tensors_from_records(
                configuration, corrupt_records, optimizer_variant="adamw32"
            )

    def should_refuse_a_nonzero_hybrid_block_without_an_endpoint_code(self) -> None:
        # Given: fresh q8 records whose zero codes are paired with a forged nonzero scale
        configuration = _graph_configuration()
        state = create_state(
            graph_configuration=configuration,
            optimizer_configuration=_optimizer_configuration("hybrid_blockwise_adamw8bit"),
            parameter_registry=_registry(configuration),
        )
        records = optimizer_state_records(configuration, state)
        corrupt_records = _replace_first_fp32_value(records, ".first_moment.moment_scale", 1.0)

        # When: the mapper reconstructs the encoded q8 block
        # Then: codec semantic validation rejects the missing signed endpoint code
        with pytest.raises(CanonicalReferenceError, match="endpoint code"):
            optimizer_state_tensors_from_records(
                configuration,
                corrupt_records,
                optimizer_variant="hybrid_blockwise_adamw8bit",
            )

    def should_refuse_the_outer_state_and_nested_age_record(self) -> None:
        # Given: a valid state replaced in turn by foreign outer and nested domain objects
        configuration = _graph_configuration()
        state = _adamw32_state(configuration)
        foreign_state = cast(OptimizerState, object())
        foreign_ages = replace(state, cohort_ages=cast(UpdateCohortAgeState, object()))

        # When: each foreign object reaches the public artifact encoder
        # Then: exact domain-type admission rejects it before reading foreign attributes
        with pytest.raises(CanonicalReferenceError, match="exact OptimizerState"):
            optimizer_state_records(configuration, foreign_state)
        with pytest.raises(CanonicalReferenceError, match="wrong age record"):
            optimizer_state_records(configuration, foreign_ages)

    @pytest.mark.parametrize(
        ("corruption", "expected_error"),
        (
            pytest.param("wrong-shape", "NumPy tensor with shape", id="wrong-shape"),
            pytest.param("nonfinite", "finite fp32", id="nonfinite"),
            pytest.param("negative-zero", "positive zero", id="negative-zero"),
        ),
    )
    def should_refuse_the_invalid_first_beta_product(
        self, corruption: str, expected_error: str
    ) -> None:
        # Given: a valid age record with one invalid physical first-beta-product representation
        configuration = _graph_configuration()
        state = _adamw32_state(configuration)
        product = np.array(state.cohort_ages.first_beta_product, copy=True)
        if corruption == "wrong-shape":
            product = product[:-1]
        elif corruption == "nonfinite":
            product[0] = np.float32(np.nan)
        else:
            product[0] = np.float32(-0.0)
        malformed = replace(
            state, cohort_ages=replace(state.cohort_ages, first_beta_product=product)
        )

        # When: the public encoder validates the age tensors
        # Then: it refuses the exact shape, finite-value, or positive-zero violation
        with pytest.raises(CanonicalReferenceError, match=expected_error):
            optimizer_state_records(configuration, malformed)

    def should_refuse_before_interpreting_any_records(self) -> None:
        # Given: an optimizer variant outside the two stamped OPT-STATE-001 variants
        configuration = _graph_configuration()
        unsupported_variant = cast(OptimizerVariant, "foreign_optimizer")

        # When: the public decoder receives the unsupported outer variant
        # Then: it refuses before inferring a variant from record contents
        with pytest.raises(CanonicalReferenceError, match="outside OPT-STATE-001"):
            optimizer_state_tensors_from_records(
                configuration, (), optimizer_variant=unsupported_variant
            )

    @pytest.mark.parametrize(
        ("tensor_name", "tensor_dtype", "expected_error"),
        (
            pytest.param(
                "optimizer_state.update_count", TensorDType.UINT8, "uint8", id="uint8-source"
            ),
            pytest.param(
                "optimizer_state.first_beta_product",
                TensorDType.UINT64,
                "uint64",
                id="uint64-source",
            ),
            pytest.param(
                "optimizer_state.update_count",
                TensorDType.FP64,
                "unsupported optimizer-state",
                id="unsupported-dtype",
            ),
        ),
    )
    def should_refuse_incompatible_source_storage_before_encoding(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tensor_name: str,
        tensor_dtype: TensorDType,
        expected_error: str,
    ) -> None:
        # Given: a valid state but a substituted layout incompatible with its domain tensor
        configuration = _graph_configuration()
        state = _adamw32_state(configuration)
        shape = state.cohort_ages.first_beta_product.shape if "beta_product" in tensor_name else ()

        def invalid_layout(
            _parameter_plan: object, _variant: OptimizerVariant
        ) -> dict[str, tuple[TensorDType, tuple[int, ...]]]:
            return {tensor_name: (tensor_dtype, shape)}

        monkeypatch.setattr(
            optimizer_state_records_module, "optimizer_state_layout", invalid_layout
        )

        # When: the public encoder applies that invalid physical layout
        # Then: it refuses instead of silently casting or emitting an unsupported dtype
        with pytest.raises(CanonicalReferenceError, match=expected_error):
            optimizer_state_records(configuration, state)

    def should_refuse_an_unsupported_dtype_before_decoding(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: a valid fp64 TensorPack record and a substituted domain layout naming fp64
        configuration = _graph_configuration()
        record = TensorRecord(
            name="optimizer_state.update_count",
            dtype=TensorDType.FP64,
            shape=(),
            payload=np.asarray(0.0, dtype="<f8").tobytes(),
        )

        def invalid_layout(
            _parameter_plan: object, _variant: OptimizerVariant
        ) -> dict[str, tuple[TensorDType, tuple[int, ...]]]:
            return {record.name: (TensorDType.FP64, ())}

        monkeypatch.setattr(
            optimizer_state_records_module, "optimizer_state_layout", invalid_layout
        )

        # When: the public decoder maps the otherwise valid TensorPack record
        # Then: domain admission refuses the unsupported physical dtype
        with pytest.raises(CanonicalReferenceError, match="unsupported optimizer-state"):
            optimizer_state_tensors_from_records(
                configuration, _wire_round_trip((record,)), optimizer_variant="adamw32"
            )
