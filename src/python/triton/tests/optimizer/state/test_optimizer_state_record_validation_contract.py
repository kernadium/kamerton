"""Given/When/Then differential proof that python_triton-owned state-record rules match the oracle.

Triton owns OPT-STATE-001 layout, TensorPack budget and persisted-value validation. The canonical
reference is imported here only as a test oracle, and every row also pins its expected decision
so the engine and the oracle cannot drift together unnoticed.
"""

import struct
from collections.abc import Callable

import pytest
from kamerton_canonical.configuration import (
    ParameterShapePlan as CanonicalParameterShapePlan,
)
from kamerton_canonical.configuration import (
    parse_configuration as parse_canonical_configuration,
)
from kamerton_canonical.configuration import (
    plan_parameter_shapes as plan_canonical_parameter_shapes,
)
from kamerton_canonical.configuration import (
    validate_configuration as validate_canonical_configuration,
)
from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.optimizer.state_persistence.state_records import (
    optimizer_state_layout,
    optimizer_state_tensors_from_records,
)
from kamerton_canonical.optimizer.state_persistence.state_resource_budget import (
    optimizer_state_resource_budget as oracle_resource_budget,
)
from kamerton_canonical.tensorpack import TensorDType as OracleDType
from kamerton_canonical.tensorpack import TensorRecord as OracleRecord

from kamerton_triton.configuration import (
    AdmittedConfiguration,
    OptimizerVariant,
    plan_parameter_shapes,
)
from kamerton_triton.data_type import ElementDataType
from kamerton_triton.optimizer import OptimizerStateError, OptimizerStateErrorCode
from kamerton_triton.optimizer.inventory import OptimizerStateInventory, build_state_inventory
from kamerton_triton.optimizer.state_record_validation import (
    UPDATE_COUNT_NAME,
    optimizer_state_resource_budget,
    state_record_layout,
    validate_state_records,
)
from kamerton_triton.tensorpack import ResourceBudget, TensorRecord, encode
from tests.optimizer.state.optimizer_state_test_support import (
    OptimizerFixtureSettings,
    optimizer_configuration,
)

type _Records = tuple[TensorRecord, ...]
type _Mutation = Callable[[_Records], _Records]

_ENCODE_BUDGET = ResourceBudget(1 << 30, 1 << 16, 1 << 29)
_Q8_BLOCK = 256
_PARTIAL_Q8 = OptimizerFixtureSettings(
    input_width=65, model_width=64, intermediate_width=1, output_width=1
)
_MULTI_BLOCK_Q8 = OptimizerFixtureSettings(
    input_width=65, model_width=64, intermediate_width=64, output_width=64, block_count=2
)


def _configuration(
    variant: OptimizerVariant, settings: OptimizerFixtureSettings
) -> tuple[AdmittedConfiguration, OptimizerStateInventory, CanonicalParameterShapePlan]:
    configuration = optimizer_configuration(variant, settings)
    inventory = build_state_inventory(
        configuration.model_configuration,
        plan_parameter_shapes(configuration.model_configuration),
        variant,
    )
    payload = configuration.serialize()
    oracle = validate_canonical_configuration(
        parse_canonical_configuration(
            payload,
            expected_byte_count=len(payload),
            expected_sha256=configuration.configuration_sha256,
        )
    )
    return configuration, inventory, plan_canonical_parameter_shapes(oracle.model_configuration)


def _fresh_records(inventory: OptimizerStateInventory) -> _Records:
    records = [
        TensorRecord(
            spec.canonical_name,
            spec.element_dtype,
            spec.shape.dimensions,
            spec.fill_storage_bits.to_bytes(spec.element_dtype.byte_count, "little")
            * spec.shape.checked_element_count,
        )
        for spec in inventory.tensor_specs()
    ]
    records.append(TensorRecord(UPDATE_COUNT_NAME, ElementDataType.UINT64, (), bytes(8)))
    return tuple(sorted(records, key=lambda record: record.name.encode("utf-8")))


def _trained_payload(record: TensorRecord) -> bytes:
    count = record.element_count
    words = {
        ".first_moment": 0.125,
        ".second_moment": 0.25,
        ".moment_scale": 0.5,
        "_beta_product": 0.5,
    }
    for suffix, value in words.items():
        if record.name.endswith(suffix):
            return struct.pack("<f", value) * count
    if record.name.endswith(".moment_code"):
        signed = record.name.endswith(".first_moment.moment_code")
        codes = bytearray((127 if signed else 0,) * count)
        codes[::_Q8_BLOCK] = bytes((255,)) * len(range(0, count, _Q8_BLOCK))
        return bytes(codes)
    return struct.pack("<Q", 7)


def _trained_records(inventory: OptimizerStateInventory) -> _Records:
    return tuple(
        TensorRecord(record.name, record.element_data_type, record.shape, _trained_payload(record))
        for record in _fresh_records(inventory)
    )


def _named(records: _Records, suffix: str, element_data_type: ElementDataType) -> int:
    return next(
        index
        for index, record in enumerate(records)
        if record.name.endswith(suffix) and record.element_data_type is element_data_type
    )


def _rewrite(
    records: _Records,
    suffix: str,
    element_data_type: ElementDataType,
    edit: Callable[[bytes], bytes],
) -> _Records:
    index = _named(records, suffix, element_data_type)
    record = records[index]
    changed = TensorRecord(
        record.name, record.element_data_type, record.shape, edit(record.payload)
    )
    return (*records[:index], changed, *records[index + 1 :])


def _word(bits: int, position: int = 0) -> Callable[[bytes], bytes]:
    return lambda payload: (
        payload[: position * 4] + struct.pack("<I", bits) + payload[position * 4 + 4 :]
    )


def _block_codes(code: int, block: int = 0) -> Callable[[bytes], bytes]:
    def edit(payload: bytes) -> bytes:
        start = block * _Q8_BLOCK
        stop = min(start + _Q8_BLOCK, len(payload))
        return payload[:start] + bytes((code,)) * (stop - start) + payload[stop:]

    return edit


def _missing(records: _Records) -> _Records:
    return records[1:]


def _extra(records: _Records) -> _Records:
    extra = TensorRecord("optimizer_state.extra", ElementDataType.FP32, (1,), bytes(4))
    return tuple(sorted((*records, extra), key=lambda record: record.name.encode("utf-8")))


def _reordered(records: _Records) -> _Records:
    return (records[1], records[0], *records[2:])


def _wrong_dtype(records: _Records) -> _Records:
    index = _named(records, ".first_moment", ElementDataType.FP32)
    record = records[index]
    changed = TensorRecord(record.name, ElementDataType.UINT32, record.shape, record.payload)
    return (*records[:index], changed, *records[index + 1 :])


def _wrong_shape(records: _Records) -> _Records:
    index = _named(records, ".first_moment", ElementDataType.FP32)
    record = records[index]
    count = record.element_count
    shape = (1, count) if len(record.shape) == 1 else (count,)
    changed = TensorRecord(record.name, record.element_data_type, shape, record.payload)
    return (*records[:index], changed, *records[index + 1 :])


_FP32 = ElementDataType.FP32
_UINT8 = ElementDataType.UINT8
_ADAMW = (OptimizerVariant.ADAMW32, OptimizerFixtureSettings())
_Q8 = (OptimizerVariant.HYBRID_BLOCKWISE_ADAMW8BIT, _PARTIAL_Q8)
_LAST_Q8_BLOCK = 16  # derived: 64 * 65 = 4160 codes span 17 blocks; the last holds 64 codes.


def _engine_accepts(inventory: OptimizerStateInventory, records: _Records) -> bool:
    try:
        validate_state_records(inventory, records)
    except OptimizerStateError as error:
        assert error.code is OptimizerStateErrorCode.INVALID_ARTIFACT
        return False
    return True


def _oracle_accepts(
    plan: CanonicalParameterShapePlan, variant: OptimizerVariant, records: _Records
) -> bool:
    oracle_records = tuple(
        OracleRecord(
            name=record.name,
            dtype=OracleDType[record.element_data_type.name],
            shape=record.shape,
            payload=record.payload,
        )
        for record in records
    )
    try:
        optimizer_state_tensors_from_records(plan, oracle_records, optimizer_variant=variant.value)
    except CanonicalReferenceError:
        return False
    return True


class WhenTheEngineStateLayoutIsComparedWithTheOracle:
    @pytest.mark.parametrize(
        ("variant", "settings"),
        (
            pytest.param(OptimizerVariant.ADAMW32, OptimizerFixtureSettings(), id="adamw32"),
            pytest.param(
                OptimizerVariant.ADAMW32,
                OptimizerFixtureSettings(block_count=3, output_bias=False),
                id="adamw32_three_blocks_biasless",
            ),
            pytest.param(
                OptimizerVariant.HYBRID_BLOCKWISE_ADAMW8BIT, _PARTIAL_Q8, id="q8_partial_block"
            ),
            pytest.param(
                OptimizerVariant.HYBRID_BLOCKWISE_ADAMW8BIT,
                _MULTI_BLOCK_Q8,
                id="q8_two_graph_blocks",
            ),
        ),
    )
    def should_match_the_oracle_layout_and_exact_encoded_budget(
        self, variant: OptimizerVariant, settings: OptimizerFixtureSettings
    ) -> None:
        # Given: one admitted configuration, its engine inventory and the oracle plan
        _configuration_record, inventory, plan = _configuration(variant, settings)

        # When: the engine layout and budget are derived without any canonical implementation
        layout = state_record_layout(inventory)
        budget = optimizer_state_resource_budget(inventory)
        oracle_layout = optimizer_state_layout(plan, variant.value)
        oracle_budget = oracle_resource_budget(plan, variant.value)
        encoded = encode(_fresh_records(inventory), _ENCODE_BUDGET)

        # Then: names, dtypes, shapes and every budget field agree, and the budget is exact
        assert [(name, dtype.name, shape) for name, dtype, shape in layout] == sorted(
            ((name, dtype.name, shape) for name, (dtype, shape) in oracle_layout.items()),
            key=lambda entry: entry[0].encode("utf-8"),
        )
        assert (
            budget.maximum_file_bytes,
            budget.maximum_tensor_count,
            budget.maximum_total_payload_bytes,
        ) == (
            oracle_budget.maximum_file_byte_count,
            oracle_budget.maximum_tensor_count,
            oracle_budget.maximum_total_payload_byte_count,
        )
        assert len(encoded) == budget.maximum_file_bytes


class WhenPersistedStateRecordsAreValidated:
    @pytest.mark.parametrize(
        ("variant", "settings", "trained", "mutation", "accepted"),
        (
            pytest.param(*_ADAMW, False, lambda records: records, True, id="adamw32_fresh"),
            pytest.param(*_ADAMW, True, lambda records: records, True, id="adamw32_trained"),
            pytest.param(*_Q8, False, lambda records: records, True, id="q8_fresh"),
            pytest.param(*_Q8, True, lambda records: records, True, id="q8_trained"),
            pytest.param(*_ADAMW, True, _missing, False, id="missing_record"),
            pytest.param(*_ADAMW, True, _extra, False, id="extra_record"),
            pytest.param(*_ADAMW, True, _reordered, False, id="reordered_records"),
            pytest.param(*_ADAMW, True, _wrong_dtype, False, id="wrong_dtype"),
            pytest.param(*_ADAMW, True, _wrong_shape, False, id="wrong_shape"),
            pytest.param(
                *_ADAMW,
                True,
                lambda records: _rewrite(records, ".first_moment", _FP32, _word(0x7FC0_0000)),
                False,
                id="nan_first_moment",
            ),
            pytest.param(
                *_ADAMW,
                True,
                lambda records: _rewrite(records, ".first_moment", _FP32, _word(0xBF00_0000)),
                True,
                id="negative_first_moment",
            ),
            pytest.param(
                *_ADAMW,
                True,
                lambda records: _rewrite(records, ".second_moment", _FP32, _word(0xBF00_0000)),
                False,
                id="negative_second_moment",
            ),
            pytest.param(
                *_ADAMW,
                True,
                lambda records: _rewrite(records, ".second_moment", _FP32, _word(0x8000_0000)),
                True,
                id="negative_zero_second_moment",
            ),
            pytest.param(
                *_ADAMW,
                True,
                lambda records: _rewrite(records, "first_beta_product", _FP32, _word(0x3FC0_0000)),
                False,
                id="beta_product_above_one",
            ),
            pytest.param(
                *_ADAMW,
                True,
                lambda records: _rewrite(records, "second_beta_product", _FP32, _word(0x8000_0000)),
                False,
                id="beta_product_negative_zero",
            ),
            pytest.param(
                *_ADAMW,
                True,
                lambda records: _rewrite(records, "first_beta_product", _FP32, _word(0xBF00_0000)),
                False,
                id="beta_product_negative",
            ),
            pytest.param(
                *_ADAMW,
                True,
                lambda records: _rewrite(records, "first_beta_product", _FP32, _word(0x0000_0000)),
                True,
                id="beta_product_positive_zero",
            ),
            pytest.param(
                *_ADAMW,
                True,
                lambda records: _rewrite(records, "first_beta_product", _FP32, _word(0x3F80_0000)),
                True,
                id="beta_product_one",
            ),
            pytest.param(
                *_Q8,
                True,
                lambda records: _rewrite(
                    records, ".first_moment.moment_scale", _FP32, _word(0x7F80_0000)
                ),
                False,
                id="q8_infinite_scale",
            ),
            pytest.param(
                *_Q8,
                True,
                lambda records: _rewrite(
                    records, ".second_moment.moment_scale", _FP32, _word(0xBF00_0000)
                ),
                False,
                id="q8_negative_scale",
            ),
            pytest.param(
                *_Q8,
                True,
                lambda records: _rewrite(
                    records, ".first_moment.moment_scale", _FP32, _word(0x8000_0000)
                ),
                False,
                id="q8_negative_zero_scale",
            ),
            pytest.param(
                *_Q8,
                False,
                lambda records: _rewrite(
                    records, ".first_moment.moment_code", _UINT8, _block_codes(5)
                ),
                False,
                id="q8_zero_scale_nonzero_signed_code",
            ),
            pytest.param(
                *_Q8,
                False,
                lambda records: _rewrite(
                    records, ".second_moment.moment_code", _UINT8, _block_codes(1, _LAST_Q8_BLOCK)
                ),
                False,
                id="q8_zero_scale_partial_block_nonzero_code",
            ),
            pytest.param(
                *_Q8,
                True,
                lambda records: _rewrite(
                    records, ".first_moment.moment_code", _UINT8, _block_codes(100)
                ),
                False,
                id="q8_signed_block_without_endpoint",
            ),
            pytest.param(
                *_Q8,
                True,
                lambda records: _rewrite(
                    records, ".first_moment.moment_code", _UINT8, _block_codes(0)
                ),
                True,
                id="q8_signed_block_with_low_endpoint",
            ),
            pytest.param(
                *_Q8,
                True,
                lambda records: _rewrite(
                    records, ".second_moment.moment_code", _UINT8, _block_codes(7, _LAST_Q8_BLOCK)
                ),
                False,
                id="q8_unsigned_partial_block_without_endpoint",
            ),
        ),
    )
    def should_decide_exactly_like_the_oracle_when_one_rule_is_exercised(
        self,
        variant: OptimizerVariant,
        settings: OptimizerFixtureSettings,
        trained: bool,
        mutation: _Mutation,
        accepted: bool,
    ) -> None:
        # Given: a fresh or trained valid state with at most one deliberate rule change
        _configuration_record, inventory, plan = _configuration(variant, settings)
        base = _trained_records(inventory) if trained else _fresh_records(inventory)
        records = mutation(base)

        # When: the engine and the canonical oracle decide the same records
        engine = _engine_accepts(inventory, records)
        oracle = _oracle_accepts(plan, variant, records)

        # Then: both reach the pinned decision, so Triton validation is neither weaker nor stricter
        assert (engine, oracle) == (accepted, accepted)
