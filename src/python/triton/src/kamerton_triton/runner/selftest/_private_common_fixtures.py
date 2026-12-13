"""Exact retained KATs through python_triton's actual host primitives and owned initializer."""

from typing import cast

from kamerton_canonical.configuration import decode_initialization_input
from kamerton_canonical.runner.protocol.artifact_identity import artifact_reference_from_document
from kamerton_canonical.runner.protocol.request_records import RequestedExecution
from kamerton_python_shared.initialization.normal_arrays import philox4x32_10_block

from kamerton_triton import data_type, engine, random_number_generation
from kamerton_triton._internal import forward_runtime
from kamerton_triton.data_type import ElementDataType

from ._private_fixture_inputs import JsonObject, PrivateFixtureInputs, require_fixture_execution
from ._private_fixture_records import KnownAnswerRun


def _scalar_answer(document: JsonObject) -> bytes:
    words = bytearray()
    for route_id in sorted(document["routes"], key=lambda value: value.encode("utf-8")):
        row = document["routes"][route_id]
        dtype = ElementDataType(row["destination_dtype"])
        for vector in row["vectors"]:
            bits = data_type.convert_scalar(int(vector["source_bits"], 16), dtype)
            words.extend(bits.to_bytes(dtype.byte_count, "little"))
    return bytes(words)


def _permutation_answer(document: JsonObject) -> bytes:
    output = bytearray()
    vectorized = bytearray()
    for vector in document["vectors"]:
        counter = random_number_generation.PhiloxBlock(
            *cast(
                tuple[int, int, int, int],
                tuple(int(word, 16) for word in vector["counter_words"]),
            )
        )
        low, high = (int(word, 16) for word in vector["key_words"])
        result = random_number_generation.philox4x32_10(counter, low, high)
        for word in result.as_tuple():
            output.extend(word.to_bytes(4, "little"))
        # Initial values consume the family's vectorized permutation.
        for word in philox4x32_10_block(counter.as_tuple(), (low, high)):
            vectorized.extend(word.to_bytes(4, "little"))
    # Disagreement reports both payloads, which cannot equal the retained answer.
    return bytes(output) if output == vectorized else bytes(output + vectorized)


def _normal_answer(inputs: PrivateFixtureInputs, document: JsonObject) -> bytes:
    retained = inputs.document(document["strict_math_sha256"])
    indexed = {row["id"]: row for row in retained["philox_sampler"]["cases"]}
    sampler = random_number_generation.StrictNormalSampler()
    output = bytearray()
    for vector in document["vectors"]:
        case = indexed[vector["case_id"]]
        if (vector["first_word_bits"], vector["second_word_bits"]) != (
            case["N"]["first_word_bits"],
            case["N"]["second_word_bits"],
        ):
            raise ValueError("normal fixture coordinates differ from authenticated pair words")
        bits = sampler.sample_bits(
            int(case["seed"], 16), case["matrix_ordinal"], int(case["element_index"], 16)
        )
        output.extend(bits.to_bytes(4, "little"))
    return bytes(output)


def _initialized_answer(
    inputs: PrivateFixtureInputs, document: JsonObject, execution: RequestedExecution
) -> bytes:
    configuration = inputs.configuration(
        artifact_reference_from_document(document["configuration"]),
        execution,
        initialization=True,
    )
    reference = artifact_reference_from_document(document["initialization_input"])
    seed = decode_initialization_input(
        inputs.read(reference),
        expected_byte_count=int(reference.byte_count),
        expected_sha256=reference.sha256,
    )
    anchor = forward_runtime.create_device_anchor()
    parameters = engine.initialize(
        configuration,
        engine.EngineDevice(anchor, forward_runtime.TorchEngineDeviceOperations()),
        initialization_input=seed,
    )
    payload, _artifact = engine.capture_state(configuration, parameters)
    return payload


def execute_common_fixture(
    inputs: PrivateFixtureInputs, fixture_id: str, execution: RequestedExecution
) -> KnownAnswerRun:
    """Expected bytes are authenticated only after the real production path executes."""
    require_fixture_execution(execution)
    row = next(row for row in inputs.inventory["common_rows"] if row["fixture_id"] == fixture_id)
    document = inputs.document(row["input_sha256"])
    if fixture_id == "dtype_scalar_conversion_kat":
        actual, primitive = _scalar_answer(document), "kamerton_triton.data_type.convert_scalar"
    elif fixture_id == "random_permutation_kat":
        actual, primitive = (
            _permutation_answer(document),
            "kamerton_triton.random_number_generation.philox4x32_10"
            "+kamerton_python_shared.initialization.normal_arrays.philox4x32_10_block",
        )
    elif fixture_id == "normal_random_numbers_kat":
        actual, primitive = (
            _normal_answer(inputs, document),
            "kamerton_triton.random_number_generation.StrictNormalSampler.sample_bits",
        )
    elif fixture_id == "initialization_kat":
        actual, primitive = (
            _initialized_answer(inputs, document, execution),
            "kamerton_triton.engine.initialize",
        )
    else:
        raise ValueError("private python_triton fixture execution does not invent a common row")
    return KnownAnswerRun(
        fixture_id,
        row["input_sha256"],
        primitive,
        actual,
        inputs.read(inputs.references[row["comparison"]["expected_sha256"]]),
    )
