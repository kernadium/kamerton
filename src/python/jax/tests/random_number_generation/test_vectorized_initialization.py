"""Given/When/Then identity of the family's whole-matrix initialization with the scalar path."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from kamerton_canonical.configuration import (
    ModelConfiguration,
    decode_initialization_input,
    parse_configuration,
    plan_parameter_shapes,
    validate_configuration,
)
from kamerton_canonical.tensorpack import (
    TensorDType,
    TensorPackResourceBudget,
    TensorRecord,
    encode_tensor_records,
)
from kamerton_python_shared import random_number_generation
from kamerton_python_shared.initialization import normal_arrays
from kamerton_python_shared.initialization.values import (
    HostMaterializationError,
    HostParameter,
    materialize_host_parameters,
)
from kamerton_python_shared.random_known_answer_payloads import (
    Permutation,
    permutation_known_answer_payload,
)
from kamerton_python_shared.selftest import known_answers
from numpy.typing import NDArray

_ROOT = Path(__file__).resolve().parents[5]
_FIXTURES = _ROOT / "tests/conformance/selftest-fixtures"
_BUDGET = TensorPackResourceBudget(
    maximum_file_byte_count=1 << 24,
    maximum_tensor_count=1 << 10,
    maximum_total_payload_byte_count=1 << 24,
)
# The retained common initialization answer (tests/conformance/selftest-fixtures, 2a golden).
_GOLDEN_INITIAL_WEIGHTS_SHA256 = "33a4695b8b36d1f876c782232ae75c87e19ea02330282ccf6c7586d47a8c74d7"


def _model(widths: tuple[int, int, int, int, int], output_bias: bool) -> ModelConfiguration:
    input_width, model_width, intermediate_width, block_count, output_width = widths
    return ModelConfiguration(
        input_width=input_width,
        model_width=model_width,
        intermediate_width=intermediate_width,
        block_count=block_count,
        output_width=output_width,
        output_bias=output_bias,
        rms_epsilon=1.0e-5,
    )


def _scalar_sampler() -> Callable[[int, int, int], int]:
    """The per-element doorway sampler that was the family's only path before vectorization."""
    normal_math = random_number_generation.CanonicalNormalMath()

    def sample(key: int, ordinal: int, element: int) -> int:
        return random_number_generation.binary32_bits(
            random_number_generation.normal_conversion(
                key=key,
                random_matrix_ordinal=ordinal,
                element_index=element,
                normal_math=normal_math,
            )
        )

    return sample


def _tensorpack(parameters: tuple[HostParameter, ...]) -> bytes:
    return encode_tensor_records(
        (
            TensorRecord(
                name=parameter.descriptor.name.canonical_name,
                dtype=TensorDType.FP32,
                shape=parameter.descriptor.shape.dimensions,
                payload=parameter.payload_bytes,
            )
            for parameter in parameters
        ),
        _BUDGET,
    )


def _both_tensorpacks(model: ModelConfiguration, seed: int) -> tuple[bytes, bytes]:
    plan = plan_parameter_shapes(model)
    vectorized = materialize_host_parameters(model, plan, seed)
    scalar = materialize_host_parameters(model, plan, seed, sample_bits=_scalar_sampler())
    return _tensorpack(vectorized), _tensorpack(scalar)


def _fixture_object(digest: str) -> bytes:
    payload = (_FIXTURES / "objects/sha256" / digest[:2] / digest).read_bytes()
    assert hashlib.sha256(payload).hexdigest() == digest
    return payload


def _common_row(fixture_id: str) -> dict[str, Any]:
    manifest = json.loads((_FIXTURES / "manifest.json").read_bytes())
    row: dict[str, Any] = next(
        row for row in manifest["common_rows"] if row["fixture_id"] == fixture_id
    )
    return row


class WhenWholeMatricesAreInitialized:
    @pytest.mark.parametrize(
        "widths,output_bias,seed",
        (
            pytest.param((1, 1, 1, 1, 1), True, 0, id="one-wide-seed-zero"),
            pytest.param((3, 5, 7, 2, 2), True, 0xFFFF_FFFF_FFFF_FFFF, id="biased-maximum-seed"),
            pytest.param((4, 8, 16, 3, 3), False, 12_345, id="biasless-three-blocks"),
            pytest.param((16, 24, 40, 2, 5), True, 0x1234_5678_9ABC_DEF0, id="wider-blocks"),
        ),
    )
    def should_write_the_scalar_path_tensorpack_bytes_for_every_block_type(
        self, widths: tuple[int, int, int, int, int], output_bias: bool, seed: int
    ) -> None:
        # Given: a model with input, up, gate, down and output matrices, scales and biases.
        model = _model(widths, output_bias)
        # When: the vectorized default and the retained scalar doorway path initialize it.
        vectorized, scalar = _both_tensorpacks(model, seed)
        # Then: both complete initial-weights TensorPacks are byte-identical.
        assert vectorized == scalar

    def should_reproduce_the_retained_golden_when_the_common_fixture_initializes(self) -> None:
        # Given: the retained common initialization fixture's configuration and seed.
        row = _common_row("initialization_kat")
        document = json.loads(_fixture_object(row["input_sha256"]))
        source, seed_source = document["configuration"], document["initialization_input"]
        configuration = validate_configuration(
            parse_configuration(
                _fixture_object(source["sha256"]),
                expected_byte_count=int(source["byte_count"]),
                expected_sha256=source["sha256"],
            )
        ).model_configuration
        seed = decode_initialization_input(
            _fixture_object(seed_source["sha256"]),
            expected_byte_count=int(seed_source["byte_count"]),
            expected_sha256=seed_source["sha256"],
        ).parameter_seed
        # When: the vectorized default materializes and encodes its initial weights.
        plan = plan_parameter_shapes(configuration)
        digest = hashlib.sha256(
            _tensorpack(materialize_host_parameters(configuration, plan, seed))
        ).hexdigest()
        # Then: the TensorPack is the retained golden answer.
        assert digest == row["comparison"]["expected_sha256"] == _GOLDEN_INITIAL_WEIGHTS_SHA256

    def should_differ_from_the_scalar_path_when_one_vectorized_bit_is_planted(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: a vectorized product that flips the lowest bit of one element.
        original = normal_arrays.scaled_binary32_bits

        def planted(normal_bits: NDArray[np.uint32], scale_bits: int) -> NDArray[np.uint32]:
            result = original(normal_bits, scale_bits)
            result[result.size // 2] ^= 1
            return result

        monkeypatch.setattr(normal_arrays, "scaled_binary32_bits", planted)
        # When: both paths initialize the same model.
        vectorized, scalar = _both_tensorpacks(_model((3, 5, 7, 2, 2), True), 7)
        # Then: the identity comparison observes the planted change.
        assert vectorized != scalar


class WhenOfficialPhiloxVectorsRun:
    @pytest.mark.parametrize(
        "permutation",
        (
            pytest.param(random_number_generation.philox4x32_10, id="scalar-doorway"),
            pytest.param(normal_arrays.philox4x32_10_block, id="vectorized-family"),
        ),
    )
    def should_return_the_retained_answer_through_each_consumed_implementation(
        self, permutation: Permutation
    ) -> None:
        # Given: the three official Random123 Philox4x32-10 vectors and their retained answer.
        row = _common_row("random_permutation_kat")
        document = json.loads(_fixture_object(row["input_sha256"]))
        # When: one implementation permutes every vector.
        observed = permutation_known_answer_payload(document, permutation)
        # Then: its words are the retained official answer bytes.
        assert observed == _fixture_object(row["comparison"]["expected_sha256"])

    def should_report_a_mismatch_when_the_vectorized_permutation_disagrees(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: a vectorized permutation that flips one bit of its first word.
        row = _common_row("random_permutation_kat")
        document = json.loads(_fixture_object(row["input_sha256"]))
        original = normal_arrays.philox4x32_10_block

        def planted(
            counter: tuple[int, int, int, int], key: tuple[int, int]
        ) -> tuple[int, int, int, int]:
            first, *rest = original(counter, key)
            return (first ^ 1, rest[0], rest[1], rest[2])

        monkeypatch.setattr(normal_arrays, "philox4x32_10_block", planted)
        # When: the common selftest builds its permutation observation.
        observed = known_answers._permutation_payload(document)
        # Then: the observation cannot equal the retained answer.
        assert observed != _fixture_object(row["comparison"]["expected_sha256"])


class WhenBinary32LogarithmsAreSettled:
    def should_use_the_reference_log_for_every_element_when_no_interval_settles(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: an interval so wide that no binary64 logarithm settles its binary32 rounding.
        monkeypatch.setattr(normal_arrays, "_LOG_INTERVAL", 0.5)
        normal_math = random_number_generation.CanonicalNormalMath()
        sampler = _scalar_sampler()
        # When: one matrix is generated with every logarithm taken from the reference.
        observed = normal_arrays.matrix_normal_bits(3, 2, 64, normal_math)
        # Then: the normals equal the scalar doorway's normals.
        assert observed.tolist() == [sampler(3, 2, element) for element in range(64)]


class WhenProductsRoundToBinary32:
    @pytest.mark.parametrize(
        "normal_bits,scale_bits",
        (
            pytest.param(0x8000_0001, 0x0000_0003, id="negative-underflow-keeps-sign"),
            pytest.param(0x0000_0000, 0xBF80_0000, id="exact-zero-is-positive"),
            pytest.param(0x8000_0000, 0x3F80_0000, id="negative-zero-operand"),
            pytest.param(0x0040_0001, 0x3F00_0000, id="subnormal-tie"),
            pytest.param(0x7F00_0000, 0x7F00_0000, id="overflow-to-infinity"),
            pytest.param(0xBFC0_0000, 0x3D13_CD3A, id="ordinary-negative"),
        ),
    )
    def should_match_the_reference_exact_product(self, normal_bits: int, scale_bits: int) -> None:
        # Given: one normal payload and one scale payload.
        normals = np.array([normal_bits], dtype=np.uint32)
        # When: the vectorized product rounds it.
        observed = int(normal_arrays.scaled_binary32_bits(normals, scale_bits)[0])
        # Then: it is the reference's exact-ratio rounding.
        assert observed == random_number_generation.multiply_binary32_bits(normal_bits, scale_bits)


class WhenVectorizedSamplingRefuses:
    @pytest.mark.parametrize(
        "key,ordinal",
        (
            pytest.param(-1, 0, id="negative-key"),
            pytest.param(1 << 64, 0, id="wide-key"),
            pytest.param(0, 300_000_002, id="ordinal-beyond-map"),
        ),
    )
    def should_refuse_an_address_outside_the_normal_map(self, key: int, ordinal: int) -> None:
        # Given: a key or random-matrix ordinal outside PRNG-001's normal address map.
        normal_math = random_number_generation.CanonicalNormalMath()
        # When: vectorized sampling validates the out-of-range address.
        with pytest.raises(random_number_generation.RandomInputError) as caught:
            normal_arrays.matrix_normal_bits(key, ordinal, 4, normal_math)
        # Then: generation refuses with the reference's error type and range message.
        assert "out of range" in str(caught.value)

    def should_refuse_when_every_sampler_attempt_is_rejected(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: a polar attempt that never accepts.
        def reject(
            first: NDArray[np.uint64], _second: NDArray[np.uint64], _math: object
        ) -> tuple[NDArray[np.bool_], NDArray[np.uint32]]:
            return np.zeros(first.shape, dtype=np.bool_), np.zeros(0, dtype=np.uint32)

        monkeypatch.setattr(normal_arrays, "_polar_attempt", reject)
        normal_math = random_number_generation.CanonicalNormalMath()
        # When: vectorized sampling exhausts all 256 polar attempts.
        with pytest.raises(random_number_generation.NormalSamplerWindowExhaustedError) as caught:
            normal_arrays.matrix_normal_bits(0, 1, 3, normal_math)
        # Then: the 256-attempt window is exhausted, as in the reference.
        assert "normal_sampler_window_exhausted" in str(caught.value)

    def should_wrap_a_sampling_failure_when_typed_failures_are_requested(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: a whole-matrix sampler whose allocation fails.
        def exhausted(*_arguments: object) -> NDArray[np.uint32]:
            raise MemoryError("injected allocation failure")

        monkeypatch.setattr(normal_arrays, "matrix_normal_bits", exhausted)
        model = _model((1, 1, 1, 1, 1), True)
        # When: an engine asks for typed failures.
        with pytest.raises(HostMaterializationError) as caught:
            materialize_host_parameters(model, plan_parameter_shapes(model), 0, typed_failures=True)
        # Then: the cause and the first random matrix's name are retained.
        assert isinstance(caught.value.cause, MemoryError)
        assert caught.value.parameter_name == "input_projection.weight"
