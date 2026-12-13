"""One-vote common selftest payload execution, not a full selftest or public roster.

This is the existing four-row implementation. Native loaders authenticate inputs;
math remains in approved family facades, and expected bytes enter only the verdict.
"""

import json
from typing import Any, Protocol

from kamerton_canonical.configuration import (
    decode_initialization_input,
    parse_configuration,
    plan_parameter_shapes,
    validate_configuration,
)
from kamerton_canonical.runner.selftest.selftest_projection import project_selftest_common_row
from kamerton_canonical.tensorpack import (
    TensorDType,
    TensorPackResourceBudget,
    TensorRecord,
    encode_tensor_records,
)
from kamerton_python_shared.data_type.scalar_conversion import (
    binary64_to_bfloat16_bits,
    binary64_to_binary32_bits,
)
from kamerton_python_shared.initialization import normal_arrays
from kamerton_python_shared.initialization.values import materialize_host_parameters
from kamerton_python_shared.random_known_answer_payloads import (
    normal_known_answer_payload,
    permutation_known_answer_payload,
)


class KnownAnswerFixtureSource(Protocol):
    """Only natively authenticated inventory members enter the common mechanism."""

    @property
    def inventory(self) -> dict[str, Any]: ...

    def artifact(self, digest: str) -> bytes: ...


def _scalar_payload(document: dict[str, Any]) -> bytes:
    words: list[bytes] = []
    routes = (
        ("fp64_to_bf16_direct_rne_v1", binary64_to_bfloat16_bits, 2),
        ("fp64_to_fp32_direct_rne_v1", binary64_to_binary32_bits, 4),
    )
    for name, convert, width in routes:
        words.extend(
            convert(int(row["source_bits"], 16)).to_bytes(width, "little")
            for row in document["routes"][name]["vectors"]
        )
    return b"".join(words)


def _initialization_payload(
    fixtures: KnownAnswerFixtureSource,
    document: dict[str, Any],
    resource_budget: TensorPackResourceBudget,
) -> bytes:
    source = document["configuration"]
    configuration = validate_configuration(
        parse_configuration(
            fixtures.artifact(source["sha256"]),
            expected_byte_count=int(source["byte_count"]),
            expected_sha256=source["sha256"],
        )
    )
    source = document["initialization_input"]
    seed = decode_initialization_input(
        fixtures.artifact(source["sha256"]),
        expected_byte_count=int(source["byte_count"]),
        expected_sha256=source["sha256"],
    )
    plan = plan_parameter_shapes(configuration.model_configuration)
    parameters = materialize_host_parameters(
        configuration.model_configuration, plan, seed.parameter_seed
    )
    return encode_tensor_records(
        (
            TensorRecord(
                name=value.descriptor.name.canonical_name,
                dtype=TensorDType.FP32,
                shape=value.descriptor.shape.dimensions,
                payload=value.payload_bytes,
            )
            for value in parameters
        ),
        resource_budget,
    )


def _permutation_payload(document: dict[str, Any]) -> bytes:
    """Run the official vectors through both Philox implementations this binary consumes.

    Initial values use the family's vectorized permutation and reset values the scalar doorway.
    Disagreement reports both payloads, which cannot match the answer.
    """
    scalar = permutation_known_answer_payload(document)
    vectorized = permutation_known_answer_payload(document, normal_arrays.philox4x32_10_block)
    return scalar if scalar == vectorized else scalar + vectorized


def execute_common_known_answers(
    fixtures: KnownAnswerFixtureSource,
    resource_budget: TensorPackResourceBudget,
) -> tuple[dict[str, Any], ...]:
    """Compare actual mechanism bytes; shared rows are never independent evidence votes."""
    results = []
    for row in fixtures.inventory["common_rows"]:
        document = json.loads(fixtures.artifact(row["input_sha256"]))
        name = row["fixture_id"]
        match name:
            case "dtype_scalar_conversion_kat":
                observed = _scalar_payload(document)
            case "initialization_kat":
                observed = _initialization_payload(fixtures, document, resource_budget)
            case "normal_random_numbers_kat":
                observed = normal_known_answer_payload(
                    document, json.loads(fixtures.artifact(document["strict_math_sha256"]))
                )
            case "random_permutation_kat":
                observed = _permutation_payload(document)
            case _:
                raise ValueError(
                    "selftest common fixture is outside its authenticated closed inventory"
                )
        expected = fixtures.artifact(row["comparison"]["expected_sha256"])
        results.append(
            project_selftest_common_row(
                row,
                name,
                row["input_sha256"],
                (expected, observed),
                expected == observed,
            )
        )
    return tuple(results)
