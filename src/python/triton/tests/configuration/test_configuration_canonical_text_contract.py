"""Given/When/Then contracts for canonical configuration text and typed configuration values.

A configuration is admitted only as RFC 8785 canonical ASCII JSON over a closed grammar, and its
typed records refuse every value outside their closed domains. These tests mutate one lexeme of
an authentic canonical payload (re-authenticating its byte count and digest so the grammar, not
the digest, decides) and construct typed records with one malformed field.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from dataclasses import replace
from typing import Any, cast

import pytest

from kamerton_triton.configuration import (
    ConfigurationError,
    ConfigurationRecord,
    NumericDataType,
    OptimizerConfiguration,
    OptimizerVariant,
    parse_configuration,
    serialize_configuration,
    validate_configuration,
)
from tests.engine.graph.graph_forward_test_support import admitted_graph_configuration

_FORGED: Any = ("forged",)


def _payload() -> bytes:
    return serialize_configuration(validate_configuration(admitted_graph_configuration()))


def _record() -> ConfigurationRecord:
    return validate_configuration(admitted_graph_configuration())


def _optimizer(**changes: object) -> OptimizerConfiguration:
    fields: dict[str, Any] = {
        "optimizer_variant": OptimizerVariant.ADAMW32,
        "learning_rate": 0.001,
        "beta_one": 0.9,
        "beta_two": 0.999,
        "optimizer_epsilon": 1e-08,
        "weight_decay": 0.01,
    }
    return OptimizerConfiguration(**{**fields, **changes})


def _replace(old: bytes, new: bytes) -> Callable[[bytes], bytes]:
    return lambda payload: payload.replace(old, new, 1)


def _cut_after(marker: bytes) -> Callable[[bytes], bytes]:
    return lambda payload: payload[: payload.index(marker) + len(marker)]


class WhenCanonicalConfigurationTextIsMutated:
    @pytest.mark.parametrize(
        ("mutate", "message"),
        (
            pytest.param(
                _replace(b'"graph_forward_test"', '"graph_forward_tést"'.encode()),
                "configuration_id must be a registered ASCII identifier",
                id="non-ascii-string",
            ),
            pytest.param(
                _replace(b'"graph_forward_test"', b'"graph_forward\ttest"'),
                "configuration must be strict UTF-8 JSON",
                id="control-character",
            ),
            pytest.param(
                _replace(b'"graph_forward_test"', b'"graph_forward\\u0074est"'),
                "configuration bytes must be canonical RFC 8785 JSON",
                id="escape-sequence",
            ),
            pytest.param(
                _cut_after(b'{"contract_id":"kamert'),
                "configuration must be strict UTF-8 JSON",
                id="unterminated-string",
            ),
            pytest.param(
                _replace(b'"output_bias":false', b'"output_bias":no'),
                "configuration must be strict UTF-8 JSON",
                id="boolean-word",
            ),
            pytest.param(
                _replace(b'"block_count":2', b'"block_count":2.0'),
                "configuration bytes must be canonical RFC 8785 JSON",
                id="fractional-dimension",
            ),
            pytest.param(
                _replace(b'"block_count":2', b'"block_count":0'),
                "block_count must be an integer in [1,100000000]",
                id="zero-dimension",
            ),
            pytest.param(
                _replace(b'"block_count":2', b'"block_count":' + b"1" * 5000),
                "configuration must be strict UTF-8 JSON",
                id="unparseable-dimension",
            ),
            pytest.param(
                _replace(b'"block_count":2', b'"block_count":02'),
                "configuration must be strict UTF-8 JSON",
                id="leading-zero",
            ),
            pytest.param(
                _replace(b'"block_count":2', b'"block_count":a2'),
                "configuration must be strict UTF-8 JSON",
                id="letter-digit",
            ),
            pytest.param(
                _cut_after(b'"rms_epsilon":'),
                "configuration must be strict UTF-8 JSON",
                id="missing-number",
            ),
            pytest.param(
                _replace(b'"rms_epsilon":0.00001', b'"rms_epsilon":9007199254740993'),
                "configuration cannot be represented as RFC 8785 JSON",
                id="unsafe-integer",
            ),
            pytest.param(
                _replace(b'"rms_epsilon":0.00001', b'"rms_epsilon":' + b"1" * 5000),
                "configuration must be strict UTF-8 JSON",
                id="integer-beyond-conversion",
            ),
            pytest.param(
                _replace(b'"rms_epsilon":0.00001', b'"rms_epsilon":1e400'),
                "configuration cannot be represented as RFC 8785 JSON",
                id="overflowing-number",
            ),
            pytest.param(
                _replace(b'"rms_epsilon":0.00001', b'"rms_epsilon":1.'),
                "configuration must be strict UTF-8 JSON",
                id="empty-fraction",
            ),
            pytest.param(
                _replace(b'"rms_epsilon":0.00001', b'"rms_epsilon":1e+'),
                "configuration must be strict UTF-8 JSON",
                id="signed-empty-exponent",
            ),
            pytest.param(
                _replace(b'"rms_epsilon":0.00001', b'"rms_epsilon":-0.00001'),
                "rms_epsilon must be finite and greater than zero",
                id="negative-epsilon",
            ),
        ),
    )
    def should_refuse_text_outside_the_canonical_grammar(
        self, mutate: Callable[[bytes], bytes], message: str
    ) -> None:
        # Given: an authentic canonical payload with one lexeme mutated and re-authenticated
        payload = _payload()
        mutated = mutate(payload)
        assert mutated != payload

        # When: the mutated payload is parsed
        with pytest.raises(ConfigurationError) as refused:
            parse_configuration(
                mutated,
                expected_byte_count=len(mutated),
                expected_sha256=hashlib.sha256(mutated).hexdigest(),
            )

        # Then: the grammar or domain rule broken by that lexeme is named
        assert str(refused.value) == message


class WhenATypedConfigurationValueIsConstructed:
    @pytest.mark.parametrize(
        ("build", "message"),
        (
            pytest.param(
                lambda: replace(_record().model_configuration, output_bias=cast(Any, 1)),
                "output_bias must be an exact boolean",
                id="integer-output-bias",
            ),
            pytest.param(
                lambda: replace(_record().model_configuration, rms_epsilon=float("inf")),
                "rms_epsilon must be finite and greater than zero",
                id="infinite-epsilon",
            ),
            pytest.param(
                lambda: replace(
                    _record().model_configuration,
                    input_width=2_147_483_647,
                    model_width=2_147_483_647,
                    intermediate_width=2_147_483_647,
                    output_width=2_147_483_647,
                    block_count=1,
                ),
                (
                    "parameter scalar count after output projection "
                    "overflows unsigned 64-bit arithmetic"
                ),
                id="parameter-count-overflow",
            ),
            pytest.param(
                lambda: _optimizer(optimizer_variant="adamw32"),
                "optimizer_variant is outside the closed registry",
                id="text-variant",
            ),
            pytest.param(
                lambda: _optimizer(learning_rate=float("nan")),
                "learning_rate must be finite binary32",
                id="nan-rate",
            ),
            pytest.param(
                lambda: _optimizer(learning_rate=1e39),
                "learning_rate does not fit finite binary32",
                id="binary32-overflow",
            ),
            pytest.param(
                lambda: _optimizer(weight_decay=-0.0),
                "weight_decay must not be negative zero",
                id="negative-zero-decay",
            ),
            pytest.param(
                lambda: _optimizer(beta_one=1.0),
                "beta_one must be in [0,1)",
                id="unit-beta",
            ),
            pytest.param(
                lambda: _optimizer(learning_rate=1.0, weight_decay=1.0),
                "learning_rate times weight_decay must be less than one",
                id="full-decay",
            ),
            pytest.param(
                lambda: replace(_record().execution_configuration, engine_id="Triton"),
                "engine_id must be a registered ASCII identifier",
                id="uppercase-engine",
            ),
            pytest.param(
                lambda: replace(
                    _record().execution_configuration, compute_data_type=NumericDataType.FP64
                ),
                "compute and storage dtype cannot be fp64",
                id="fp64-compute",
            ),
            pytest.param(
                lambda: replace(
                    _record().execution_configuration, storage_data_type=NumericDataType.FP64
                ),
                "compute and storage dtype cannot be fp64",
                id="fp64-storage",
            ),
            pytest.param(
                lambda: replace(
                    _record().execution_configuration,
                    accumulation_data_type=NumericDataType.BF16,
                ),
                "accumulation_dtype must be fp32 or fp64",
                id="bf16-accumulation",
            ),
            pytest.param(
                lambda: replace(_record(), model_configuration=_FORGED),
                "model_configuration is not admitted",
                id="forged-model",
            ),
            pytest.param(
                lambda: replace(_record(), optimizer_configuration=_FORGED),
                "optimizer_configuration is not admitted",
                id="forged-optimizer",
            ),
            pytest.param(
                lambda: replace(_record(), execution_configuration=_FORGED),
                "execution_configuration is not admitted",
                id="forged-execution",
            ),
            pytest.param(
                lambda: replace(_record(), workload_configuration=_FORGED),
                "workload_configuration is not admitted",
                id="forged-workload",
            ),
        ),
    )
    def should_refuse_a_value_outside_its_closed_domain(
        self, build: Callable[[], object], message: str
    ) -> None:
        # Given: one typed configuration value with one malformed field
        construction = build

        # When: the value is constructed
        with pytest.raises(ConfigurationError) as refused:
            construction()

        # Then: the closed-domain rule is named exactly
        assert str(refused.value) == message

    def should_materialize_optimizer_values_as_binary32(self) -> None:
        # Given: optimizer values that are not exactly representable in binary32
        values = {"learning_rate": 0.001, "beta_one": 0.9}

        # When: the optimizer configuration is constructed
        optimizer = _optimizer(**values)

        # Then: each stored value is its nearest binary32 value
        assert (optimizer.learning_rate, optimizer.beta_one) == (
            0.0010000000474974513,
            0.8999999761581421,
        )
