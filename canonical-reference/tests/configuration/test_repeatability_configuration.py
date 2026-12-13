"""Execution means remain explicit without a repeatability configuration selector."""

import json
from dataclasses import asdict, fields
from typing import Any, cast

import pytest
import rfc8785

from kamerton_canonical.configuration import (
    CONFIGURATION_CONTRACT_ID,
    ConfigurationError,
    ConfigurationRecord,
    ExecutionConfiguration,
    ModelConfiguration,
    configuration_sha256,
    parse_configuration,
    serialize_configuration,
    validate_configuration,
)
from kamerton_canonical.runner.protocol.request_records import RequestParseError, parse_request


def _configuration() -> ConfigurationRecord:
    return ConfigurationRecord(
        contract_id=CONFIGURATION_CONTRACT_ID,
        model_configuration=ModelConfiguration(
            input_width=2,
            model_width=2,
            intermediate_width=3,
            block_count=1,
            output_width=2,
            output_bias=False,
            rms_epsilon=1e-6,
        ),
        workload_configuration=None,
        optimizer_configuration=None,
        execution_configuration=ExecutionConfiguration(
            engine_id="none",
            backend_id="none",
            provider_id="none",
            configuration_id="repeatability_contract",
            target_id="none",
            device_id="none",
            master_dtype="fp32",
            compute_dtype="bf16",
            accumulation_dtype="fp64",
            storage_dtype="bf16",
            materialization_permission="forbid",
        ),
    )


class WhenExecutionMeansAreConfigured:
    def should_round_trip_every_numerical_control_without_a_mode(self) -> None:
        # Given: explicit means, dtypes and materialization policy, without an assessment switch.
        record = _configuration()
        payload = serialize_configuration(record)
        # When: the production authenticated parser and serializer exchange the bytes.
        parsed = parse_configuration(
            payload, expected_byte_count=len(payload), expected_sha256=configuration_sha256(payload)
        )
        # Then: every means survives and neither a mode nor repeatability is a configuration member.
        assert validate_configuration(parsed) == record
        assert {field.name for field in fields(record.execution_configuration)} == {
            "engine_id",
            "backend_id",
            "provider_id",
            "configuration_id",
            "target_id",
            "device_id",
            "master_dtype",
            "compute_dtype",
            "accumulation_dtype",
            "storage_dtype",
            "materialization_permission",
        }

    @pytest.mark.parametrize(
        ("field", "value"),
        (
            ("execution_mode", "mode_a"),
            ("execution_mode", "mode_b"),
            ("repeatability", True),
            ("repeatability", "repeatable"),
        ),
        ids=(
            "unsupported-mode-a-selector",
            "unsupported-mode-b-selector",
            "boolean-assessment-selector",
            "string-assessment-selector",
        ),
    )
    def should_refuse_a_selector_in_configuration_and_request(
        self, field: str, value: object
    ) -> None:
        # Given: a selector inserted into otherwise valid explicit execution means.
        record = _configuration()
        document = cast(dict[str, Any], json.loads(serialize_configuration(record)))
        document["execution_configuration"][field] = value
        payload = rfc8785.dumps(document)
        requested = asdict(record.execution_configuration)
        requested[field] = value
        request = rfc8785.dumps(
            {
                "contract_id": "kamerton:engine_protocol:1.0",
                "request_id": "no_selector",
                "verb": "capabilities",
                "output_directory": "outputs",
                "requested_execution": requested,
                "allow_substitution": False,
                "configuration": {},
                "inputs": [],
                "expected_outputs": [],
            }
        )
        # When: the real configuration and request boundaries validate the unknown member.
        # Then: neither surface admits a second implementation or repeatability switch.
        with pytest.raises(
            ConfigurationError, match="execution_configuration fields are incomplete or unknown"
        ):
            validate_configuration(
                parse_configuration(
                    payload,
                    expected_byte_count=len(payload),
                    expected_sha256=configuration_sha256(payload),
                )
            )
        with pytest.raises(
            RequestParseError, match="requested_execution fields are incomplete or unknown"
        ):
            parse_request(request)
