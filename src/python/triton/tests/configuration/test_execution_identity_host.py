"""Backend-free eleven-field execution and discovery-metadata controls."""

import hashlib
import json
from dataclasses import asdict, fields, replace
from typing import Any, cast

import pytest
import rfc8785
from kamerton_canonical.runner.protocol.request_records import RequestedExecution
from kamerton_python_shared.training.residency import (
    project_repeatability,
    project_training_state_residency,
)

from kamerton_triton.configuration import ConfigurationError, parse_configuration
from kamerton_triton.runner._registered_routes import REGISTERED_EXECUTION_ROUTES
from tests.configuration.current_configuration_test_support import configuration_bytes


class WhenExecutionIdentityHasNoMode:
    def should_round_trip_all_eleven_fields_through_the_native_closed_codec(self) -> None:
        # Given: the canonical configuration fixture, independent of python_triton's local codec.
        payload = configuration_bytes(training=False)
        # When: the authenticated native parser consumes the exact bytes.
        admitted = parse_configuration(
            payload,
            expected_byte_count=len(payload),
            expected_sha256=hashlib.sha256(payload).hexdigest(),
        )
        # Then: every other field survives byte-exactly, without a selector.
        native = admitted.execution_configuration
        assert len(fields(native)) == 11 and admitted.serialize() == payload
        document = json.loads(payload)["execution_configuration"]
        assert len(document) == 11 and "execution_mode" not in document
        assert native.compute_data_type.value == document["compute_dtype"]

    @pytest.mark.parametrize(
        "selector",
        ("execution_mode", "repeatability"),
        ids=["case-0-execution-mode", "case-1-repeatability"],
    )
    @pytest.mark.parametrize(
        "value",
        ("strict", "performance", "repeatable"),
        ids=["case-0-strict", "case-1-performance", "case-2-repeatable"],
    )
    def should_reject_selectors_before_any_native_execution(
        self, selector: str, value: str
    ) -> None:
        # Given: authenticated bytes carrying a selector outside the schema.
        document = json.loads(configuration_bytes(training=False))
        document["execution_configuration"][selector] = value
        payload = rfc8785.dumps(document)
        # When: the real closed native codec refuses, not an alternate route.
        # Then: the assertion checks this exact declared outcome.
        with pytest.raises(
            ConfigurationError, match="execution_configuration fields are incomplete or unknown"
        ):
            parse_configuration(
                payload,
                expected_byte_count=len(payload),
                expected_sha256=hashlib.sha256(payload).hexdigest(),
            )

    def should_declare_the_identical_digest_sorted_complete_route_denominator(self) -> None:
        # Given: every source-admitted complete python_triton route, deliberately reversed.
        routes = tuple(reversed(REGISTERED_EXECUTION_ROUTES))
        residency = project_training_state_residency(routes, "implemented")
        # When: discovery declares a target property without a two-run experiment.
        rows = project_repeatability(residency)
        # Then: not_assessed is metadata, not proof/refusal or a missing fact slot.
        assert len(rows) == len(routes) == 12
        assert [row["resolved_execution"] for row in rows] == [
            row["resolved_execution"] for row in residency
        ]
        digests = [
            hashlib.sha256(rfc8785.dumps(cast(Any, row["resolved_execution"]))).hexdigest()
            for row in rows
        ]
        assert digests == sorted(digests) and len(set(digests)) == len(routes)
        assert all(
            set(row) == {"resolved_execution", "declaration", "status"}
            and row["declaration"] == "repeatable"
            and row["status"] == "not_assessed"
            and len(cast(dict[str, object], row["resolved_execution"])) == 11
            for row in rows
        )

    def should_refuse_duplicate_complete_routes_in_the_common_projection(self) -> None:
        # Given: two identical complete routes, not distinct numerical configurations.
        route = REGISTERED_EXECUTION_ROUTES[0]
        # When: the common denominator refuses before metadata publication.
        # Then: the assertion checks this exact declared outcome.
        with pytest.raises(ValueError, match="unique complete"):
            project_training_state_residency((route, route), "implemented")

    def should_keep_distinct_means_without_creating_a_repeatability_selector(self) -> None:
        # Given: two genuine configurations differing only in an existing means field.
        route = REGISTERED_EXECUTION_ROUTES[0]
        changed = replace(route, configuration_id="distinct_configuration")
        # When: their exact complete identities define the source denominator.
        rows = project_repeatability(
            project_training_state_residency((route, changed), "implemented")
        )
        # Then: distinct means remain distinct and no mode alias is synthesized.
        assert len(rows) == 2 and len(fields(RequestedExecution)) == 11
        assert {rfc8785.dumps(cast(Any, row["resolved_execution"])) for row in rows} == {
            rfc8785.dumps(asdict(route)),
            rfc8785.dumps(asdict(changed)),
        }
