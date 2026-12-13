"""Authenticated complete source-roster controls, not route registration or GPU evidence."""

import hashlib
import json
from dataclasses import asdict, replace
from pathlib import Path

import pytest
import rfc8785
from kamerton_canonical.runner.protocol.request_records import RequestedExecution
from kamerton_python_shared.route_selection import route_identity
from kamerton_python_shared.training.residency import project_training_state_residency

from kamerton_jax._internal import execution_device
from kamerton_jax._internal.execution_device import JAX_ROUTES
from kamerton_jax.runner._ordinary_errors import OrdinaryRequestError
from kamerton_jax.runner.capabilities.prepared_capability_roster import (
    PREPARED_EXECUTION_ROUTES,
    prepare_build_capability_roster,
    prepared_training_residency_rows,
)
from kamerton_jax.runner.selftest.selftest_admission import admit_selftest_request
from kamerton_jax.runner.selftest.selftest_fixtures import load_build_selftest_fixtures
from runner.selftest.test_selftest_source import _request


class WhenPreparedCapabilityRosterRetainsEverySourceRoute:
    def should_expand_all_four_source_routes_instead_of_one_selected_subset(self) -> None:
        # Given: the actual pinned retained inventory and the finite existing source denominator.
        root = Path(__file__).resolve().parents[6]
        # When: the actual designated expansion constructs the complete source roster.
        prepared = prepare_build_capability_roster(root)
        rows = json.loads(prepared.canonical_bytes)
        # Then: four common plus two numerical rows for each of four routes are retained.
        assert prepared.canonical_bytes == rfc8785.dumps(rows)
        assert prepared.sha256 == hashlib.sha256(prepared.canonical_bytes).hexdigest()
        assert len(rows) == 12
        common = [row for row in rows if row["comparison"]["kind"] == "exact_bytes"]
        numerical = [row for row in rows if row["comparison"]["kind"] == "numerical"]
        assert len(common) == 4 and len(numerical) == 8
        # One engine roster spans the GPU and CPU routes, two source routes on each device.
        devices = [row["comparison"]["admitted_route"]["device_id"] for row in numerical]
        assert sorted(devices) == ["cpu"] * 4 + ["hip_gpu0"] * 4
        assert [row["fixture_id"] for row in rows] == sorted(row["fixture_id"] for row in rows)
        for execution in PREPARED_EXECUTION_ROUTES:
            matching = [
                row for row in numerical if row["comparison"]["admitted_route"] == asdict(execution)
            ]
            assert len(matching) == 2
            selected = load_build_selftest_fixtures(root, execution).roster
            assert all(row in rows for row in selected)
            assert len(selected) == 6
            assert prepared.sha256 != hashlib.sha256(rfc8785.dumps(selected)).hexdigest()

    def should_bind_the_source_residency_declaration_to_the_same_full_denominator(self) -> None:
        # Given: the existing resident-loop implementation property, not a measured device fact.
        # When: its exact complete source-route declarations are projected.
        rows = prepared_training_residency_rows()
        # Then: all source routes appear once in complete-execution digest order.
        assert len(rows) == len(PREPARED_EXECUTION_ROUTES) == 4
        assert all(set(row) == {"resolved_execution", "status"} for row in rows)
        assert all(row["status"] == "implemented" for row in rows)
        digests = [
            hashlib.sha256(
                rfc8785.dumps(json.loads(json.dumps(row["resolved_execution"])))
            ).hexdigest()
            for row in rows
        ]
        assert digests == sorted(digests) and len(set(digests)) == 4
        assert {
            rfc8785.dumps(json.loads(json.dumps(row["resolved_execution"]))) for row in rows
        } == {rfc8785.dumps(asdict(route)) for route in PREPARED_EXECUTION_ROUTES}

    @pytest.mark.parametrize(
        "execution",
        (
            pytest.param(PREPARED_EXECUTION_ROUTES[0], id="jax-grad-bf16"),
            pytest.param(PREPARED_EXECUTION_ROUTES[1], id="jax-grad-fp32"),
            pytest.param(PREPARED_EXECUTION_ROUTES[2], id="cpu-jax-grad-bf16"),
            pytest.param(PREPARED_EXECUTION_ROUTES[3], id="cpu-jax-grad-fp32"),
        ),
    )
    def should_keep_prepared_selftest_admission_on_the_exact_existing_source_routes(
        self, tmp_path: Path, execution: RequestedExecution
    ) -> None:
        # Given: one complete source route from the full roster denominator, no route selected.
        request = replace(_request(tmp_path), requested_execution=execution)
        # When: prepared selftest admission applies the same existing finite source policy.
        admit_selftest_request(request)
        # Then: the provider identity is exact, without any provider alias, and the
        # route's own device class is selected.
        assert request.requested_execution.provider_id == "project_owned_jax"
        selected = execution_device.selected_execution_device()
        assert selected is JAX_ROUTES[route_identity(execution)]

    @pytest.mark.parametrize(
        "base,field,value,refusal",
        (
            pytest.param(
                0,
                "configuration_id",
                "unregistered",
                "jax.selftest.execution",
                id="gpu-unknown-configuration-not-admitted",
            ),
            pytest.param(
                0,
                "configuration_id",
                "unsupported_route_id",
                "jax.selftest.execution",
                id="gpu-unsupported-configuration-not-admitted",
            ),
            pytest.param(0, "compute_dtype", "fp16", "jax.selftest.numeric_route", id="gpu-fp16"),
            pytest.param(
                0, "storage_dtype", "fp32", "jax.selftest.numeric_route", id="gpu-crossed-storage"
            ),
            pytest.param(
                0,
                "materialization_permission",
                "forbid",
                "jax.selftest.numeric_route",
                id="gpu-wrong-permission",
            ),
            pytest.param(
                0,
                "provider_id",
                "unknown_provider_a",
                "jax.selftest.execution",
                id="gpu-unknown-provider",
            ),
            pytest.param(
                2,
                "configuration_id",
                "unregistered",
                "jax.selftest.execution",
                id="cpu-unknown-configuration-not-admitted",
            ),
            pytest.param(
                2,
                "configuration_id",
                "unsupported_route_id",
                "jax.selftest.execution",
                id="cpu-unsupported-configuration-not-admitted",
            ),
            pytest.param(2, "compute_dtype", "fp16", "jax.selftest.numeric_route", id="cpu-fp16"),
            pytest.param(
                2, "storage_dtype", "fp32", "jax.selftest.numeric_route", id="cpu-crossed-storage"
            ),
            pytest.param(
                2,
                "materialization_permission",
                "forbid",
                "jax.selftest.numeric_route",
                id="cpu-wrong-permission",
            ),
            pytest.param(
                2,
                "provider_id",
                "unknown_provider_a",
                "jax.selftest.execution",
                id="cpu-wrong-provider",
            ),
            pytest.param(
                2, "device_id", "hip_gpu0", "jax.selftest.execution", id="cpu-backend-on-gpu"
            ),
        ),
    )
    def should_refuse_routes_outside_the_source_table_with_the_existing_error_class(
        self, tmp_path: Path, base: int, field: str, value: str, refusal: str
    ) -> None:
        # Given: one field crosses an exact GPU or CPU source route, without an approval or alias.
        execution = replace(PREPARED_EXECUTION_ROUTES[base], **{field: value})
        request = replace(_request(tmp_path), requested_execution=execution)
        # When: the existing prepared admission receives the unsupported route.
        with pytest.raises(OrdinaryRequestError) as caught:
            admit_selftest_request(request)
        # Then: both routes follow one rule: an unadmitted route identity or configuration is
        # an execution refusal, an admitted identity's unsupported numeric tuple a numeric one.
        assert (caught.value.exit_code, caught.value.status) == (1, "failed")
        assert caught.value.reached_route == refusal

    def should_retain_the_existing_duplicate_route_refusal_in_the_shared_projection(self) -> None:
        # Given: one complete source route appears twice, not two distinct native modes.
        duplicate = (*PREPARED_EXECUTION_ROUTES, PREPARED_EXECUTION_ROUTES[0])
        # When: the common exact route projection authenticates that declaration.
        with pytest.raises(ValueError, match="unique complete execution routes"):
            project_training_state_residency(duplicate, "implemented")
        # Then: the source denominator remains unmodified by the rejected duplicate.
        assert len(PREPARED_EXECUTION_ROUTES) == 4
