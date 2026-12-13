"""Retained input authentication and legal execution adaptation, without device execution."""

import hashlib
import json
from collections.abc import Callable
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Literal
from unittest.mock import patch

import pytest
import rfc8785
from kamerton_canonical.diagnostics import elementary_envelope as canonical_envelope
from kamerton_canonical.diagnostics import tolerance_asset_codec as canonical_graph
from kamerton_canonical.diagnostics import tolerance_resolution as canonical_resolution
from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.optimizer.tolerance import tolerance_asset_codec as canonical_optimizer
from kamerton_canonical.runner.protocol.request_records import RequestedExecution
from kamerton_python_shared.diagnostics.self_check import (
    ElementaryRouteBinding,
    NoEvidence,
    canonical_elementary_envelope_catalog,
    decode_optimizer_tolerance_asset,
    decode_tolerance_asset,
    resolve_effective_absolute_bounds,
)

from kamerton_triton import data_type
from kamerton_triton.runner._ordinary_errors import ForwardRequestError
from kamerton_triton.runner._registered_routes import REGISTERED_EXECUTION_ROUTES
from kamerton_triton.runner._selftest_roster import SELFTEST_INVENTORY_PATH
from kamerton_triton.runner.selftest._private_common_fixtures import execute_common_fixture
from kamerton_triton.runner.selftest._private_fixture_inputs import PrivateFixtureInputs
from tests.runner.selftest.private_fixture_test_support import selected_execution


@pytest.fixture
def retained_inputs() -> PrivateFixtureInputs:
    return PrivateFixtureInputs(Path(__file__).resolve().parents[6])


class WhenRetainedPrivateInputsAreAuthenticated:
    @pytest.mark.parametrize(
        "mutation",
        (
            pytest.param("digest", id="changed-artifact-byte"),
            pytest.param("symlink", id="artifact-symlink"),
        ),
    )
    def should_refuse_tampered_common_input_before_consuming_the_production_primitive(
        self, retained_inputs: PrivateFixtureInputs, tmp_path: Path, mutation: str
    ) -> None:
        # Given: an exact test-owned inventory and a mutated referenced scalar input.
        inventory = tmp_path / SELFTEST_INVENTORY_PATH
        inventory.parent.mkdir(parents=True)
        inventory.write_bytes(
            (retained_inputs.repository_root / SELFTEST_INVENTORY_PATH).read_bytes()
        )
        (tmp_path / retained_inputs.inventory["retained_suite"]["root"]).mkdir(parents=True)
        row = next(
            row
            for row in retained_inputs.inventory["common_rows"]
            if row["fixture_id"] == "dtype_scalar_conversion_kat"
        )
        reference = retained_inputs.references[row["input_sha256"]]
        artifact = tmp_path / "tests/conformance/selftest-fixtures" / reference.path
        artifact.parent.mkdir(parents=True, exist_ok=True)
        payload = retained_inputs.read(reference)
        error: type[Exception]
        if mutation == "digest":
            artifact.write_bytes(payload[:-1] + bytes([payload[-1] ^ 1]))
            error, message = ForwardRequestError, "digest mismatch"
        else:
            artifact.symlink_to(retained_inputs.fixture_root / reference.path)
            error, message = ValueError, "symlink"

        # When: the private executor authenticates before invoking python_triton scalar rounding.
        with (
            patch.object(data_type, "convert_scalar") as primitive,
            pytest.raises(error, match=message),
        ):
            execute_common_fixture(
                PrivateFixtureInputs(tmp_path), "dtype_scalar_conversion_kat", selected_execution()
            )

        # Then: neither production arithmetic nor any public output directory exists.
        assert primitive.call_count == 0
        assert not (tmp_path / "private-selftest-unused").exists()

    def should_refuse_a_symlinked_inventory_before_any_row_is_admitted(
        self, retained_inputs: PrivateFixtureInputs, tmp_path: Path
    ) -> None:
        # Given: a test-owned symlink to otherwise exact retained inventory bytes.
        inventory = tmp_path / SELFTEST_INVENTORY_PATH
        inventory.parent.mkdir(parents=True)
        inventory.symlink_to(retained_inputs.repository_root / SELFTEST_INVENTORY_PATH)

        # When: the existing private input boundary checks each path component.
        with pytest.raises(ValueError, match="symlink"):
            PrivateFixtureInputs(tmp_path)

        # Then: no fixture selection or ordinary output is published.
        assert not (tmp_path / "private-selftest-unused").exists()


class WhenExistingPythonTritonExecutionIsBoundToRetainedConfiguration:
    @pytest.mark.parametrize(
        "execution",
        REGISTERED_EXECUTION_ROUTES,
        ids=(
            "diagnostic-q8-bf16",
            "diagnostic-q8-fp32",
            "diagnostic-bf16",
            "diagnostic-fp32",
            "graph-forward-bf16",
            "graph-forward-fp32",
            "initialization-bf16",
            "initialization-fp32",
            "optimizer-state-bf16",
            "optimizer-state-fp32",
            "scenario-adamw32-bf16",
            "scenario-adamw32-fp32",
        ),
    )
    def should_preserve_all_supplied_nonexecution_configuration_values(
        self, retained_inputs: PrivateFixtureInputs, execution: RequestedExecution
    ) -> None:
        # Given: authenticated case configuration and one of the twelve existing records.
        reference = retained_inputs.case_references("1a", execution.compute_dtype)["configuration"]
        original = json.loads(retained_inputs.read(reference))

        # When: only the execution profile is rebound through real python_triton closed admission.
        configuration = retained_inputs.configuration(reference, execution)
        admitted = json.loads(configuration.serialize())

        # Then: model/workload/optimizer and all other supplied values remain unchanged.
        assert admitted.pop("execution_configuration") == asdict(execution)
        original.pop("execution_configuration")
        assert admitted == original


class WhenFamilyRetainedAssetsAreAdmitted:
    @pytest.mark.parametrize(
        "kind",
        (
            pytest.param("graph", id="graph"),
            pytest.param("optimizer", id="optimizer"),
        ),
    )
    def should_preserve_the_complete_authenticated_retained_asset_projection(
        self, retained_inputs: PrivateFixtureInputs, kind: str
    ) -> None:
        # Given: exactly the retained bytes consumed by the existing engine selftest.
        case, role = (
            ("1a", "phase01_forward_tolerance")
            if kind == "graph"
            else ("2a", "apply01_optimizer_tolerance")
        )
        reference = retained_inputs.case_references(case, "fp32")[role]
        payload = retained_inputs.read(reference)
        original: Any = canonical_graph if kind == "graph" else canonical_optimizer
        maintained: Callable[..., Any] = (
            decode_tolerance_asset if kind == "graph" else decode_optimizer_tolerance_asset
        )
        decoder_name = (
            "decode_tolerance_asset" if kind == "graph" else "decode_optimizer_tolerance_asset"
        )
        encoder_name = (
            "encode_tolerance_asset" if kind == "graph" else "encode_optimizer_tolerance_asset"
        )
        # When: the canonical judge and thin family adapter admit the same retained fixture.
        original_asset = getattr(original, decoder_name)(
            payload, expected_byte_count=len(payload), expected_sha256=reference.sha256
        )
        maintained_asset = maintained(
            payload, expected_byte_count=len(payload), expected_sha256=reference.sha256
        )
        # Then: every field has the same existing codec projection; no new family encoder.
        assert getattr(original, encoder_name)(original_asset) == payload
        assert canonical_graph._json_value(maintained_asset) == canonical_graph._json_value(
            original_asset
        )

    @pytest.mark.parametrize(
        "mechanism",
        (pytest.param("canonical", id="canonical"), pytest.param("family", id="family-adapter")),
    )
    @pytest.mark.parametrize(
        "kind",
        (
            pytest.param("graph", id="graph"),
            pytest.param("optimizer", id="optimizer"),
        ),
    )
    @pytest.mark.parametrize(
        "mutation",
        (
            pytest.param("identity", id="identity"),
            pytest.param("unknown_field", id="unknown-field"),
            pytest.param("underbound_floor", id="underbound-floor"),
            pytest.param("storage_mode", id="invalid-storage-mode"),
        ),
    )
    def should_refuse_real_retained_asset_mutations_in_family_admission(
        self, retained_inputs: PrivateFixtureInputs, kind: str, mutation: str, mechanism: str
    ) -> None:
        # Given: an authenticated retained asset, without generating any model output.
        case, role = (
            ("1a", "phase01_forward_tolerance")
            if kind == "graph"
            else ("2a", "apply01_optimizer_tolerance")
        )
        reference = retained_inputs.case_references(case, "fp32")[role]
        payload = retained_inputs.read(reference)
        decoder: Callable[..., Any] = (
            decode_tolerance_asset if kind == "graph" else decode_optimizer_tolerance_asset
        )
        if mechanism == "canonical":
            decoder = (
                canonical_graph.decode_tolerance_asset
                if kind == "graph"
                else canonical_optimizer.decode_optimizer_tolerance_asset
            )
        if mutation != "identity":
            document = json.loads(payload)
            body = document["payload"]
            if mutation == "unknown_field":
                body["unselected"] = True
            elif mutation == "storage_mode":
                body["numeric_mode"] = "fp16"
            else:
                rows = body["comparisons"] if kind == "graph" else body["master_parameters"]
                rows[0]["concrete_absolute_floor"] = -1.0
            payload = rfc8785.dumps(document)
        # When: the one canonical judge authenticates and validates through either entry.
        digest = reference.sha256 if mutation == "identity" else hashlib.sha256(payload).hexdigest()
        with pytest.raises(CanonicalReferenceError) as refusal:
            decoder(
                payload,
                expected_byte_count=len(payload) + (mutation == "identity"),
                expected_sha256=digest,
            )
        # Then: authentication, closed shaping and numerical admission remain distinct refusals.
        if mechanism == "family" and kind == "graph" and mutation == "storage_mode":
            assert type(refusal.value) is CanonicalReferenceError
            assert str(refusal.value) == "numeric_mode must be exactly fp32 or bf16"
        assert digest

    @pytest.mark.parametrize(
        "mechanism",
        (pytest.param("canonical", id="canonical"), pytest.param("family", id="family-adapter")),
    )
    @pytest.mark.parametrize(
        "cause",
        (
            pytest.param("absent_binding", id="absent-binding"),
            pytest.param("unknown_route", id="unknown-route"),
            pytest.param("family", id="missing-family"),
            pytest.param("dtype", id="missing-dtype"),
        ),
    )
    def should_preserve_each_real_unresolved_route_cause_in_family_resolution(
        self, retained_inputs: PrivateFixtureInputs, cause: str, mechanism: str
    ) -> None:
        # Given: one saved requirement and controlled missing admission inputs, not engine evidence.
        reference = retained_inputs.case_references("1a", "fp32")["phase01_forward_tolerance"]
        payload = retained_inputs.read(reference)
        decoder: Callable[..., Any] = (
            canonical_graph.decode_tolerance_asset
            if mechanism == "canonical"
            else decode_tolerance_asset
        )
        catalog_factory: Callable[[], Any] = (
            canonical_envelope.canonical_elementary_envelope_catalog
            if mechanism == "canonical"
            else canonical_elementary_envelope_catalog
        )
        binding_type: Callable[..., Any] = (
            canonical_resolution.ElementaryRouteBinding
            if mechanism == "canonical"
            else ElementaryRouteBinding
        )
        resolver: Callable[..., Any] = (
            canonical_resolution.resolve_effective_absolute_bounds
            if mechanism == "canonical"
            else resolve_effective_absolute_bounds
        )
        no_evidence_type = (
            canonical_resolution.NoEvidence if mechanism == "canonical" else NoEvidence
        )
        asset = decoder(payload, expected_byte_count=len(payload), expected_sha256=reference.sha256)
        requirement = next(
            item for item in asset.route_envelope_requirements if item.function_family == "division"
        )
        catalog = catalog_factory()
        route = catalog.routes[0].catalog_route_id
        if cause == "family":
            requirement = replace(requirement, function_family="exp")
        elif cause == "dtype":
            envelope = next(
                item
                for item in catalog.routes[0].function_envelopes
                if item.function_family == "division"
            )
            dtype: Literal["binary32", "binary64"] = (
                "binary64" if envelope.evaluation_dtype == "binary32" else "binary32"
            )
            coefficient = replace(requirement.ulp_coefficients[0], evaluation_dtype=dtype)
            requirement = replace(requirement, ulp_coefficients=(coefficient,))
        bindings = (
            ()
            if cause == "absent_binding"
            else (
                binding_type(
                    requirement_id=requirement.requirement_id,
                    catalog_route_id="fixture_missing_route" if cause == "unknown_route" else route,
                ),
            )
        )
        # When: the actual family resolver handles every required route, with none dropped.
        result = resolver(
            concrete_absolute_floors={
                row.comparison_id: row.concrete_absolute_floor for row in asset.comparisons
            },
            requirements=(requirement,),
            bindings=bindings,
            catalog=catalog,
        )
        # Then: all four missing causes preserve the same exact unresolved requirement identity.
        assert type(result) is no_evidence_type
        assert result.reason_id == "unresolved_elementary_function_envelope"
        assert result.unresolved_requirement_ids == (requirement.requirement_id,)
