"""Direct unit and refusal tests for captured parameter fingerprints and optimizer judging."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import rfc8785
from kamerton_canonical.configuration import ModelConfiguration, plan_parameter_shapes
from kamerton_canonical.configuration.parameter_shapes import ParameterShapePlan
from kamerton_canonical.diagnostics.elementary_envelope import (
    canonical_elementary_envelope_catalog,
)
from kamerton_canonical.diagnostics.tolerance_calibration import CalibratedToleranceScope
from kamerton_canonical.diagnostics.tolerance_resolution import ElementaryRouteBinding
from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.optimizer.state_persistence.state_artifact import (
    decode_optimizer_state_artifact,
)
from kamerton_canonical.optimizer.tolerance.tolerance_asset_codec import (
    decode_optimizer_tolerance_asset,
)
from kamerton_canonical.runner.current_answers.placement import answer_directory
from kamerton_canonical.runner.suite.suite_records import encode_case_manifest
from kamerton_python_shared.initialization.values import materialize_host_parameters
from kamerton_python_shared.parameters.captured_bytes import captured_parameter_fingerprint
from kamerton_python_shared.selftest.optimizer_comparison import (
    JudgedOptimizerCapture,
    SelftestParameterRegistryPort,
    judge_optimizer_capture,
)
from kamerton_python_shared.selftest.optimizer_sources import retained_optimizer_payloads
from numpy.typing import NDArray

from kamerton_jax.runner.selftest.selftest_fixtures import load_build_selftest_fixtures
from kamerton_jax.runner.selftest.selftest_optimizer_capture import authenticated_optimizer_capture
from kamerton_jax.runner.selftest.selftest_optimizer_inputs import (
    PreparedOptimizerSelftest,
    prepare_optimizer_selftest,
    retained_parameter_identity,
)
from runner.selftest.test_selftest_graph_source import _SOURCE_ROOT, _request


def _host_parameters(
    width: int = 1,
) -> tuple[ParameterShapePlan, dict[str, NDArray[np.float32]]]:
    model = ModelConfiguration(
        input_width=width,
        model_width=width,
        intermediate_width=width,
        block_count=1,
        output_width=width,
        output_bias=True,
        rms_epsilon=1.0,
    )
    plan = plan_parameter_shapes(model)
    material = materialize_host_parameters(model, plan, 0)
    values = {
        entry.descriptor.name.canonical_name: np.frombuffer(
            entry.payload_bytes, dtype="<f4"
        ).reshape(entry.descriptor.shape.dimensions)
        for entry in material
    }
    return plan, values


def _authenticated_capture(
    tmp_path: Path, roster_id: str
) -> tuple[PreparedOptimizerSelftest, JudgedOptimizerCapture]:
    fixtures = load_build_selftest_fixtures(_SOURCE_ROOT, _request(tmp_path).requested_execution)
    prepared = prepare_optimizer_selftest(fixtures, roster_id, 1)
    capture = authenticated_optimizer_capture(
        prepared.configuration,
        prepared.parameters,
        prepared.parameter_identity,
        prepared.state,
        prepared.descriptor_identity,
    )
    return prepared, capture


def test_should_preserve_seed_zero_kat_when_captured_parameters_are_fingerprinted() -> None:
    # Given: the one-wide seed-zero PRNG host parameter initialization snapshot.
    plan, parameters = _host_parameters(width=1)
    # When: captured_parameter_fingerprint hashes the complete ordered registry.
    digest = captured_parameter_fingerprint(plan, parameters)
    # Then: the exact canonical seed-zero KAT fingerprint is preserved.
    assert digest == "b4ce620ba9ffc6f93c9601d17ed6dcadbedd69e9e38953e942edc925b48a5bab"


@pytest.mark.parametrize(
    ("fault", "expected_message"),
    (
        pytest.param("reversed-order", "inventory/order differs", id="reversed-order"),
        pytest.param("missing-entry", "inventory/order differs", id="missing-entry"),
        pytest.param("float64-dtype", "canonical finite fp32 tensor", id="float64-dtype"),
        pytest.param("wrong-shape", "canonical finite fp32 tensor", id="wrong-shape"),
        pytest.param("non-contiguous", "canonical finite fp32 tensor", id="non-contiguous"),
        pytest.param("nonfinite-inf", "canonical finite fp32 tensor", id="nonfinite-inf"),
    ),
)
def test_should_refuse_invalid_snapshot_when_captured_fingerprint_checks_invariants(
    fault: str, expected_message: str
) -> None:
    # Given: a complete two-wide FP32 snapshot with one concrete structural or numeric fault.
    plan, parameters = _host_parameters(width=2)
    matrix_name = next(
        name for name, tensor in parameters.items() if len(tensor.shape) == 2 and tensor.size >= 4
    )
    if fault == "reversed-order":
        parameters = dict(reversed(tuple(parameters.items())))
    elif fault == "missing-entry":
        parameters.pop(matrix_name)
    elif fault == "float64-dtype":
        parameters[matrix_name] = parameters[matrix_name].astype(np.float64)
    elif fault == "wrong-shape":
        parameters[matrix_name] = parameters[matrix_name].reshape(-1)
    elif fault == "non-contiguous":
        parameters[matrix_name] = np.asfortranarray(parameters[matrix_name])
        assert not parameters[matrix_name].flags.c_contiguous
    else:
        parameters[matrix_name] = np.full(parameters[matrix_name].shape, np.inf, dtype=np.float32)
    # When: captured_parameter_fingerprint inspects the mutated snapshot.
    # Then: malformed inventory, dtype, shape, contiguity, or finiteness is refused.
    with pytest.raises(ValueError, match=expected_message):
        captured_parameter_fingerprint(plan, parameters)


@pytest.mark.parametrize(
    "roster_id",
    (pytest.param("2a", id="adamw32"), pytest.param("3", id="hybrid-q8")),
)
def test_should_bind_authenticated_registry_when_selftest_port_measures_capture(
    tmp_path: Path, roster_id: str
) -> None:
    # Given: one authenticated retained optimizer capture for the selected variant.
    prepared, capture = _authenticated_capture(tmp_path, roster_id)
    plan = plan_parameter_shapes(prepared.configuration.model_configuration)
    port = SelftestParameterRegistryPort(plan, (capture,))
    registry = capture.result.parameter_registry
    # When: the checking-only port resolves specs, fingerprint, generation, and binding.
    specs = port.specifications(registry)
    fingerprint = port.fingerprint(registry)
    generation = port.generation_id(registry, fingerprint)
    bound = port.bind_generation(registry, generation, fingerprint)
    # Then: authenticated content and epoch stay exact and read-only.
    assert len(specs) == len(plan)
    assert fingerprint == prepared.parameter_identity.parameter_fingerprint
    assert generation == prepared.parameter_identity.parameter_generation_id
    assert set(bound) == set(registry)
    assert all(not tensor.flags.writeable for tensor in bound.values())


@pytest.mark.parametrize(
    ("fault", "expected_message"),
    (
        pytest.param("foreign-mapping", "original authenticated captured epoch", id="foreign-map"),
        pytest.param("forged-digest", "original authenticated captured epoch", id="forged-digest"),
        pytest.param("forged-generation", "does not match any actual capture", id="forged-epoch"),
    ),
)
def test_should_refuse_forged_registry_when_selftest_port_validates_epoch(
    tmp_path: Path, fault: str, expected_message: str
) -> None:
    # Given: one authenticated capture beside a foreign mapping or forged epoch/digest.
    prepared, capture = _authenticated_capture(tmp_path, "2a")
    plan = plan_parameter_shapes(prepared.configuration.model_configuration)
    port = SelftestParameterRegistryPort(plan, (capture,))
    registry = capture.result.parameter_registry

    def _invoke_fault() -> object:
        if fault == "foreign-mapping":
            return port.generation_id(dict(registry), capture.parameter_fingerprint)
        if fault == "forged-digest":
            return port.generation_id(registry, "0" * 64)
        return port.bind_generation(registry, "0" * 64, capture.parameter_fingerprint)

    # When: the checking port validates the planted fault.
    # Then: uncaptured mappings and crossed epochs are refused loudly.
    with pytest.raises(ValueError, match=expected_message):
        _invoke_fault()


def _optimizer_judge_payload(tmp_path: Path) -> dict[str, Any]:
    fixtures = load_build_selftest_fixtures(_SOURCE_ROOT, _request(tmp_path).requested_execution)
    prepared = prepare_optimizer_selftest(fixtures, "2a", 1)
    case = fixtures.case("2a", "fp32")
    next_parameters = fixtures.case_artifact(case, "apply01_next_parameters")
    next_state, next_identity = retained_optimizer_payloads(fixtures, case, "apply01_next")
    descriptor = decode_optimizer_state_artifact(
        next_state.descriptor_bytes,
        expected_byte_count=next_identity.byte_count,
        expected_sha256=next_identity.sha256,
    )
    parameter_identity = retained_parameter_identity(
        prepared.configuration, next_parameters, descriptor.parameter_generation_id
    )
    golden = authenticated_optimizer_capture(
        prepared.configuration, next_parameters, parameter_identity, next_state, next_identity
    )
    candidate = authenticated_optimizer_capture(
        prepared.configuration, next_parameters, parameter_identity, next_state, next_identity
    )
    tolerance = fixtures.case_artifact(case, "apply01_optimizer_tolerance")
    tolerance_digest = hashlib.sha256(tolerance).hexdigest()
    asset = decode_optimizer_tolerance_asset(
        tolerance, expected_byte_count=len(tolerance), expected_sha256=tolerance_digest
    )
    bindings = tuple(
        ElementaryRouteBinding(
            requirement_id=row.requirement_id, catalog_route_id="canonical_strict_math_v1"
        )
        for row in asset.route_envelope_requirements
    )
    scope = CalibratedToleranceScope(
        source_root=fixtures.source_root,
        calibration_data_directory=answer_directory(
            fixtures.source_root, "docs/evidence/goldens/tolerance-calibration"
        ),
        case_id=case.case_id,
        roster_id=case.roster_id,
        case_manifest_sha256=fixtures.case_manifest_sha256(case),
        phase_id="apply01",
        numeric_mode=case.numeric_mode,
        manifest_payload=encode_case_manifest(case),
    )
    return {
        "configuration": prepared.configuration,
        "golden": golden,
        "candidate": candidate,
        "tolerance": tolerance,
        "tolerance_sha256": tolerance_digest,
        "route_bindings": bindings,
        "catalog": canonical_elementary_envelope_catalog(),
        "scope": scope,
    }


def test_should_return_canonical_wire_verdict_when_optimizer_capture_is_judged(
    tmp_path: Path,
) -> None:
    # Given: authenticated retained apply01 captures and canonical tolerance metadata.
    arguments = _optimizer_judge_payload(tmp_path)
    # When: judge_optimizer_capture delegates to the canonical optimizer judge and wire encoder.
    payload = judge_optimizer_capture(**arguments)
    decoded = json.loads(payload)
    # Then: canonical RFC 8785 bytes carry a closed canonical verdict document.
    assert rfc8785.dumps(decoded) == payload
    assert set(decoded) in (
        {"status", "comparisons", "exact_failure_reason_ids"},
        {"status", "reason_id", "detail_ids"},
    )


@pytest.mark.parametrize(
    ("fault", "expected_error", "expected_message"),
    (
        pytest.param("foreign-golden", TypeError, "exact authenticated capture DTOs", id="golden"),
        pytest.param(
            "foreign-candidate", TypeError, "exact authenticated capture DTOs", id="candidate"
        ),
        pytest.param(
            "missing-optimizer", ValueError, "admitted optimizer configuration", id="no-optimizer"
        ),
        pytest.param("forged-tolerance", CanonicalReferenceError, "SHA-256", id="forged-tol"),
    ),
)
def test_should_refuse_invalid_inputs_when_optimizer_capture_judge_is_called(
    tmp_path: Path, fault: str, expected_error: type[Exception], expected_message: str
) -> None:
    # Given: valid optimizer-judge arguments with one concrete planted refusal fault.
    arguments = _optimizer_judge_payload(tmp_path)
    if fault == "foreign-golden":
        arguments["golden"] = object()
    elif fault == "foreign-candidate":
        arguments["candidate"] = object()
    elif fault == "missing-optimizer":
        arguments["configuration"] = replace(
            arguments["configuration"], optimizer_configuration=None
        )
    else:
        arguments["tolerance_sha256"] = "0" * 64
    # When: judge_optimizer_capture validates its arguments before judging.
    # Then: foreign DTOs, missing optimizer configuration, and forged digests are refused.
    with pytest.raises(expected_error, match=expected_message):
        judge_optimizer_capture(**arguments)
