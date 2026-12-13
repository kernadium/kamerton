"""Fresh-process facade imports remain static, SDK-free, and contract-bound."""

import dataclasses
import os
import subprocess
import sys
from typing import Any

import pytest
from kamerton_python_shared.diagnostics import raw as shared_diagnostics_raw
from kamerton_python_shared.diagnostics.raw import DiagnosticError
from kamerton_python_shared.random_known_answer_payloads import (
    normal_known_answer_payload as shared_normal_known_answer_payload,
)
from kamerton_python_shared.random_known_answer_payloads import (
    permutation_known_answer_payload as shared_permutation_known_answer_payload,
)

import kamerton_iree.diagnostics as iree_diagnostics
import kamerton_iree.optimizer as iree_optimizer
import kamerton_iree.optimizer.errors as iree_optimizer_errors
import kamerton_iree.random_number_generation.known_answers as iree_rng_known_answers
from kamerton_iree.kernels.route_evidence import IreeRouteEvidence
from kamerton_iree.optimizer.errors import (
    OptimizerStateError,
    OptimizerStateErrorCode,
)


@pytest.mark.parametrize(
    "module_name",
    (
        pytest.param("kamerton_iree", id="public-root-first"),
        pytest.param("kamerton_iree.engine", id="engine-first"),
        pytest.param("kamerton_iree.optimizer", id="optimizer-first"),
        pytest.param("kamerton_iree.diagnostics", id="diagnostics-first"),
        pytest.param("kamerton_iree.runner", id="runner-first"),
        pytest.param("kamerton_iree.random_number_generation.known_answers", id="rng-first"),
        pytest.param("kamerton_iree._internal.iree_runtime_api", id="runtime-api-first"),
    ),
)
def test_should_bind_static_exports_without_sdk_when_a_fresh_process_imports_facades(
    module_name: str,
) -> None:
    # Given: a fresh process and an import guard, not a cached SDK or device substitute.
    source = """
import builtins
import importlib
import sys
original = builtins.__import__
def guarded(name, *arguments, **keywords):
    if name == 'iree' or name.startswith('iree.'):
        raise AssertionError('facade import opened SDK: ' + name)
    return original(name, *arguments, **keywords)
builtins.__import__ = guarded
importlib.import_module(sys.argv[1])
import kamerton_iree
import kamerton_iree.diagnostics
import kamerton_iree.engine
import kamerton_iree.optimizer
import kamerton_iree.random_number_generation.known_answers
import kamerton_iree.runner
for owner in (
    kamerton_iree,
    kamerton_iree.diagnostics,
    kamerton_iree.engine,
    kamerton_iree.optimizer,
    kamerton_iree.random_number_generation.known_answers,
    kamerton_iree.runner,
):
    assert '__getattr__' not in vars(owner)
    assert all(name in vars(owner) for name in owner.__all__)
assert not any(name == 'iree' or name.startswith('iree.') for name in sys.modules)
print('static-owned-exports-without-sdk')
"""
    environment = dict(os.environ)
    environment["PYTHONPATH"] = os.pathsep.join(sys.path)
    # When: any facade or version-checked adapter is imported first.
    process = subprocess.run(
        [sys.executable, "-B", "-c", source, module_name],
        env=environment,
        capture_output=True,
        timeout=30,
        check=False,
    )
    # Then: all existing exports bind eagerly without lazy dispatch or native SDK imports.
    assert process.returncode == 0, process.stderr.decode()
    assert process.stdout == b"static-owned-exports-without-sdk\n"


def test_should_expose_typed_optimizer_errors_when_optimizer_facade_is_used() -> None:
    # Given: typed error exports on kamerton_iree.optimizer and kamerton_iree.optimizer.errors.
    error = OptimizerStateError(OptimizerStateErrorCode.INVALID_ARTIFACT, "corrupt state bytes")
    # When: inspecting exported error surfaces and enum values.
    code_values = [member.value for member in OptimizerStateErrorCode]
    # Then: both modules expose the exact typed error surface and preserve error metadata.
    assert iree_optimizer.__all__ == iree_optimizer_errors.__all__
    assert isinstance(error, RuntimeError)
    assert error.code is OptimizerStateErrorCode.INVALID_ARTIFACT
    assert str(error) == "corrupt state bytes"
    assert len(code_values) == len(set(code_values)) and all(code_values)


def test_should_forward_shared_diagnostics_and_refuse_invalid_request_when_facade_is_called() -> (
    None
):
    # Given: the kamerton_iree.diagnostics facade re-exporting shared Python diagnostics.
    invalid_request: Any = {"not": "a request"}
    # When: inspecting facade bindings and invoking propose_reset_plan with an invalid payload.
    # Then: all three entrypoints bind the shared implementations and fail closed on wrong types.
    assert iree_diagnostics.inspect is shared_diagnostics_raw.inspect
    assert iree_diagnostics.propose_reset_plan is shared_diagnostics_raw.propose_reset_plan
    assert (
        iree_diagnostics.validate_completed_reset is shared_diagnostics_raw.validate_completed_reset
    )
    with pytest.raises(DiagnosticError, match="requires an exact request"):
        iree_diagnostics.propose_reset_plan(invalid_request)


def test_should_preserve_frozen_route_evidence_fields_when_constructed() -> None:
    # Given: a complete IreeRouteEvidence record describing one compiled invocation.
    evidence = IreeRouteEvidence(
        compiler_version="3.0",
        runtime_version="3.0",
        rocm_version="not_used",
        compiler_target_device="local-task",
        target_architecture="host-cpu",
        hal_driver="local-task",
        hal_device_id="0",
        hal_device_name="default",
        hal_device_path="",
        hal_devices_enumerated=1,
        stablehlo_module_sha256="a" * 64,
        vmfb_sha256="b" * 64,
        numeric_route="bf16_exported",
        reduction_route="binary32",
        contraction_policy="compiler_selected",
        nonfinite_status_route="device_all_finite",
        input_transfer_route="staged_hal",
        layout_materialization_count=0,
    )
    # When: inspecting its field inventory and attempting an in-place mutation.
    field_names = tuple(field.name for field in dataclasses.fields(IreeRouteEvidence))
    # Then: all 18 route provenance fields remain frozen against mutation.
    assert len(field_names) == 18
    mutable_evidence: Any = evidence
    with pytest.raises(dataclasses.FrozenInstanceError):
        mutable_evidence.hal_driver = "hip"


def test_should_forward_rng_known_answers_when_philox_vector_is_evaluated() -> None:
    # Given: the official all-zero Philox4x32-10 test vector and published little-endian KAT bytes.
    document = {
        "vectors": [
            {
                "counter_words": ["0x00000000", "0x00000000", "0x00000000", "0x00000000"],
                "key_words": ["0x00000000", "0x00000000"],
            }
        ]
    }
    expected_kat = bytes.fromhex("d5e827668dc569e14cac57bcd8db009b")
    # When: invoking permutation_known_answer_payload through kamerton_iree's RNG facade.
    payload = iree_rng_known_answers.permutation_known_answer_payload(document)
    # Then: the facade binds the shared implementations and produces the exact published KAT bytes.
    assert iree_rng_known_answers.normal_known_answer_payload is shared_normal_known_answer_payload
    assert (
        iree_rng_known_answers.permutation_known_answer_payload
        is shared_permutation_known_answer_payload
    )
    assert payload == expected_kat
