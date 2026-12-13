"""CPU storage standing and a deliberate stop before actual Triton graph/optimizer device math."""

import hashlib
from dataclasses import replace

import pytest
import torch
from kamerton_canonical.runner.protocol.request_records import RequestedExecution

from kamerton_triton._internal import forward_runtime, torch_backend
from kamerton_triton.engine import _owned_tensor
from kamerton_triton.runner._ordinary_artifacts import FORWARD_RESOURCE_BUDGET
from kamerton_triton.runner._registered_routes import REGISTERED_EXECUTION_ROUTES
from kamerton_triton.runner.selftest._private_fixture_comparisons import (
    graph_tolerance,
    observations,
    optimizer_tolerance,
)
from kamerton_triton.runner.selftest._private_fixture_execution import PrivateFixtureExecution
from kamerton_triton.runner.selftest._private_fixture_inputs import PrivateFixtureInputs
from kamerton_triton.runner.selftest._private_fixture_records import (
    KnownAnswerRun,
    NumericalFixtureRun,
    TensorObservation,
)
from kamerton_triton.tensorpack import encode, read_tensor_pack


class DeviceMathReachedError(RuntimeError):
    """Sentinel, never a successful numerical result or GPU evidence."""


def selected_execution(dtype: str = "fp32") -> RequestedExecution:
    return next(
        execution
        for execution in REGISTERED_EXECUTION_ROUTES
        if execution.configuration_id == "graph_forward_test" and execution.compute_dtype == dtype
    )


def stand_at_cpu_storage(monkeypatch: pytest.MonkeyPatch) -> None:
    """Existing CPU device/finite-flag standing; neither is executed-device evidence."""
    anchor = torch_backend.admit_contiguous_tensor(torch.empty((1,), dtype=torch.float32))
    monkeypatch.setattr(forward_runtime, "create_device_anchor", lambda: anchor)
    monkeypatch.setattr(torch_backend, "has_executable_gpu_device", lambda _view: True)
    monkeypatch.setattr(torch_backend, "synchronize_current_stream", lambda _view: None)
    monkeypatch.setattr(_owned_tensor, "contains_nonfinite_float", lambda _views: False)


def synthetic_selftest_execution(
    inputs: PrivateFixtureInputs, dtype: str = "fp32"
) -> PrivateFixtureExecution:
    """Unequal test-owned receipts prove report plumbing only, never device execution."""
    execution = selected_execution(dtype)
    common = tuple(
        KnownAnswerRun(
            row["fixture_id"],
            row["input_sha256"],
            "synthetic-control",
            inputs.read(inputs.references[row["comparison"]["expected_sha256"]]),
            inputs.read(inputs.references[row["comparison"]["expected_sha256"]]),
        )
        for row in inputs.inventory["common_rows"]
    )
    references = inputs.case_references("1a", dtype)
    expected = tuple(
        inputs.read(references[f"phase01_expected_{phase}"]) for phase in ("forward", "backward")
    )
    actual, captured = _synthetic_packs(expected)
    graph = NumericalFixtureRun(
        "graph_case1a_forward_backward",
        execution,
        inputs.template("graph_case1a_forward_backward", dtype)["input_sha256"],
        tuple(
            references[role].sha256
            for role in ("configuration", "initial_parameters", "logical_input", "logical_target")
        ),
        tuple(references[f"phase01_{phase}_tolerance"].sha256 for phase in ("forward", "backward")),
        captured,
        tuple(
            graph_tolerance(inputs, references[f"phase01_{phase}_tolerance"])
            for phase in ("forward", "backward")
        ),
        actual_graph_payloads=actual,
        expected_graph_payloads=expected,
    )
    numerical = [graph]
    for variant in ("2a", "3"):
        references = inputs.case_references(variant, dtype)
        for index in range(1, 5):
            prefix = f"apply{index:02d}"
            roles = ("parameters", "optimizer_state_tensorpack")
            expected = tuple(inputs.read(references[f"{prefix}_next_{role}"]) for role in roles)
            actual, captured = _synthetic_packs(expected)
            numerical.append(
                NumericalFixtureRun(
                    f"optimizer_apply_kat.{variant}.{prefix}",
                    execution,
                    inputs.template("optimizer_apply_kat", dtype)["input_sha256"],
                    (
                        *(
                            references[f"{prefix}_starting_{role}"].sha256
                            for role in (*roles, "optimizer_state", "neuron_reset_ledger")
                        ),
                        references[f"{prefix}_expected_gradient_snapshot"].sha256,
                        references[f"{prefix}_freeze_selection"].sha256,
                        references["configuration"].sha256,
                    ),
                    (references[f"{prefix}_optimizer_tolerance"].sha256,),
                    captured,
                    (optimizer_tolerance(inputs, references[f"{prefix}_optimizer_tolerance"]),),
                    tuple(zip(roles, actual, strict=True)),
                    tuple(zip(roles, expected, strict=True)),
                )
            )
    return PrivateFixtureExecution(common, tuple(numerical))


def _synthetic_packs(
    expected: tuple[bytes, ...],
) -> tuple[tuple[bytes, ...], tuple[TensorObservation, ...]]:
    actual: list[bytes] = []
    captured: list[TensorObservation] = []
    for payload in expected:
        records = read_tensor_pack(
            payload, hashlib.sha256(payload).hexdigest(), FORWARD_RESOURCE_BUDGET
        ).records
        first, *rest = records
        mutated = (replace(first, payload=bytes([first.payload[0] ^ 1]) + first.payload[1:]), *rest)
        actual.append(encode(mutated, FORWARD_RESOURCE_BUDGET))
        captured.extend(observations(mutated, records))
    return tuple(actual), tuple(captured)
