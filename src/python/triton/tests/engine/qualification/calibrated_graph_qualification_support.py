"""Triton's BF16 GPU stores across all six retained scenarios, judged by TOL-001.

The cases' sources and the canonical verdicts come from the family's quality interpreter, which
carries the test harness's dependencies; the engine's math runs here, on the Triton runtime.
"""

import hashlib
import json
import os
import subprocess
from dataclasses import dataclass, replace
from io import BytesIO
from pathlib import Path
from typing import Final

import rfc8785
from kamerton_canonical.configuration import ModelConfiguration as CanonicalModelConfiguration
from kamerton_canonical.optimizer.state_persistence.state_artifact import (
    decode_optimizer_state_artifact,
    payload_identity,
)
from kamerton_canonical.runner.protocol.protocol_records import decode_freeze_selection_json

from kamerton_triton import engine, optimizer
from kamerton_triton._internal import forward_runtime
from kamerton_triton._internal.optimizer_device_adapter import (
    ParameterRegistrySource,
    TorchOptimizerDeviceOperations,
)
from kamerton_triton.configuration import (
    AdmittedConfiguration,
    parse_configuration,
    plan_parameter_shapes,
)
from kamerton_triton.data_type import TensorView
from kamerton_triton.engine.cache.cache_inventory import cache_inventory
from kamerton_triton.engine.cache.cache_persistence import capture_cache_records
from kamerton_triton.engine.training import backward
from kamerton_triton.kernels import KernelExecutionScope
from kamerton_triton.optimizer.persistence_codec import OptimizerStateArtifactPayloads
from kamerton_triton.runner._artifact_budgets import parameter_budget
from kamerton_triton.runner._ordinary_artifacts import FORWARD_RESOURCE_BUDGET
from kamerton_triton.runner._ordinary_execution import backward_payloads
from kamerton_triton.runner._state_configuration import target_configuration
from kamerton_triton.runner.training.optimizer_step import compose_optimizer_step
from kamerton_triton.tensorpack import encode, read_tensor_pack

_JUDGE: Final = Path(__file__).with_name("calibrated_case1b_judge.py")
_JUDGE_IMPORT_ROOTS: Final = (
    "src/python/shared/src",
    "canonical-reference/src",
    "canonical-reference",
    "tools/quality/src",
    "tools/test-harness/src",
    "tools/test-harness/tests",
)


@dataclass(frozen=True, slots=True)
class PreparedScenarioPhase:
    """Host-readable metadata for one prepared retained BF16 scenario phase."""

    phase_id: str
    has_optimizer: bool
    expected_forward_cache_names: tuple[str, ...]
    expected_backward_roles: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class RoleVerdictSummary:
    """Per-phase role totals returned by the canonical judge subprocess."""

    total_roles: int
    passed_roles: int
    calibration_control_gaps: int
    expected_passed_roles: int
    expected_control_gaps: int
    role_key_set_exact: bool
    exact_failure_count: int = 0


@dataclass(frozen=True, slots=True)
class ScenarioPhaseVerdictSummary:
    """Combined graph and optional optimizer verdict totals for one phase."""

    phase_id: str
    forward: RoleVerdictSummary
    backward: RoleVerdictSummary
    optimizer: RoleVerdictSummary | None


@dataclass(frozen=True, slots=True)
class PlantedNegativeControlVerdict:
    """Canonical judge rejection results for planted wrong graph and optimizer answers."""

    graph_rejected: bool
    optimizer_rejected: bool


def capture_case1b(root: Path, directory: Path) -> None:
    """Write case1b's sources, then the engine's own forward and backward stores of them."""

    _quality_child(root, "prepare", str(root), str(directory))
    configuration = _parse_directory_configuration(directory)
    parameters = (directory / "parameters.tensorpack").read_bytes()
    artifact = engine.authenticate_graph_parameters(configuration, parameters, _sha256(parameters))
    anchor = forward_runtime.create_device_anchor()
    device = engine.EngineDevice(anchor, forward_runtime.TorchEngineDeviceOperations())
    registry = engine.load_state(configuration, BytesIO(parameters), artifact, device).parameters
    inputs = (directory / "input.tensorpack").read_bytes()
    batch = _sha256(inputs)
    produced = engine.forward(configuration, registry, _bound(anchor, inputs), batch_identity=batch)
    (directory / "activation_cache.tensorpack").write_bytes(
        encode(
            capture_cache_records(configuration, registry, produced.activation_cache),
            FORWARD_RESOURCE_BUDGET,
        )
    )
    target = _bound(anchor, (directory / "target.tensorpack").read_bytes())
    result = backward(configuration, registry, produced, target)
    for name, stored in backward_payloads(
        configuration, result, registry.parameter_generation_id, batch
    ).items():
        (directory / f"{name}.tensorpack").write_bytes(stored)


def judge_case1b(
    root: Path, directory: Path, *, largest_logit_halved: bool = False
) -> dict[str, bool | str]:
    """Each stored role's verdict (True or False), or the judge's reason for giving none."""

    option = ("largest-logit-halved",) if largest_logit_halved else ()
    verdicts: dict[str, bool | str] = json.loads(
        _quality_child(root, "judge", str(root), str(directory), *option)
    )
    return verdicts


def prepare_scenario_sources(
    root: Path, directory: Path, roster_id: str
) -> tuple[PreparedScenarioPhase, ...]:
    """Prepare one retained BF16 scenario's authenticated inputs on host."""

    raw_phases: list[dict[str, object]] = json.loads(
        _quality_child(root, "prepare-scenario", str(root), str(directory), roster_id)
    )
    return tuple(
        PreparedScenarioPhase(
            phase_id=str(entry["phase_id"]),
            has_optimizer=bool(entry["has_optimizer"]),
            expected_forward_cache_names=tuple(
                str(item) for item in _require_str_list(entry["expected_forward_cache_names"])
            ),
            expected_backward_roles=tuple(
                str(item) for item in _require_str_list(entry["expected_backward_roles"])
            ),
        )
        for entry in raw_phases
    )


def authenticate_prepared_scenario_on_host(
    directory: Path, phases: tuple[PreparedScenarioPhase, ...]
) -> AdmittedConfiguration:
    """Authenticate prepared scenario inputs and check Triton cache/backward inventories on host."""

    configuration = _parse_directory_configuration(directory)
    canonical_model = target_configuration(configuration).model_configuration
    cache_names = {spec.name for spec in cache_inventory(configuration)}
    expected_backward = {"loss", "input_gradient"} | {
        item.name.canonical_name
        for item in plan_parameter_shapes(configuration.model_configuration)
    }
    for phase in phases:
        phase_dir = directory / phase.phase_id
        parameters = (phase_dir / "starting_parameters.tensorpack").read_bytes()
        engine.authenticate_graph_parameters(configuration, parameters, _sha256(parameters))
        if not set(phase.expected_forward_cache_names) <= cache_names:
            raise AssertionError(
                f"prepared forward cache names missing from Triton inventory for {phase.phase_id}"
            )
        if set(phase.expected_backward_roles) != expected_backward:
            raise AssertionError(
                f"prepared backward roles differ from Triton inventory for {phase.phase_id}"
            )
        if phase.has_optimizer:
            _authenticate_optimizer_inputs(configuration, canonical_model, phase_dir)
    return configuration


def capture_scenario(root: Path, directory: Path, roster_id: str) -> None:
    """Capture Triton's BF16 GPU graph and optimizer stores for every phase of one scenario."""

    phases = prepare_scenario_sources(root, directory, roster_id)
    configuration = _parse_directory_configuration(directory)
    anchor = forward_runtime.create_device_anchor()
    device = engine.EngineDevice(anchor, forward_runtime.TorchEngineDeviceOperations())
    inputs = (directory / "input.tensorpack").read_bytes()
    target_bytes = (directory / "target.tensorpack").read_bytes()
    batch = _sha256(inputs)
    for phase in phases:
        phase_dir = directory / phase.phase_id
        parameters = (phase_dir / "starting_parameters.tensorpack").read_bytes()
        _capture_graph_phase(
            configuration, device, phase_dir, parameters, (inputs, target_bytes, batch)
        )
        if phase.has_optimizer:
            _capture_optimizer_phase(configuration, device, phase_dir, parameters)


def judge_scenario(
    root: Path, directory: Path, roster_id: str
) -> tuple[ScenarioPhaseVerdictSummary, ...]:
    """Judge captured Triton stores for one scenario via the shared canonical judge subprocess."""

    raw_summary: dict[str, dict[str, object]] = json.loads(
        _quality_child(root, "judge-scenario", str(root), str(directory), roster_id)
    )
    return _parse_scenario_summary(raw_summary)


def verify_golden_transport(
    root: Path, directory: Path, roster_id: str
) -> tuple[ScenarioPhaseVerdictSummary, ...]:
    """Verify Triton's judge subprocess and cache-key join against retained goldens on host."""

    raw_summary: dict[str, dict[str, object]] = json.loads(
        _quality_child(root, "verify-golden-transport", str(root), str(directory), roster_id)
    )
    return _parse_scenario_summary(raw_summary)


def verify_phase_tables(root: Path) -> bool:
    """Verify two-way scenario phase, calibration-row, and apply-parameter closure on host."""

    payload: dict[str, bool] = json.loads(_quality_child(root, "verify-phase-tables", str(root)))
    return bool(payload["phase_tables_closed"])


def verify_planted_negative_controls(root: Path) -> PlantedNegativeControlVerdict:
    """Verify that the canonical judge rejects planted wrong graph and optimizer stores."""

    payload: dict[str, bool] = json.loads(
        _quality_child(root, "verify-planted-negatives", str(root))
    )
    return PlantedNegativeControlVerdict(
        graph_rejected=bool(payload["graph_rejected"]),
        optimizer_rejected=bool(payload["optimizer_rejected"]),
    )


def _capture_graph_phase(
    configuration: AdmittedConfiguration,
    device: engine.EngineDevice,
    phase_dir: Path,
    parameters: bytes,
    batch_inputs: tuple[bytes, bytes, str],
) -> None:
    inputs, target_bytes, batch = batch_inputs
    artifact = engine.authenticate_graph_parameters(configuration, parameters, _sha256(parameters))
    registry = engine.load_state(configuration, BytesIO(parameters), artifact, device).parameters
    produced = engine.forward(
        configuration, registry, _bound(device.anchor, inputs), batch_identity=batch
    )
    (phase_dir / "activation_cache.tensorpack").write_bytes(
        encode(
            capture_cache_records(configuration, registry, produced.activation_cache),
            FORWARD_RESOURCE_BUDGET,
        )
    )
    result = backward(configuration, registry, produced, _bound(device.anchor, target_bytes))
    for name, stored in backward_payloads(
        configuration, result, registry.parameter_generation_id, batch
    ).items():
        (phase_dir / f"{name}.tensorpack").write_bytes(stored)


def _capture_optimizer_phase(
    configuration: AdmittedConfiguration,
    device: engine.EngineDevice,
    phase_dir: Path,
    parameters: bytes,
) -> None:
    descriptor_bytes = (phase_dir / "starting_optimizer_state.json").read_bytes()
    state_bytes = (phase_dir / "starting_optimizer_state.tensorpack").read_bytes()
    ledger_bytes = (phase_dir / "starting_neuron_reset_ledger.json").read_bytes()
    descriptor = decode_optimizer_state_artifact(
        descriptor_bytes,
        expected_byte_count=len(descriptor_bytes),
        expected_sha256=_sha256(descriptor_bytes),
    )
    artifact = replace(
        engine.authenticate_graph_parameters(configuration, parameters, _sha256(parameters)),
        parameter_generation_id=descriptor.parameter_generation_id,
    )
    loaded_parameters = engine.load_state(
        configuration, BytesIO(parameters), artifact, device
    ).parameters
    operations = TorchOptimizerDeviceOperations()
    loaded = optimizer.load_state(
        configuration,
        ParameterRegistrySource(loaded_parameters),
        OptimizerStateArtifactPayloads(
            descriptor_bytes=descriptor_bytes,
            state_tensorpack_bytes=state_bytes,
            neuron_reset_generation_ledger_bytes=ledger_bytes,
        ),
        payload_identity(descriptor_bytes),
        operations,
    )
    gradients = _restore_phase_gradients(configuration, device.anchor, loaded_parameters, phase_dir)
    freeze_bytes = (phase_dir / "freeze_selection.json").read_bytes()
    freeze_selection = decode_freeze_selection_json(
        target_configuration(configuration).model_configuration,
        freeze_bytes,
        expected_byte_count=len(freeze_bytes),
        expected_sha256=_sha256(freeze_bytes),
    )
    next_parameters, next_state = compose_optimizer_step(
        configuration,
        loaded_parameters,
        gradients,
        loaded.optimizer_state,
        freeze_selection=freeze_selection,
    )
    next_parameter_bytes, _artifact = engine.capture_state(configuration, next_parameters)
    dumped = optimizer.dump_state(
        configuration,
        ParameterRegistrySource(next_parameters),
        optimizer.OptimizerStateAndLedger(
            optimizer_state=next_state,
            neuron_reset_generation_ledger=loaded.neuron_reset_generation_ledger,
        ),
        operations,
    ).payloads
    (phase_dir / "next_parameters.tensorpack").write_bytes(next_parameter_bytes)
    (phase_dir / "next_optimizer_state.json").write_bytes(dumped.descriptor_bytes)
    (phase_dir / "next_optimizer_state.tensorpack").write_bytes(dumped.state_tensorpack_bytes)
    (phase_dir / "next_neuron_reset_ledger.json").write_bytes(
        dumped.neuron_reset_generation_ledger_bytes
    )


def _restore_phase_gradients(
    configuration: AdmittedConfiguration,
    anchor: TensorView,
    parameters: engine.ParameterRegistry,
    phase_dir: Path,
) -> engine.GradientRegistry:
    gradient_bytes = (phase_dir / "expected_gradient_snapshot.tensorpack").read_bytes()
    gradient_sha = _sha256(gradient_bytes)
    records = read_tensor_pack(
        gradient_bytes, gradient_sha, parameter_budget(configuration)
    ).records
    by_name = {record.name: record for record in records}
    return engine.GradientRegistry.restore(
        parameters,
        tuple(
            (
                item.name.canonical_name,
                forward_runtime.bind_source_record(
                    anchor,
                    by_name[item.name.canonical_name].shape,
                    by_name[item.name.canonical_name].element_data_type,
                    by_name[item.name.canonical_name].payload,
                ),
            )
            for item in parameters
        ),
        configuration.configuration_sha256,
        KernelExecutionScope(gradient_sha, parameters.parameter_generation_id),
    )


def _authenticate_optimizer_inputs(
    configuration: AdmittedConfiguration,
    canonical_model: CanonicalModelConfiguration,
    phase_dir: Path,
) -> None:
    descriptor_bytes = (phase_dir / "starting_optimizer_state.json").read_bytes()
    decode_optimizer_state_artifact(
        descriptor_bytes,
        expected_byte_count=len(descriptor_bytes),
        expected_sha256=_sha256(descriptor_bytes),
    )
    gradient_bytes = (phase_dir / "expected_gradient_snapshot.tensorpack").read_bytes()
    read_tensor_pack(gradient_bytes, _sha256(gradient_bytes), parameter_budget(configuration))
    freeze_bytes = (phase_dir / "freeze_selection.json").read_bytes()
    decode_freeze_selection_json(
        canonical_model,
        freeze_bytes,
        expected_byte_count=len(freeze_bytes),
        expected_sha256=_sha256(freeze_bytes),
    )


def _parse_directory_configuration(directory: Path) -> AdmittedConfiguration:
    payload = rfc8785.dumps(json.loads((directory / "configuration.json").read_text()))
    return parse_configuration(
        payload, expected_byte_count=len(payload), expected_sha256=_sha256(payload)
    )


def _parse_role_summary(raw: object) -> RoleVerdictSummary:
    if not isinstance(raw, dict):
        raise TypeError("role summary payload must be a JSON object")
    return RoleVerdictSummary(
        total_roles=int(raw["total_roles"]),
        passed_roles=int(raw["passed_roles"]),
        calibration_control_gaps=int(raw["calibration_control_gaps"]),
        expected_passed_roles=int(raw["expected_passed_roles"]),
        expected_control_gaps=int(raw["expected_control_gaps"]),
        role_key_set_exact=bool(raw["role_key_set_exact"]),
        exact_failure_count=int(raw.get("exact_failure_count", 0)),
    )


def _parse_scenario_summary(
    raw: dict[str, dict[str, object]],
) -> tuple[ScenarioPhaseVerdictSummary, ...]:
    return tuple(
        ScenarioPhaseVerdictSummary(
            phase_id=phase_id,
            forward=_parse_role_summary(entry["forward"]),
            backward=_parse_role_summary(entry["backward"]),
            optimizer=(
                None if entry["optimizer"] is None else _parse_role_summary(entry["optimizer"])
            ),
        )
        for phase_id, entry in sorted(raw.items())
    )


def _require_str_list(value: object) -> list[str]:
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise TypeError("expected list of strings from qualification judge subprocess")
    return value


def _quality_child(root: Path, *arguments: str) -> str:
    completed = subprocess.run(
        [str(root / ".venv/bin/python"), "-B", str(_JUDGE), *arguments],
        env={
            **os.environ,
            "PYTHONPATH": os.pathsep.join(str(root / entry) for entry in _JUDGE_IMPORT_ROOTS),
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONNOUSERSITE": "1",
        },
        capture_output=True,
        timeout=120,
        check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            f"Triton qualification judge subprocess failed (rc={completed.returncode}): "
            f"{completed.stderr.decode(errors='replace').strip()}"
        )
    return completed.stdout.decode()


def _bound(anchor: TensorView, payload: bytes) -> TensorView:
    pack = read_tensor_pack(payload, _sha256(payload), FORWARD_RESOURCE_BUDGET)
    record = pack.records[0]
    return forward_runtime.bind_source_record(
        anchor, record.shape, record.element_data_type, record.payload
    )


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()
