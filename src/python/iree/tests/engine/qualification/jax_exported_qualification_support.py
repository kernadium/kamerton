"""Subprocess JAX StableHLO export and canonical 6/6 judging for the unified IREE route."""

from __future__ import annotations

import hashlib
import struct
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from kamerton_canonical.configuration import (
    ConfigurationRecord,
    derive_optimizer_state_compatibility,
    optimizer_state_compatibility_sha256,
    parse_configuration,
    validate_configuration,
)
from kamerton_canonical.optimizer.state_persistence.state_artifact import (
    OptimizerStateArtifact,
    encode_optimizer_state_artifact,
    payload_identity,
)
from kamerton_canonical.runner.protocol.protocol_records import decode_freeze_selection_json
from kamerton_canonical.tensorpack import (
    TensorDType,
    TensorRecord,
    decode_tensorpack,
    encode_tensorpack,
)
from kamerton_python_shared.optimizer.program.input_signatures import (
    decode_frozen_cohort_ordinals,
)
from kamerton_python_test_support.graph_qualification import (
    OptimizerPhaseJudgments,
    ScenarioPhaseContext,
    ScenarioPhaseJudgments,
    judge_scenario_graph_phase,
    judge_scenario_optimizer_phase,
    load_scenario_case_bundle,
    retain_scenario_judgments,
    scenario_forward_name,
)
from numpy.typing import NDArray

from kamerton_iree.engine.jax_exported import (
    ExportedOptimizerStepResult,
    ExportedScenarioManifest,
    compile_exported_bundle_for_arguments,
    execute_exported_graph,
    execute_exported_optimizer_step,
    export_configuration_stablehlo_bundle,
)
from kamerton_iree.kernels import execution_target
from kamerton_iree.kernels.execution_owner import KernelExecutionOwner
from kamerton_iree.kernels.runtime_owner import _query_runtime_identity
from kamerton_iree.tensorpack import GRAPH_RESOURCE_BUDGET

CPU_ROUTE: Mapping[str, str] = {
    "engine_id": "python_iree",
    "backend_id": "llvm_cpu",
    "provider_id": "iree_local_task",
    "configuration_id": "python_iree_test",
    "target_id": "cpu",
    "device_id": "cpu",
}
GPU_ROUTE: Mapping[str, str] = {
    "engine_id": "python_iree",
    "backend_id": "rocm",
    "provider_id": "iree_hip",
    "configuration_id": "python_iree_test",
    "target_id": "gpu",
    "device_id": "gpu:0",
}
_AOT_HIP_GFX1151_ARGS: tuple[str, ...] = (
    "--iree-input-type=stablehlo",
    "--iree-hal-target-device=hip",
    "--iree-dispatch-creation-enable-split-reduction",
    "--iree-rocm-target=gfx1151",
)


@contextmanager
def iree_route_runtime(route: Mapping[str, str], *, log_device: bool = False) -> Iterator[None]:
    """Run one qualification route in a scoped KernelExecutionOwner without global runtime leak."""
    target = (
        execution_target.HIP_TARGET if route is GPU_ROUTE else execution_target.LOCAL_TASK_TARGET
    )
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(execution_target._SELECTION, "current", target)
        owner = KernelExecutionOwner()
        try:
            with owner.activate():
                if log_device:
                    identity = _query_runtime_identity()
                    print(
                        f"IREE_DEVICE route={route['backend_id']} driver={identity.hal_driver} "
                        f"device={identity.hal_device_name} arch={identity.target_architecture}"
                    )
                yield
        finally:
            owner.close()


def export_scenario_stablehlo_bundle(
    source_root: Path,
    roster_id: str,
    output_directory: Path,
) -> ExportedScenarioManifest:
    """Export one scenario's StableHLO bundle via kamerton_iree's stdlib subprocess bridge."""
    bundle = load_scenario_case_bundle(source_root, roster_id)
    include_optimizer = any(phase.has_optimizer_phase() for phase in bundle.phases)
    return export_configuration_stablehlo_bundle(
        source_root,
        bundle.configuration_bytes,
        output_directory,
        include_optimizer=include_optimizer,
    )


def compile_scenario_for_hip_gfx1151_aot(manifest: ExportedScenarioManifest) -> dict[str, bytes]:
    """AOT-compile every graph and optimizer module in one manifest for AMD gfx1151."""

    return compile_exported_bundle_for_arguments(manifest, _AOT_HIP_GFX1151_ARGS)


def _decode_pack_map(payload: bytes) -> dict[str, TensorRecord]:
    digest = hashlib.sha256(payload).hexdigest()
    records = decode_tensorpack(
        payload, expected_sha256=digest, resource_budget=GRAPH_RESOURCE_BUDGET
    )
    return {record.name: record for record in records}


def _record_to_array(record: TensorRecord) -> NDArray[Any]:
    if record.dtype is TensorDType.FP32:
        return np.frombuffer(record.payload, dtype="<f4").copy().reshape(record.shape)
    if record.dtype is TensorDType.UINT8:
        return np.frombuffer(record.payload, dtype=np.uint8).copy().reshape(record.shape)
    if record.dtype is TensorDType.UINT32:
        return np.frombuffer(record.payload, dtype="<u4").copy().reshape(record.shape)
    raise ValueError(f"unsupported tensorpack input dtype for {record.name}: {record.dtype}")


def _array_to_record(name: str, array: NDArray[Any], dtype: TensorDType) -> TensorRecord:
    if dtype is TensorDType.BF16:
        payload = np.ascontiguousarray(array).view(np.uint16).astype("<u2", copy=False).tobytes("C")
    elif dtype is TensorDType.FP32:
        payload = np.ascontiguousarray(array, dtype="<f4").tobytes("C")
    elif dtype is TensorDType.UINT8:
        payload = np.ascontiguousarray(array, dtype=np.uint8).tobytes("C")
    else:
        raise ValueError(f"unsupported tensorpack output dtype for {name}: {dtype}")
    return TensorRecord(
        name=name,
        dtype=dtype,
        shape=tuple(int(dim) for dim in array.shape),
        payload=payload,
    )


def _encode_optimizer_outputs(
    manifest: ExportedScenarioManifest,
    configuration: tuple[ConfigurationRecord, str],
    executed: ExportedOptimizerStepResult,
    update_and_ledger: tuple[int, bytes],
) -> dict[str, bytes]:
    config_record, configuration_sha256 = configuration
    previous_updates, ledger_bytes = update_and_ledger
    optimizer = config_record.optimizer_configuration
    if optimizer is None:
        raise ValueError("optimizer output encoding requires an optimizer configuration")
    out_params = sorted(
        (
            _array_to_record(name, executed.parameters[name], TensorDType.FP32)
            for name in manifest.parameter_names
        ),
        key=lambda item: item.name.encode("utf-8"),
    )
    out_state = [
        TensorRecord(
            name="optimizer_state.update_count",
            dtype=TensorDType.UINT64,
            shape=(),
            payload=struct.pack("<Q", previous_updates + 1),
        ),
        *(
            _array_to_record(
                state_name,
                state_array,
                TensorDType.UINT8 if state_array.dtype == np.dtype(np.uint8) else TensorDType.FP32,
            )
            for state_name, state_array in executed.state_arrays.items()
        ),
    ]
    out_state.sort(key=lambda item: item.name.encode("utf-8"))
    params_bytes = encode_tensorpack(tuple(out_params))
    state_bytes = encode_tensorpack(tuple(out_state))
    compatibility = derive_optimizer_state_compatibility(config_record)
    descriptor = OptimizerStateArtifact(
        configuration_sha256=configuration_sha256,
        optimizer_state_compatibility=compatibility,
        optimizer_state_compatibility_sha256=optimizer_state_compatibility_sha256(compatibility),
        optimizer_variant=optimizer.optimizer_variant,
        parameter_generation_id=hashlib.sha256(params_bytes).hexdigest(),
        state_tensorpack=payload_identity(state_bytes),
        neuron_reset_generation_ledger=payload_identity(ledger_bytes),
    )
    return {
        "parameters": params_bytes,
        "descriptor": encode_optimizer_state_artifact(descriptor),
        "state": state_bytes,
        "ledger": ledger_bytes,
    }


def _capture_optimizer_phase(
    manifest: ExportedScenarioManifest,
    configuration: ConfigurationRecord,
    configuration_sha256: str,
    context: ScenarioPhaseContext,
    starting_parameters: Mapping[str, NDArray[Any]],
) -> OptimizerPhaseJudgments:
    if configuration.optimizer_configuration is None or manifest.cohort_count is None:
        raise ValueError("optimizer phase requires an optimizer configuration and cohort count")
    gradient_records = _decode_pack_map(
        context.read(f"{context.phase_id}_expected_gradient_snapshot")
    )
    gradients_by_name = {name: _record_to_array(rec) for name, rec in gradient_records.items()}
    state_records = _decode_pack_map(
        context.read(f"{context.phase_id}_starting_optimizer_state_tensorpack")
    )
    state_arrays_by_name = {
        name: _record_to_array(rec)
        for name, rec in state_records.items()
        if name != "optimizer_state.update_count"
    }
    ledger_bytes = context.read(f"{context.phase_id}_starting_neuron_reset_ledger")
    freeze_bytes = context.read(f"{context.phase_id}_freeze_selection")
    freeze_selection = decode_freeze_selection_json(
        configuration.model_configuration,
        freeze_bytes,
        expected_byte_count=len(freeze_bytes),
        expected_sha256=hashlib.sha256(freeze_bytes).hexdigest(),
    )
    frozen = decode_frozen_cohort_ordinals(
        freeze_selection.update_cohort_ordinals, configuration.model_configuration
    )
    activity = np.array(
        [0 if ordinal in frozen else 1 for ordinal in range(manifest.cohort_count)],
        dtype=np.uint8,
    )
    executed = execute_exported_optimizer_step(
        manifest, starting_parameters, gradients_by_name, state_arrays_by_name, activity
    )
    previous_updates = struct.unpack("<Q", state_records["optimizer_state.update_count"].payload)[0]
    observed = _encode_optimizer_outputs(
        manifest,
        (configuration, configuration_sha256),
        executed,
        (previous_updates, ledger_bytes),
    )
    return judge_scenario_optimizer_phase(context, observed)


def capture_and_judge_exported_scenario(
    source_root: Path,
    evidence_root: Path,
    roster_id: str,
    manifest: ExportedScenarioManifest,
) -> dict[str, ScenarioPhaseJudgments]:
    """Execute and canonically judge every graph and optimizer phase for one exported scenario."""

    bundle = load_scenario_case_bundle(source_root, roster_id)
    cfg_bytes = bundle.configuration_bytes
    cfg_sha256 = hashlib.sha256(cfg_bytes).hexdigest()
    configuration = validate_configuration(
        parse_configuration(
            cfg_bytes,
            expected_byte_count=len(cfg_bytes),
            expected_sha256=cfg_sha256,
        )
    )
    input_record = next(iter(_decode_pack_map(bundle.input_bytes).values()))
    target_record = next(iter(_decode_pack_map(bundle.target_bytes).values()))
    input_array = _record_to_array(input_record)
    target_array = _record_to_array(target_record)
    leaf_dtype_map = dict(
        zip(manifest.forward_leaf_names, manifest.forward_leaf_dtypes, strict=True)
    )

    results: dict[str, ScenarioPhaseJudgments] = {}
    for context in bundle.phases:
        param_records = _decode_pack_map(context.starting_parameters_bytes())
        params_by_name = {name: _record_to_array(rec) for name, rec in param_records.items()}
        graph = execute_exported_graph(manifest, params_by_name, input_array, target_array)
        forward_records = tuple(
            _array_to_record(
                leaf_name,
                graph.forward_arrays[leaf_name],
                TensorDType.BF16 if leaf_dtype_map[leaf_name] == "bf16" else TensorDType.FP32,
            )
            for leaf_name in manifest.forward_leaf_names
        )
        backward_records = (
            _array_to_record("loss", graph.loss, TensorDType.FP32),
            _array_to_record("input_gradient", graph.input_gradient, TensorDType.BF16),
            *(
                _array_to_record(
                    param_name, graph.parameter_gradients[param_name], TensorDType.FP32
                )
                for param_name in manifest.parameter_names
            ),
        )
        optimizer_judgments = (
            _capture_optimizer_phase(manifest, configuration, cfg_sha256, context, params_by_name)
            if context.has_optimizer_phase()
            else None
        )
        results[context.phase_id] = ScenarioPhaseJudgments(
            forward=judge_scenario_graph_phase(
                context, "forward", forward_records, forward_name=scenario_forward_name
            ),
            backward=judge_scenario_graph_phase(context, "backward", backward_records),
            optimizer=optimizer_judgments,
        )
    retain_scenario_judgments(evidence_root, roster_id, results)
    return results
