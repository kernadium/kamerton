"""Private actual stores joined to retained canonical goldens; no new judge."""

import dataclasses
import hashlib
import json
from collections.abc import Mapping
from io import BytesIO
from pathlib import Path
from typing import Final, Literal

import rfc8785
from kamerton_benchmark.jsonio import JsonObject
from kamerton_canonical.diagnostics.native_graph_comparison import NativeGraphRoleJudgment
from kamerton_canonical.optimizer.state_persistence.state_artifact import (
    PayloadIdentity,
    decode_optimizer_state_artifact,
)
from kamerton_canonical.runner.current_answers.placement import answer_directory
from kamerton_canonical.runner.protocol.protocol_records import decode_freeze_selection_json
from kamerton_canonical.runner.protocol.request_records import RequestArtifactReference
from kamerton_canonical.tensorpack import TensorRecord, encode_tensor_records
from kamerton_python_shared.optimizer.checkpoint.records import OptimizerStateArtifactPayloads
from kamerton_python_shared.runner.artifact_formats import TENSORPACK_FORMAT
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
from native_graph_qualification_comparison import (
    judge_graph_stores,
    records,
    selected_case1b_manifest,
    selected_sources,
)
from native_graph_qualification_transport import retain_file

from engine.graph_test_support import require_rocm_anchor
from kamerton_jax import engine, optimizer
from kamerton_jax._internal import ordinary_runtime
from kamerton_jax.configuration import (
    ConfigurationRecord,
    parse_configuration,
    serialize_configuration,
    validate_configuration,
)
from kamerton_jax.data_type import TensorView
from kamerton_jax.engine.cache.cache_persistence import capture_cache_records
from kamerton_jax.engine.differentiation.autodiff_configuration import backward_with_jax_grad
from kamerton_jax.engine.parameters.gradient_persistence import restore_gradient_records
from kamerton_jax.engine.parameters.graph_parameters import authenticate_graph_parameters
from kamerton_jax.optimizer.state import state_tensor_views
from kamerton_jax.runner._ordinary_admission import ORDINARY_BUDGET
from kamerton_jax.runner._ordinary_graph import backward_payloads, bind_record, tensor_records
from kamerton_jax.runner._ordinary_state_capture import capture_parameter_state
from kamerton_jax.runner.selftest.selftest_optimizer_inputs import retained_parameter_identity
from kamerton_jax.runner.training._apply_gradient import _gradient_records
from kamerton_jax.runner.training.optimizer_state import (
    compose_optimizer_state_dump,
    compose_optimizer_state_load,
)
from kamerton_jax.runner.training.optimizer_step import compose_optimizer_step

type Phase = Literal["forward", "backward"]

GPU_ROUTE: Final[Mapping[str, str]] = {
    "engine_id": "python_jax",
    "backend_id": "gpu_jax",
    "provider_id": "project_owned_jax",
    "target_id": "gpu",
    "device_id": "hip_gpu0",
}
CPU_ROUTE: Final[Mapping[str, str]] = {
    **GPU_ROUTE,
    "backend_id": "cpu_jax",
    "target_id": "cpu",
    "device_id": "cpu",
}


@dataclasses.dataclass(frozen=True, slots=True)
class _ScenarioRuntime:
    configuration: ConfigurationRecord
    anchor: TensorView
    batch: str
    input_record: TensorRecord
    target_record: TensorRecord


def _execution_fields(route: Mapping[str, str]) -> JsonObject:
    return {
        **route,
        "configuration_id": "jax_grad",
        "master_dtype": "fp32",
        "compute_dtype": "bf16",
        "accumulation_dtype": "fp32",
        "storage_dtype": "bf16",
        "materialization_permission": "none",
    }


def _validated_configuration(document: JsonObject) -> ConfigurationRecord:
    payload = rfc8785.dumps(document)
    parsed = parse_configuration(
        payload,
        expected_byte_count=len(payload),
        expected_sha256=hashlib.sha256(payload).hexdigest(),
    )
    return validate_configuration(parsed)


def prepared_sources(
    source_root: Path, route: Mapping[str, str] = GPU_ROUTE
) -> tuple[ConfigurationRecord, dict[str, bytes]]:
    fixture_root = answer_directory(source_root, "docs/evidence/goldens/v1")
    configuration, sources = selected_sources(
        source_root,
        fixture_root,
        selected_case1b_manifest(fixture_root, source_root=source_root),
        _execution_fields(route),
    )
    return _validated_configuration(configuration), sources


def forward_name(name: str) -> str:
    return "activation_cache." + ("output_projection" if name == "logits" else name)


def _route_anchor(route: Mapping[str, str]) -> TensorView:
    """The GPU route's physical ROCm anchor, or the selected CPU route's start-up anchor."""
    if route["device_id"] == CPU_ROUTE["device_id"]:
        return ordinary_runtime.create_device_anchor()
    return require_rocm_anchor()


def _execute_graph_records(
    runtime: _ScenarioRuntime, parameter_bytes: bytes
) -> tuple[tuple[TensorRecord, ...], dict[str, bytes]]:
    artifact = authenticate_graph_parameters(
        runtime.configuration,
        parameter_bytes,
        hashlib.sha256(parameter_bytes).hexdigest(),
        ORDINARY_BUDGET,
    )
    registry = engine.load_state(
        runtime.configuration,
        BytesIO(parameter_bytes),
        artifact,
        runtime.anchor,
        resource_budget=ORDINARY_BUDGET,
    ).parameters
    produced = engine.forward(
        runtime.configuration,
        registry,
        bind_record(runtime.anchor, runtime.input_record),
        batch_identity=runtime.batch,
    )
    cache = capture_cache_records(runtime.configuration, registry, produced.activation_cache)
    backward_result = backward_with_jax_grad(
        runtime.configuration,
        registry,
        produced,
        bind_record(runtime.anchor, runtime.target_record),
    )
    reverse = backward_payloads(
        runtime.configuration, backward_result, registry.parameter_generation_id, runtime.batch
    )
    return cache, reverse


def capture_and_judge(
    source_root: Path,
    evidence_root: Path,
    route: Mapping[str, str] = GPU_ROUTE,
) -> dict[Phase, tuple[NativeGraphRoleJudgment, ...]]:
    """Execute only engine-owned math; expected records enter after actual capture.

    Each route is judged only against the canonical goldens under the case's own tolerance
    asset; no route's numbers judge another route.
    """
    configuration, sources = prepared_sources(source_root, route)
    batch = hashlib.sha256(sources["input"]).hexdigest()
    runtime = _ScenarioRuntime(
        configuration=configuration,
        anchor=_route_anchor(route),
        batch=batch,
        input_record=tensor_records(sources["input"], batch)[0],
        target_record=tensor_records(
            sources["target"], hashlib.sha256(sources["target"]).hexdigest()
        )[0],
    )
    cache, reverse = _execute_graph_records(runtime, sources["parameters"])
    actual = records(reverse["backward_output"]) + records(reverse["gradient_snapshot"])
    retain_file(
        evidence_root, "activation_cache.tensorpack", encode_tensor_records(cache, ORDINARY_BUDGET)
    )
    for name, payload in reverse.items():
        retain_file(evidence_root, name + ".tensorpack", payload)
    retain_file(evidence_root, "configuration.json", serialize_configuration(configuration))
    for name, payload in sources.items():
        retain_file(evidence_root, "sources/" + name + ".tensorpack", payload)
    return judge_graph_stores(source_root, evidence_root, cache, actual, forward_name=forward_name)


def _optimizer_phase_inputs(
    context: ScenarioPhaseContext,
) -> tuple[OptimizerStateArtifactPayloads, PayloadIdentity, str]:
    descriptor_bytes = context.read(f"{context.phase_id}_starting_optimizer_state")
    descriptor_identity = PayloadIdentity(
        byte_count=len(descriptor_bytes), sha256=hashlib.sha256(descriptor_bytes).hexdigest()
    )
    descriptor = decode_optimizer_state_artifact(
        descriptor_bytes,
        expected_byte_count=descriptor_identity.byte_count,
        expected_sha256=descriptor_identity.sha256,
    )
    payloads = OptimizerStateArtifactPayloads(
        descriptor_bytes=descriptor_bytes,
        state_tensorpack_bytes=context.read(
            f"{context.phase_id}_starting_optimizer_state_tensorpack"
        ),
        neuron_reset_generation_ledger_bytes=context.read(
            f"{context.phase_id}_starting_neuron_reset_ledger"
        ),
    )
    return payloads, descriptor_identity, descriptor.parameter_generation_id


def _capture_and_judge_optimizer_phase(
    runtime: _ScenarioRuntime,
    context: ScenarioPhaseContext,
    parameter_bytes: bytes,
) -> OptimizerPhaseJudgments:
    payloads, descriptor_identity, generation_id = _optimizer_phase_inputs(context)
    registry = engine.load_state(
        runtime.configuration,
        BytesIO(parameter_bytes),
        retained_parameter_identity(runtime.configuration, parameter_bytes, generation_id),
        runtime.anchor,
        resource_budget=ORDINARY_BUDGET,
    ).parameters
    loaded = compose_optimizer_state_load(
        runtime.configuration, registry, payloads, descriptor_identity
    )
    gradient_bytes = context.read(f"{context.phase_id}_expected_gradient_snapshot")
    gradient_reference = RequestArtifactReference(
        name="gradient_snapshot",
        contract_id=TENSORPACK_FORMAT[0],
        media_type=TENSORPACK_FORMAT[1],
        path="gradient.tensorpack",
        byte_count=str(len(gradient_bytes)),
        sha256=hashlib.sha256(gradient_bytes).hexdigest(),
    )
    gradients = restore_gradient_records(
        runtime.configuration,
        registry,
        _gradient_records(runtime.configuration, gradient_reference, gradient_bytes),
        batch_identity=gradient_reference.sha256,
        borrowed_views=state_tensor_views(loaded.optimizer_state),
    )
    freeze_bytes = context.read(f"{context.phase_id}_freeze_selection")
    freeze_selection = decode_freeze_selection_json(
        runtime.configuration.model_configuration,
        freeze_bytes,
        expected_byte_count=len(freeze_bytes),
        expected_sha256=hashlib.sha256(freeze_bytes).hexdigest(),
    )
    next_parameters, next_state = compose_optimizer_step(
        runtime.configuration,
        registry,
        gradients,
        loaded.optimizer_state,
        freeze_selection=freeze_selection,
    )
    dumped = compose_optimizer_state_dump(
        runtime.configuration,
        next_parameters,
        optimizer.OptimizerStateAndLedger(
            optimizer_state=next_state,
            neuron_reset_generation_ledger=loaded.neuron_reset_generation_ledger,
        ),
    )
    next_parameter_bytes, _artifact = capture_parameter_state(
        runtime.configuration, next_parameters, ORDINARY_BUDGET
    )
    return judge_scenario_optimizer_phase(
        context,
        {
            "parameters": next_parameter_bytes,
            "descriptor": dumped.payloads.descriptor_bytes,
            "state": dumped.payloads.state_tensorpack_bytes,
            "ledger": dumped.payloads.neuron_reset_generation_ledger_bytes,
        },
    )


def _capture_scenario_phase(
    runtime: _ScenarioRuntime,
    context: ScenarioPhaseContext,
) -> ScenarioPhaseJudgments:
    parameter_bytes = context.starting_parameters_bytes()
    cache, reverse = _execute_graph_records(runtime, parameter_bytes)
    actual_backward = records(reverse["backward_output"]) + records(reverse["gradient_snapshot"])
    optimizer_judgments = (
        _capture_and_judge_optimizer_phase(runtime, context, parameter_bytes)
        if context.has_optimizer_phase()
        else None
    )
    return ScenarioPhaseJudgments(
        forward=judge_scenario_graph_phase(
            context, "forward", cache, forward_name=scenario_forward_name
        ),
        backward=judge_scenario_graph_phase(context, "backward", actual_backward),
        optimizer=optimizer_judgments,
    )


def capture_and_judge_scenario(
    source_root: Path,
    evidence_root: Path,
    roster_id: str,
    route: Mapping[str, str] = GPU_ROUTE,
) -> dict[str, ScenarioPhaseJudgments]:
    """Capture and judge every graph and optimizer phase for one retained BF16 scenario."""
    bundle = load_scenario_case_bundle(source_root, roster_id)
    configuration_document = json.loads(bundle.configuration_bytes)
    configuration_document["execution_configuration"] = _execution_fields(route)
    batch = hashlib.sha256(bundle.input_bytes).hexdigest()
    runtime = _ScenarioRuntime(
        configuration=_validated_configuration(configuration_document),
        anchor=_route_anchor(route),
        batch=batch,
        input_record=tensor_records(bundle.input_bytes, batch)[0],
        target_record=tensor_records(
            bundle.target_bytes, hashlib.sha256(bundle.target_bytes).hexdigest()
        )[0],
    )
    results = {
        context.phase_id: _capture_scenario_phase(runtime, context) for context in bundle.phases
    }
    retain_scenario_judgments(evidence_root, roster_id, results)
    return results
