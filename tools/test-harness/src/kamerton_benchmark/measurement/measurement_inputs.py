"""Retain the existing route authority and input bytes, without inventing qualification."""

from __future__ import annotations

from pathlib import Path

from ..comparison.identity import PYTORCH_ENGINE_ID
from ..comparison.route_authority import comparison_layout_route, measurement_engine_status
from ..compiler_inputs.cpp import compiler_receipt_reference
from ..compiler_inputs.rust import CompilerInputContext, NativeProducer, verified_native_producer
from ..forward_session.parameters import is_session
from ..jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    load_json,
    read_regular_file,
    require_array,
    require_object,
    require_string,
    sha256_bytes,
    validate_relative_path,
)
from ..models import BenchmarkCell
from ..ordinary.ordinary_requests import configuration, inference_configuration
from ..ordinary.ordinary_train import INITIAL_ROLES
from ..preview.comparison_anchors import COMPARISON_ANCHORS_PATH
from ..results.build_origin import verify_build_receipt
from ..runtime import pytorch_fp32_guard
from ..runtime.interpreted_runtime import (
    retained_runtime_identity,
    verify_interpreted_binding,
    verify_interpreted_registry,
    verify_runtime_query_receipt,
)
from ..runtime.registered_output_staging import verify_output_staging
from ..runtime.registered_runtime import (
    RegisteredLauncher,
    has_registered_runtime,
    registered_runtime_source_paths,
    verify_registered_runtime_binding,
)
from ..runtime.registered_runtime_probe import verify_cpp_producer_probe
from ..runtime.route_inputs import (
    BINARY_REPLAY_SCOPE,
    captured_payload_references,
    closed_environment,
    cpp_build_intent,
    make_cpp_build_intent,
    qualification_artifacts,
    reference_path,
    retained_spec_paths,
    route_input_references,
    verify_cpp_build_intent,
    verify_reference_bytes,
)
from ..runtime.source_binding import (
    SOURCE_FIELDS,
    bound_source_environment,
    source_projection,
    verify_source_binding,
)
from ..runtime.standalone_cpu_build import (
    standalone_cpu_flag,
    verify_standalone_cpu_flag_allowed,
    verify_standalone_cpu_outputs,
)
from ..time_budget.train_sequence_inputs import (
    TRAIN_SEQUENCE_CONTROL_ROLE,
    train_cycle_steps,
    train_input_references,
)
from .measurement_build import build_configuration, registered_build_commands
from .measurement_inference_inputs import (
    MAXIMUM_FORWARD_COUNT,
    MAXIMUM_SESSION_FORWARD_COUNT,
    inference_input_references,
    is_time_budget_response,
)
from .measurement_routes import (
    _route_identity,
    accepted_route_evidence_bound,
    require_xla_preallocation_disabled,
    runtime_input_references,
    validate_gpu_path,
)
from .measurement_work import StorageContext


def verify_workload_sample_request(
    raw: JsonObject,
    profile: JsonObject,
    sample: JsonObject,
    directory: Path,
    *,
    verify_loss: bool = True,
) -> None:
    """Bind both successful and failed untimed work to the ordinary selected computation."""
    request = load_json(directory / "request.json", "ordinary request", canonical=True)
    inference = is_session(require_object(raw["measurement_parameters"], "parameters"))
    execution = require_object(raw["requested_execution"], "execution")
    if (
        request["request_id"] != sample["request_id"]
        or request["requested_execution"] != raw["requested_execution"]
        or request["configuration"]
        != (
            inference_configuration(profile, execution)
            if inference
            else configuration(profile, execution, training=True)
        )
        or request["verb"] != ("forward" if inference else "train")
    ):
        raise BenchmarkError("BENCH_WORKLOAD_CONFIGURATION", "workload request differs")
    if inference and verify_loss:
        retained_loss = load_json(directory / "output-loss.json", "post-clock loss", canonical=True)
        if sample.get("sample_output_loss") != retained_loss:
            raise BenchmarkError("BENCH_INFERENCE_LOSS", "sample loss differs from retained result")


def _expected_prefix_names(
    initial_roles: dict[str, str],
    cycle_references: dict[str, JsonObject],
    *,
    inference: bool,
    cyclic_train: bool,
    count: int,
) -> list[str]:
    if inference:
        return [*initial_roles, *cycle_references]
    if cyclic_train:
        return [*initial_roles, "freeze_selection", *cycle_references]
    return [
        *initial_roles,
        "freeze_selection",
        *(f"step_{ordinal:08d}_{role}" for ordinal in range(count) for role in ("input", "target")),
    ]


def verify_measurement_prefix(
    directory: Path, request: JsonObject, profile: JsonObject, initial: JsonObject, count: int
) -> None:
    inputs = {
        str(require_object(value, "input")["name"]): require_object(value, "input")
        for value in require_array(request["inputs"], "inputs")
    }
    ordered_names = [
        str(require_object(value, "input")["name"])
        for value in require_array(request["inputs"], "inputs")
    ]
    inference = request["verb"] == "forward"
    cyclic_train = not inference and TRAIN_SEQUENCE_CONTROL_ROLE in inputs
    initial_roles = {"parameters": INITIAL_ROLES["parameters"]} if inference else INITIAL_ROLES
    response = directory / "worker-response.json"
    maximum = (
        MAXIMUM_SESSION_FORWARD_COUNT
        if response.exists()
        and is_time_budget_response(load_json(response, "worker response", canonical=True))
        else MAXIMUM_FORWARD_COUNT
    )
    cycle_references = (
        inference_input_references(profile, count, maximum=maximum)
        if inference
        else train_input_references(profile, count, len(train_cycle_steps(profile)))
        if cyclic_train
        else {}
    )
    expected_names = _expected_prefix_names(
        initial_roles, cycle_references, inference=inference, cyclic_train=cyclic_train, count=count
    )
    if ordered_names != expected_names:
        raise BenchmarkError(
            "BENCH_TRAIN_COUNT",
            "request must contain exactly the arm's ordered input/target prefix",
        )
    outputs = {
        str(require_object(value, "output")["name"]): require_object(value, "output")
        for value in require_array(initial["outputs"], "initial outputs")
    }
    for role, original_role in initial_roles.items():
        if any(
            inputs[role][name] != outputs[original_role][name]
            for name in ("byte_count", "sha256", "contract_id", "media_type")
        ):
            raise BenchmarkError("BENCH_TRAIN_STATE", "initial state differs between arms")
    if not inference:
        verify_reference_bytes(
            read_regular_file(directory / str(inputs["freeze_selection"]["path"])),
            require_object(profile["freeze_selection"], "freeze"),
        )
    steps = require_array(profile["steps"], "actual steps")
    if inference or cyclic_train:
        for role, reference in cycle_references.items():
            verify_reference_bytes(
                read_regular_file(directory / str(inputs[role]["path"])), reference
            )
        return
    if len(steps) < count:
        raise BenchmarkError("BENCH_TRAIN_COUNT", "insufficient real steps")
    for ordinal, value in enumerate(steps[:count]):
        step = require_object(value, "step")
        for role in ("input", "target"):
            reference = require_object(step[role], "real input reference")
            verify_reference_bytes(
                read_regular_file(directory / str(inputs[f"step_{ordinal:08d}_{role}"]["path"])),
                reference,
            )


def _captured_references(root: Path, binding: JsonObject) -> list[JsonObject]:
    """Keep parsed evidence, never binary build/runtime payloads, in the bounded bundle."""
    layout = require_object(binding["layout"], "layout")
    if "binary_input_replay_scope" not in binding:
        # Existing historical bundles retain their original full-payload replay obligation.
        return [
            *route_input_references(binding),
            *(
                require_object(value, "output")
                for value in require_array(binding["build_outputs"], "outputs")
            ),
        ]
    if binding["binary_input_replay_scope"] != BINARY_REPLAY_SCOPE:
        raise BenchmarkError("BENCH_ROUTE_INPUT", "binary replay scope differs")
    required = set(retained_spec_paths(str(layout["path"])))
    required.add(str(require_object(binding["training_profile"], "profile")["path"]))
    content = list(require_array(binding["qualification_scenario_inputs"], "scenario inputs"))
    if binding["qualification"] is not None:
        content.extend(
            qualification_artifacts(require_object(binding["qualification"], "qualification"))
        )
    required.update(str(require_object(value, "parsed input")["path"]) for value in content)
    configuration = require_object(binding["build_configuration"], "configuration")
    if "runtime_identity" in configuration:
        identity = require_object(configuration["runtime_identity"], "runtime identity")
        locks = require_object(
            identity.get("dependency_locks")
            or require_object(identity["producer"], "producer")["dependency_locks"],
            "locks",
        )
        required.update(
            str(require_object(value, "lock")["path"])
            for value in require_array(locks["files"], "locks")
        )
    engine_id = require_string(binding["engine_id"], "engine")
    if engine_id == PYTORCH_ENGINE_ID:
        required.add(str(COMPARISON_ANCHORS_PATH))
    if has_registered_runtime(engine_id):
        required.add(RegisteredLauncher.read(root, engine_id).template)
        execution = require_object(binding["requested_execution"], "execution")
        required.update(registered_runtime_source_paths(root, engine_id, execution))
    references = route_input_references(binding)
    for reference in references:
        path = reference_path(reference, identity_only=True)
        if reference.get("role") == "binary_identity" and (
            path in required or reference not in require_array(binding["runtime_inputs"], "runtime")
        ):
            raise BenchmarkError(
                "BENCH_ROUTE_INPUT", "parsed replay input cannot be binary_identity"
            )
    for value in require_array(binding["build_outputs"], "build outputs"):
        reference_path(require_object(value, "build output"))
    return captured_payload_references(references)


def retain_route_inputs(root: Path, storage: StorageContext, binding: JsonObject) -> None:
    store, bundle = storage
    layout = require_object(binding["layout"], "layout")
    paths = list(retained_spec_paths(str(layout["path"])))
    references = _captured_references(root, binding)
    paths.extend(str(reference["path"]) for reference in references)
    for value in sorted(set(paths)):
        path = validate_relative_path(value, "retained route input")
        payload = read_regular_file(root / path)
        for reference in references:
            if reference["path"] == path and (
                reference["byte_count"] != len(payload)
                or reference["sha256"] != sha256_bytes(payload)
            ):
                raise BenchmarkError("BENCH_ROUTE_INPUT", "route input changed before retention")
        destination = bundle / "route-inputs" / path
        store.create_directory(destination.parent.relative_to(store.root))
        store.create_once_bytes(destination, payload)


def verify_route_inputs(
    bundle: Path,
    binding: JsonObject,
    cell: BenchmarkCell,
    *,
    measured: bool,
    result_identity: JsonObject | None = None,
) -> None:
    build_timeout = cell.effective_build_timeout_seconds
    prep_timeout = cell.effective_preparation_timeout_seconds
    require_xla_preallocation_disabled(
        require_object(binding["requested_execution"], "execution"),
        require_object(binding["environment"], "environment"),
        route=require_object(binding["route"], "route"),
    )
    retained = bundle / "route-inputs"
    layout = require_object(binding["layout"], "layout")
    verify_source_binding(
        Path(require_string(binding["repository_root"], "source repository")),
        retained,
        cell.engine_id,
        binding,
    )
    for path, digest in (
        ("spec/engines.json", binding["engine_registry_sha256"]),
        ("spec/quality-gates.json", binding["quality_registry_sha256"]),
        (
            validate_relative_path(require_string(layout["path"], "layout path"), "layout path"),
            layout["sha256"],
        ),
    ):
        if sha256_bytes(read_regular_file(retained / path)) != digest:
            raise BenchmarkError("BENCH_BINDING_REPLAY", "retained registry/layout differs")
    for reference in _captured_references(retained, binding):
        path = validate_relative_path(require_string(reference["path"], "input"), "input")
        payload = read_regular_file(retained / path)
        verify_reference_bytes(payload, reference)
    # Preflight and prepare checked spec/canonical-reference-status.json against the repository
    # root; retained route-inputs carries only the route artifact closure.
    pytorch_fp32_guard.require_pytorch_fp32_timing_admission(
        retained,
        pytorch_fp32_guard.PyTorchTimingRoute(
            cell.requested_execution, binding["runtime_inputs"], source_projection(binding)
        ),
        suite_root=None,
        measured=measured,
    )
    _verify_declared_input_identities(retained, binding, cell)
    _verify_native_producer(bundle, binding, cell, timeout_seconds=prep_timeout)
    registry = load_json(retained / "spec/engines.json", "retained engines")
    rows = (
        require_object(row, "engine") for row in require_array(registry.get("engines"), "engines")
    )
    if measurement_engine_status(rows, cell.engine_id) != binding["engine_status"]:
        raise BenchmarkError("BENCH_BASELINE_ADMISSION", "retained engine status differs")
    if (
        binding["engine_id"] != cell.engine_id
        or binding["requested_execution"] != cell.requested_execution
        or binding["training_profile"] != cell.training_profile
    ):
        raise BenchmarkError("BENCH_ROUTE_IDENTITY", "engine identity differs from cell")
    expected_layout = f"spec/{cell.engine_id.split('_', 1)[0]}-package-layout.json"
    if layout["path"] != expected_layout:
        raise BenchmarkError("BENCH_ROUTE_IDENTITY", "family layout differs from cell")
    if binding["prior_accepted_route_evidence_bound"] is not accepted_route_evidence_bound(
        retained, binding
    ):
        raise BenchmarkError("BENCH_BASELINE_ADMISSION", "unbound qualification promoted")
    _verify_build_binding(
        bundle,
        binding,
        measured=measured,
        timeout_seconds=build_timeout,
        result_identity=result_identity,
    )
    configuration = require_object(binding["build_configuration"], "build configuration")
    if configuration.get("kind") == "interpreted_runtime" or "runtime_identity" in configuration:
        identity = retained_runtime_identity(
            retained, require_array(binding["runtime_inputs"], "runtime")
        )
        verify_runtime_query_receipt(bundle / "runtime-recheck", binding, identity)
    _verify_retained_route(retained, binding, cell, layout)


def _verify_retained_route(
    retained: Path, binding: JsonObject, cell: BenchmarkCell, layout: JsonObject
) -> None:
    """Join the recorded route and GPU path to the selected retained layout row."""
    actual_layout = load_json(retained / str(layout["path"]), "retained layout")
    engine = (
        comparison_layout_route(retained, actual_layout, cell.requested_execution)
        if cell.engine_id == PYTORCH_ENGINE_ID
        else _selected(actual_layout, "engines", "engine_id", binding["engine_id"])
    )
    actual_route = _route_identity(engine, cell)
    if binding["route"] != actual_route:
        raise BenchmarkError("BENCH_ROUTE_IDENTITY", "route differs from retained layout")
    validate_gpu_path(cell.requested_execution, binding["gpu_device_path"], route=actual_route)


def _verify_native_producer(
    bundle: Path, binding: JsonObject, cell: BenchmarkCell, *, timeout_seconds: int
) -> None:
    """Replay actual native snapshot custody only for the explicitly selected intent mode."""
    if "build_intent" in require_object(cell.route_binding, "declared route"):
        verify_cpp_producer_probe(
            bundle / "build-logs/native-producer",
            binding,
            compiler_receipt_reference(bundle / "route-inputs", cell.engine_id),
            timeout_seconds=timeout_seconds,
        )


def _verify_declared_input_identities(
    retained: Path, binding: JsonObject, cell: BenchmarkCell
) -> None:
    """Replay the captured identity records against the exact plan, not missing live binaries."""
    declaration = require_object(cell.route_binding, "declared route")
    intent = cpp_build_intent(declaration, cell.engine_id, cell.operation, cell.phase_id)
    standalone_cpu = verify_standalone_cpu_flag_allowed(
        retained,
        cell.engine_id,
        cell.requested_execution,
        declaration,
        route=require_object(binding["route"], "route"),
    )
    if standalone_cpu_flag(binding) != standalone_cpu:
        raise BenchmarkError(
            "BENCH_ROUTE_INPUT", "captured standalone CPU build flag differs from plan"
        )
    if intent is not None:
        verify_cpp_build_intent(
            declaration,
            make_cpp_build_intent(
                retained,
                cell.engine_id,
                binding,
                registered_build_commands(retained, cell.engine_id),
            ),
            producer_root=Path(require_string(binding["repository_root"], "producer root")),
        )
    runtime = runtime_input_references(
        retained,
        cell.engine_id,
        declaration["runtime_inputs"],
        execution=cell.requested_execution,
        standalone_cpu=standalone_cpu,
    )
    if binding["runtime_inputs"] != runtime or any(
        binding[name] != declaration[name]
        for name in (
            ("argv",)
            if intent is not None
            else ("build_outputs", "argv", "producer_identity_sha256")
        )
    ):
        raise BenchmarkError(
            "BENCH_ROUTE_INPUT", "captured binary/runtime identities differ from plan"
        )
    if intent is not None:
        outputs = require_array(binding["build_outputs"], "native outputs")
        if len(outputs) != 1 or (
            require_object(outputs[0], "native image")["path"] != intent["output_path"]
        ):
            raise BenchmarkError("BENCH_ROUTE_INPUT", "captured native output selector differs")
    declared_environment = require_object(declaration["environment"], "declared environment")
    if binding["environment"] != bound_source_environment(
        closed_environment(declared_environment),
        binding,
    ):
        raise BenchmarkError(
            "BENCH_ENGINE_SOURCE", "captured source transport differs from verified source"
        )
    staged = verify_output_staging(retained, binding, binding, live=False)
    if binding.get("registered_output_staging", []) != staged:
        raise BenchmarkError("BENCH_OUTPUT_STAGING", "captured staging receipt differs")


def _selected(document: JsonObject, array: str, key: str, value: JsonValue) -> JsonObject:
    rows = [require_object(item, "row") for item in require_array(document[array], array)]
    selected = [row for row in rows if row.get(key) == value]
    if len(selected) != 1:
        raise BenchmarkError("BENCH_BINDING_REPLAY", "retained component missing or ambiguous")
    return selected[0]


def _verify_build_binding(
    bundle: Path,
    binding: JsonObject,
    *,
    measured: bool,
    timeout_seconds: int,
    result_identity: JsonObject | None = None,
) -> None:
    retained = bundle / "route-inputs"
    quality = load_json(retained / "spec/quality-gates.json", "retained quality")
    engine_id = require_string(binding["engine_id"], "engine")
    _selected(quality, "components", "component_id", engine_id)
    standalone_cpu = standalone_cpu_flag(binding)
    configuration = require_object(binding["build_configuration"], "build configuration")
    if source_projection(configuration) != source_projection(binding):
        raise BenchmarkError("BENCH_ENGINE_SOURCE", "build and result consumed source differ")
    if configuration.get("kind") == "interpreted_runtime":
        verify_interpreted_registry(quality, engine_id)
        identity = retained_runtime_identity(
            retained, require_array(binding["runtime_inputs"], "runtime")
        )
        verify_interpreted_binding(binding, identity)
        verify_runtime_query_receipt(bundle / "build-logs/runtime", binding, identity)
        return
    if (
        registered_build_commands(retained, engine_id, standalone_cpu=standalone_cpu)
        != binding["build_commands"]
    ):
        raise BenchmarkError("BENCH_ENGINE_BUILD", "build commands differ from actual registry")
    if "build_timeout_seconds" in binding and binding["build_timeout_seconds"] != timeout_seconds:
        raise BenchmarkError("BENCH_ENGINE_BUILD", "retained build timeout differs")
    actual_configuration = configuration.copy()
    actual_configuration.pop("runtime_identity", None)
    for field in SOURCE_FIELDS:
        actual_configuration.pop(field)
    if actual_configuration != build_configuration(
        require_array(binding["build_commands"], "commands"),
        measured=measured,
        producer=_retained_native_producer(
            retained, binding, configuration, standalone_cpu=standalone_cpu
        ),
        standalone_cpu=standalone_cpu,
    ):
        raise BenchmarkError("BENCH_MEAS_BUILD", "retained build configuration differs")
    if "runtime_identity" in configuration:
        identity = retained_runtime_identity(
            retained, require_array(binding["runtime_inputs"], "runtime")
        )
        verify_registered_runtime_binding(retained, binding, identity)
        verify_runtime_query_receipt(bundle / "build-logs/runtime", binding, identity)
    else:
        _verify_native_executable(binding, standalone_cpu=standalone_cpu)
    verify_build_receipt(bundle, binding, timeout_seconds, result_identity)


def _retained_native_producer(
    retained: Path,
    binding: JsonObject,
    configuration: JsonObject,
    *,
    standalone_cpu: bool = False,
) -> NativeProducer | None:
    """Re-derive a narrowed producer scope from the original source and the retained receipt."""
    if "optimization_scope" not in configuration:
        return None  # Earlier bindings attested every registered command and replay unchanged.
    producer = verified_native_producer(
        Path(require_string(binding["repository_root"], "source repository")),
        require_string(binding["engine_id"], "engine"),
        CompilerInputContext(
            source_tree=require_string(binding["source_tree"], "source tree"),
            evidence=(retained, binding),
            standalone_cpu=standalone_cpu,
        ),
    )
    if producer is None:
        raise BenchmarkError("BENCH_MEAS_BUILD", "retained producer scope has no native producer")
    return producer


def _verify_native_executable(binding: JsonObject, *, standalone_cpu: bool = False) -> None:
    executable = require_string(require_array(binding["argv"], "argv")[0], "executable")
    engine_id = require_string(binding["engine_id"], "engine")
    build_outputs = require_array(binding["build_outputs"], "outputs")
    verify_standalone_cpu_outputs(engine_id, build_outputs, standalone_cpu=standalone_cpu)
    outputs = [
        *build_outputs,
        *(
            require_object(value, "staging row")["staged_output"]
            for value in require_array(binding.get("registered_output_staging", []), "staging")
        ),
    ]
    if not any(
        str(Path(str(binding["repository_root"])) / str(reference["path"])) == executable
        and reference["sha256"] == binding["executable_sha256"]
        and reference["byte_count"] == binding["executable_byte_count"]
        for reference in outputs
        if isinstance(reference, dict)
    ):
        raise BenchmarkError(
            "BENCH_ENGINE_EXECUTABLE", "executable is not joined to retained build output"
        )
