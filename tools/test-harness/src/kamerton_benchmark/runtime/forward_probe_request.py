"""Stage the ordinary forward that identifies the execution before measurements begin."""

from pathlib import Path

from ..comparison.identity import PYTORCH_ENGINE_ID, pytorch_device_identity
from ..jsonio import (
    MAXIMUM_JSON_BYTES,
    BenchmarkError,
    JsonObject,
    JsonValue,
    load_json,
    require_array,
    require_object,
)
from ..measurement.measurement_work import StorageContext, copy_forward_parameters
from ..ordinary.ordinary_requests import (
    artifact_reference,
    inference_configuration,
    ordinary_request,
    output_declaration,
)
from ..storage.completion_bytes import forward_tensor_extent
from .route_inputs import authenticated_reference


def prepare_probe_forward(
    root: Path,
    storage: StorageContext,
    profile: JsonObject,
    execution: JsonObject,
    *,
    engine_id: str,
) -> None:
    """Request only outputs supported by the independently selected shipping engine."""
    if execution.get("engine_id") != engine_id:
        raise BenchmarkError("BENCH_RUNTIME_IDENTITY", "forward probe selected another engine")
    outputs: tuple[str, ...] = ("output", "activation_cache")
    if engine_id == PYTORCH_ENGINE_ID:
        pytorch_device_identity(execution)
        outputs = ("output",)
    store, bundle = storage
    directory = store.create_directory(Path("forward/outputs")).parent
    initial = load_json(
        bundle / "preparation/outputs/report.json", "actual init report", canonical=True
    )
    parameters = next(
        require_object(value, "parameters")
        for value in require_array(initial["outputs"], "init outputs")
        if require_object(value, "output")["name"] == "initial_parameters"
    )
    first = require_object(require_array(profile["steps"], "steps")[0], "first step")
    parameter_input = {**parameters, "name": "parameters", "path": "inputs/parameters"}
    inputs: list[JsonValue] = [parameter_input]
    request = ordinary_request(
        "runtime-producer-forward",
        "forward",
        execution,
        inference_configuration(profile, execution),
        (inputs, [output_declaration(name) for name in outputs]),
    )
    # Admit the destination model before copying weights, including probes whose init also
    # created optimizer state. Copy only masters, never grant a training-state size exemption.
    copied: list[JsonValue] = []
    copy_forward_parameters(
        StorageContext(store, directory), bundle, parameters, copied, forward_request=request
    )
    inputs[:] = copied
    payload = authenticated_reference(
        root,
        require_object(first["input"], "input"),
        maximum_bytes=max(
            forward_tensor_extent(require_object(request["configuration"], "forward"), "input"),
            MAXIMUM_JSON_BYTES,
        ),
    )
    store.create_once_bytes(directory / "inputs/input", payload)
    inputs.append(
        artifact_reference(
            "input",
            "inputs/input",
            payload,
            "kamerton:tensorpack:1.0",
            "application/vnd.kamerton.tensorpack.v1",
        )
    )
    store.create_once_json(directory / "request.json", request)
