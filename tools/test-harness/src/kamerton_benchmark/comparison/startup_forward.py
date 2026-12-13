"""Join an eager comparison's actual, uncached forward to its supervised initialization."""

from pathlib import Path

from ..jsonio import BenchmarkError, JsonObject, load_json, require_array, require_object
from ..measurement.measurement_admission import verify_untimed_response
from ..ordinary.ordinary_requests import inference_configuration, output_declaration
from ..ordinary.ordinary_train import consume_completion
from .identity import pytorch_device_identity


def verify_startup_forward(directory: Path, execution: JsonObject) -> None:
    """Read the real outputs, not a synthetic cache or an inference capability flag."""
    pytorch_device_identity(execution)
    reports: list[JsonObject] = []
    for folder, operation in (("preparation", "init"), ("forward", "forward")):
        sample = directory / folder
        verify_untimed_response(sample)
        report = consume_completion(sample, generic=True)
        if report["verb"] != operation or report["requested_execution"] != execution:
            raise BenchmarkError(
                "BENCH_RUNTIME_IDENTITY", f"comparison {operation} belongs to another route or verb"
            )
        reports.append(report)
    initial, forward = reports
    weights = [
        row
        for row in require_array(initial["outputs"], "initial outputs")
        if isinstance(row, dict) and row.get("name") == "initial_parameters"
    ]
    inputs = [
        row
        for row in require_array(forward["inputs"], "forward inputs")
        if isinstance(row, dict) and row.get("name") == "parameters"
    ]
    fields = ("sha256", "byte_count", "media_type", "contract_id")
    if (
        len(weights) != 1
        or len(inputs) != 1
        or any(weights[0][field] != inputs[0][field] for field in fields)
    ):
        raise BenchmarkError(
            "BENCH_RUNTIME_IDENTITY", "forward did not use the initialized weights"
        )
    outputs = require_array(forward["outputs"], "forward outputs")
    declared = output_declaration("output")
    if len(outputs) != 1 or any(
        require_object(outputs[0], "forward output").get(field) != value
        for field, value in declared.items()
    ):
        raise BenchmarkError(
            "BENCH_RUNTIME_IDENTITY", "comparison requires one ordinary forward output"
        )
    _verify_forward_workload(directory, execution, forward)


def _verify_forward_workload(directory: Path, execution: JsonObject, report: JsonObject) -> None:
    profile = load_json(directory / "profile.json", "observed workload", canonical=True)
    request = load_json(directory / "forward/request.json", "supervised forward", canonical=True)
    if request["configuration"] != inference_configuration(profile, execution):
        raise BenchmarkError(
            "BENCH_RUNTIME_IDENTITY", "forward model or batch differs from workload"
        )
    steps = require_array(profile["steps"], "ordered workload inputs")
    if not steps:
        raise BenchmarkError("BENCH_RUNTIME_IDENTITY", "startup workload has no input")
    first = require_object(require_object(steps[0], "first step")["input"], "workload input")
    inputs = require_array(report["inputs"], "forward inputs")
    if [require_object(row, "forward input").get("name") for row in inputs] != [
        "parameters",
        "input",
    ]:
        raise BenchmarkError("BENCH_RUNTIME_IDENTITY", "comparison forward input roles differ")
    staged = require_object(inputs[1], "forward input")
    if staged.get("sha256") != first["sha256"] or staged.get("byte_count") != str(
        first["byte_count"]
    ):
        raise BenchmarkError(
            "BENCH_RUNTIME_IDENTITY", "forward input differs from first workload row"
        )
