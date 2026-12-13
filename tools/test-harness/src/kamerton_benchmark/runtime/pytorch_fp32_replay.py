"""Fresh or launch-free replay of the eager comparison's public forward commands."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from itertools import groupby
from operator import itemgetter
from pathlib import Path
from typing import Literal

import numpy as np
from kamerton_canonical.runner.artifacts.artifact_records import stored_tensor_records
from kamerton_canonical.tensorpack import TensorDType

from ..comparison.identity import PINNED_TORCH_VERSION, PYTORCH_ENGINE_ID
from ..jsonio import (
    BenchmarkError,
    JsonObject,
    load_json,
    parse_json_bytes,
    require_array,
    require_object,
    require_string,
)
from ..learning.artifacts import consume_learning_outputs, input_declarations
from ..measurement.measurement_admission import verify_untimed_response
from ..measurement.measurement_work import require_successful_completion
from ..ordinary.ordinary_requests import (
    inference_configuration,
    ordinary_request,
    output_declaration,
)
from ..preview.comparison_anchors import comparison_anchor_routes, verify_anchor_report_identity
from ..storage.store import FileStore
from ..storage.stored_answers import answers_root, stored_case_artifacts
from ..supervision.worker import WorkerClient
from .pytorch_fp32_guard import (
    EXPECTED_PYTORCH_FP32_ROWS,
    PYTORCH_FP32_GUARD_ERROR,
    PYTORCH_FP32_GUARD_SUITE_SHA256,
    build_pytorch_fp32_guard_observation,
    evaluate_pytorch_fp32_timing_guard,
    require_pinned_guard_suite,
)
from .route_inputs import authenticated_reference


@dataclass(frozen=True)
class UntimedForwards:
    store: FileStore
    worker: WorkerClient
    timeout_seconds: int
    deadline_ns: int

    def run(self, directory: Path, request: JsonObject, payloads: dict[str, bytes]) -> None:
        relative = directory.relative_to(self.store.root)
        self.store.create_directory(relative / "outputs")
        for role, payload in payloads.items():
            self.store.create_once_bytes(directory / "inputs" / role, payload)
        self.store.create_once_json(directory / "request.json", request)
        response = self.worker.execute(
            relative.as_posix(),
            self.timeout_seconds,
            "forward",
            measure=False,
            deadline_ns=self.deadline_ns,
        )
        self.store.create_once_json(directory / "worker-response.json", response)
        require_successful_completion(response, work_dir=directory)


def _fp32_execution(root: Path, execution: JsonObject) -> JsonObject:
    matches = [
        route
        for route in comparison_anchor_routes(root, compute_dtype="fp32")
        if route.engine_id == PYTORCH_ENGINE_ID
        and route.target_id == execution["target_id"]
        and route.execution_mode == "eager"
    ]
    if len(matches) != 1:
        raise BenchmarkError(
            PYTORCH_FP32_GUARD_ERROR, "no unique eager FP32 comparison on this device"
        )
    selected = {
        **execution,
        "configuration_id": matches[0].configuration_id,
        "compute_dtype": "fp32",
        "storage_dtype": "fp32",
    }
    verify_anchor_report_identity(matches[0], {"requested_execution": selected})
    return selected


def _differences(golden_pack: bytes, output_pack: bytes, site: str) -> JsonObject:
    expected = [record for record in stored_tensor_records(golden_pack) if record.name == site]
    actual = stored_tensor_records(output_pack)
    if len(expected) != 1 or len(actual) != 1 or actual[0].name != "output":
        raise BenchmarkError(PYTORCH_FP32_GUARD_ERROR, "forward did not yield the declared output")
    reference, output = expected[0], actual[0]
    if (
        reference.dtype is not TensorDType.FP32
        or output.dtype is not TensorDType.FP32
        or output.shape != reference.shape
    ):
        raise BenchmarkError(PYTORCH_FP32_GUARD_ERROR, "forward output dtype or shape differs")
    delta = np.frombuffer(output.payload, dtype="<f4").astype(np.float64) - np.frombuffer(
        reference.payload, dtype="<f4"
    )
    if not np.isfinite(delta).all():
        raise BenchmarkError(PYTORCH_FP32_GUARD_ERROR, "forward output difference is not finite")
    return {
        "expected_dtype": "torch.float32",
        "observed_dtype": "torch.float32",
        "elements": int(delta.size),
        "max_abs": float(np.abs(delta).max()),
        "rms": float(np.sqrt(np.mean(np.square(delta)))),
    }


@dataclass(frozen=True)
class _Phase:
    roster: str
    phase: str
    site: str
    request: JsonObject
    inputs: dict[str, bytes]
    golden: bytes


def _stored_forwards(root: Path, selected: JsonObject) -> Iterator[_Phase]:
    answers = answers_root(root)
    for roster, phases in groupby(sorted(EXPECTED_PYTORCH_FP32_ROWS), key=itemgetter(0)):
        roles = stored_case_artifacts(
            root, roster, "fp32", expected_suite_sha256=PYTORCH_FP32_GUARD_SUITE_SHA256
        )
        profile = parse_json_bytes(
            authenticated_reference(answers, roles["configuration"]), "stored configuration"
        )
        config = inference_configuration(profile, selected)
        batch = authenticated_reference(answers, roles["effective_input"])
        for _, phase, site, _ in phases:
            weights = "initial_parameters" if phase == "phase01" else phase + "_starting_parameters"
            inputs = {
                "parameters": authenticated_reference(answers, roles[weights]),
                "input": batch,
            }
            request = ordinary_request(
                f"fp32-{roster}-{phase}",
                "forward",
                selected,
                config,
                (input_declarations(inputs), [output_declaration("output")]),
            )
            golden = authenticated_reference(answers, roles[phase + "_expected_forward"])
            yield _Phase(roster, phase, site, request, inputs, golden)


def _phase_result(directory: Path, phase: _Phase, live: UntimedForwards | None) -> JsonObject:
    case = directory / require_string(phase.request["request_id"], "FP32 phase")
    if live is not None:
        live.run(case, phase.request, phase.inputs)
    if load_json(case / "request.json", "FP32 request", canonical=True) != phase.request:
        raise BenchmarkError(
            PYTORCH_FP32_GUARD_ERROR, "retained forward request differs from pinned inputs"
        )
    verify_untimed_response(case)
    output = consume_learning_outputs(case).outputs["output"]
    return {
        "roster": phase.roster,
        "phase": phase.phase,
        "site": phase.site,
        **_differences(phase.golden, output, phase.site),
    }


def check_public_forwards(
    root: Path,
    directory: Path,
    execution: JsonObject,
    identity: JsonObject,
    live: UntimedForwards | None = None,
) -> None:
    """Run ordinary forwards, or recompute their retained differences without launching."""
    require_pinned_guard_suite(root)
    selected = _fp32_execution(root, execution)
    device: Literal["cpu", "cuda"] = "cpu" if selected["target_id"] == "cpu" else "cuda"
    packages = (
        require_object(row, "runtime package")
        for row in require_array(identity["packages"], "packages")
    )
    if [row.get("version") for row in packages if row.get("name") == "torch"] != [
        PINNED_TORCH_VERSION
    ]:
        raise BenchmarkError(
            PYTORCH_FP32_GUARD_ERROR, "the runtime did not report exactly the pinned torch package"
        )
    version = PINNED_TORCH_VERSION
    common: JsonObject = {
        "suite": PYTORCH_FP32_GUARD_SUITE_SHA256,
        "device": device,
        "torch": version,
        "mode": "fp32",
    }
    rows = [
        common | _phase_result(directory, phase, live) for phase in _stored_forwards(root, selected)
    ]
    observation = build_pytorch_fp32_guard_observation(
        rows, device=device, source=identity, torch_version=version
    )
    evaluate_pytorch_fp32_timing_guard(
        observation,
        execution=execution,
        expected_source=identity,
        expected_runtime=version,
        suite_root=root,
    )
    receipt = directory / "fp32-setup.json"
    if live is not None:
        live.store.create_once_json(receipt, observation)
    elif load_json(receipt, "retained FP32 setup", canonical=True) != observation:
        raise BenchmarkError(
            PYTORCH_FP32_GUARD_ERROR, "retained FP32 differences do not match public outputs"
        )
