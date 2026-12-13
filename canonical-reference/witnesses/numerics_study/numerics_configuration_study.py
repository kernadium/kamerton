"""Verdict-free same-source configuration study for canonical graph numerics."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
from collections.abc import Iterable, Mapping
from copy import deepcopy
from pathlib import Path
from typing import Final, cast

import numpy as np
from numpy.typing import NDArray

from kamerton_canonical.configuration import ModelConfiguration, WorkloadConfiguration
from kamerton_canonical.data_type import CANONICAL_NUMERICS_ID, Target
from kamerton_canonical.engine import (
    BackwardRequest,
    CachedForwardRequest,
    backward,
    forward,
    parameter_specs,
)
from kamerton_canonical.runner.suite.generation_source import (
    GenerationSourceError,
    GenerationSourceRecord,
    generation_source_record,
)
from witnesses.numerics_study import numerics_runtime_attestation as runtime
from witnesses.numerics_study.numerics_runtime_attestation import RuntimeRequest as StudyRequest
from witnesses.numerics_study.numerics_study_contract import (
    _MODE_MATRIX_ROWS,
    _RECORD_FIELDS,
    _SENSITIVITY_HYPOTHESES,
    _UNSUPPORTED_MECHANISMS,
)

STUDY_ID: Final = "canonical_numerics_configuration_study_v1"
PINNED_OPENBLAS_CONFIGURATION: Final = runtime.PINNED_OPENBLAS_CONFIGURATION
_STUDY_SCHEMA: Final = "kamerton.canonical-numerics-configuration-study/v1"
_SHA256 = re.compile(r"[0-9a-f]{64}\Z", flags=re.ASCII)
_CASE_IDS: Final = ("below_threshold_mse", "above_threshold_cross_entropy")
_BASE_PHASES: Final = ("forward", "loss", "input_gradient", "ordered_parameter_gradients")
_PHASE_ORDER: Final = tuple(f"{case_id}.{phase}" for case_id in _CASE_IDS for phase in _BASE_PHASES)
# Derived: "--worker" plus the ten runtime-request arguments, OPENBLAS_L2_SIZE included.
_WORKER_ARGUMENT_COUNT = 11
_PHASE_DIGEST_DOMAIN: Final = "kamerton-canonical-num-study-phase-v1"


class NumericsStudyError(RuntimeError): ...


def canonical_json(document: Mapping[str, object]) -> str:
    return json.dumps(document, allow_nan=False, separators=(",", ":"), sort_keys=True) + "\n"


def _mapping(value: object, role: str) -> Mapping[str, object]:
    if not isinstance(value, dict) or not all(isinstance(key, str) for key in value):
        raise NumericsStudyError(f"{role} must be an object with string keys")
    return cast(Mapping[str, object], value)


def _string(mapping: Mapping[str, object], key: str) -> str:
    if not isinstance(value := mapping.get(key), str):
        raise NumericsStudyError(f"worker field {key} must be a string")
    return value


def _sha256(mapping: Mapping[str, object], key: str) -> str:
    if _SHA256.fullmatch(value := _string(mapping, key)) is None:
        raise NumericsStudyError("worker record contains an invalid SHA-256 identity")
    return value


def _framed(value: str | bytes) -> bytes:
    encoded = value.encode("utf-8") if isinstance(value, str) else value
    return len(encoded).to_bytes(8, byteorder="little") + encoded


def _digest(domain: str, values: Iterable[str | bytes]) -> str:
    digest = hashlib.sha256(_framed(domain))
    for value in values:
        digest.update(_framed(value))
    return digest.hexdigest()


def _source_record() -> GenerationSourceRecord:
    try:
        return generation_source_record(Path(__file__).resolve().parents[3])
    except GenerationSourceError as error:
        raise NumericsStudyError(str(error)) from error


def _tensor_bytes(tensor: NDArray[np.generic]) -> bytes:
    contiguous = np.ascontiguousarray(tensor)
    shape = ",".join(str(dimension) for dimension in contiguous.shape)
    return _framed(contiguous.dtype.str) + _framed(shape) + _framed(contiguous.tobytes(order="C"))


def _phase_digest(phase: str, values: Iterable[str | bytes]) -> dict[str, str]:
    return {"phase": phase, "sha256": _digest(_PHASE_DIGEST_DOMAIN, (phase, *values))}


def _fixture_tensor(shape: tuple[int, ...], ordinal: int) -> NDArray[np.float32]:
    indices = np.arange(int(np.prod(shape)), dtype=np.uint64)
    sign = ((indices + np.uint64(ordinal)) & np.uint64(1)) << np.uint64(31)
    exponent = (
        np.uint64(119) + ((indices * np.uint64(7) + np.uint64(ordinal)) % np.uint64(8))
    ) << np.uint64(23)
    mantissa = (
        indices * np.uint64(2_654_435_761) + np.uint64(ordinal) * np.uint64(2_246_822_519)
    ) & np.uint64(0x007F_FFFF)
    bits = (sign | exponent | mantissa).astype(np.uint32)
    return cast(NDArray[np.float32], bits.view(np.float32).reshape(shape))


def _configuration(
    model_width: int,
    intermediate_width: int,
    output_width: int,
) -> ModelConfiguration:
    return ModelConfiguration(
        input_width=model_width,
        model_width=model_width,
        intermediate_width=intermediate_width,
        block_count=1,
        output_width=output_width,
        rms_epsilon=1e-5,
        output_bias=True,
    )


def _configurations() -> tuple[tuple[str, ModelConfiguration, WorkloadConfiguration], ...]:
    return (
        (
            _CASE_IDS[0],
            _configuration(8, 12, 8),
            WorkloadConfiguration(batch_size=4, loss_identity="mean_squared_error"),
        ),
        (
            _CASE_IDS[1],
            _configuration(32, 48, 16),
            WorkloadConfiguration(batch_size=64, loss_identity="softmax_cross_entropy"),
        ),
    )


def _execute_cases() -> tuple[str, str, list[dict[str, str]]]:
    configuration_values: list[str | bytes] = []
    input_values: list[str | bytes] = []
    phases: list[dict[str, str]] = []
    for case_ordinal, (case_id, configuration, workload) in enumerate(_configurations()):
        parameters = {
            spec.name: _fixture_tensor(spec.shape, 10_000 * case_ordinal + ordinal + 1)
            for ordinal, spec in enumerate(parameter_specs(configuration))
        }
        input_tensor = _fixture_tensor(
            (workload.batch_size, configuration.input_width), 101 + case_ordinal
        )
        if workload.loss_identity == "mean_squared_error":
            target: Target = _fixture_tensor((workload.batch_size, configuration.output_width), 211)
        else:
            classes = np.arange(workload.batch_size, dtype=np.uint32)
            target = ((classes * np.uint32(3) + np.uint32(1)) % configuration.output_width).astype(
                np.uint32
            )
        forward_result = forward(
            configuration,
            workload,
            parameters,
            input_tensor,
            CachedForwardRequest(f"{case_id}-batch", "c" * 64),
        )
        backward_result = backward(
            configuration,
            workload,
            parameters,
            forward_result,
            BackwardRequest(target, "c" * 64),
        )
        configuration_values.extend((case_id, repr(configuration), repr(workload)))
        input_values.extend(
            (case_id, "input", _tensor_bytes(input_tensor), "target", _tensor_bytes(target))
        )
        for name, parameter in parameters.items():
            input_values.extend((name, _tensor_bytes(parameter)))
        prefix = f"{case_id}."
        phases.extend(
            (
                _phase_digest(prefix + "forward", (_tensor_bytes(forward_result.output),)),
                _phase_digest(
                    prefix + "loss",
                    (_tensor_bytes(np.asarray([backward_result.loss], dtype=np.float32)),),
                ),
                _phase_digest(
                    prefix + "input_gradient", (_tensor_bytes(backward_result.input_gradient),)
                ),
                _phase_digest(
                    prefix + "ordered_parameter_gradients",
                    (
                        value
                        for name in parameters
                        for value in (
                            name,
                            _tensor_bytes(backward_result.gradient_registry.entries[name]),
                        )
                    ),
                ),
            )
        )
    return (
        _digest("kamerton-canonical-num-study-configuration-v1", configuration_values),
        _digest("kamerton-canonical-num-study-input-v1", input_values),
        phases,
    )


def _execute_study(request: StudyRequest) -> dict[str, object]:
    attestation = runtime.attest_runtime(request)
    configuration_identity, input_identity, phases = _execute_cases()
    return {
        "configuration_identity_sha256": configuration_identity,
        "input_identity_sha256": input_identity,
        "mode_matrix_rows": list(_MODE_MATRIX_ROWS),
        "numerics_id": CANONICAL_NUMERICS_ID,
        "phase_digests": phases,
        "requested_environment": runtime.requested_environment(request),
        "requested_openblas": runtime.requested_openblas(request),
        "runtime_attestation": attestation,
        "schema": _STUDY_SCHEMA,
        "sensitivity_hypotheses": list(_SENSITIVITY_HYPOTHESES),
        "source": _source_record(),
        "study_id": STUDY_ID,
        "unsupported_mechanisms": list(_UNSUPPORTED_MECHANISMS),
    }


def _record_request(record: Mapping[str, object]) -> StudyRequest:
    try:
        return runtime.request_from_record(
            record.get("requested_openblas"), record.get("requested_environment")
        )
    except runtime.NumericsRuntimeError as error:
        raise NumericsStudyError(str(error)) from error


def _validate_phases(value: object) -> tuple[str, ...]:
    if not isinstance(value, list):
        raise NumericsStudyError("worker record has no phase digests")
    names: list[str] = []
    for item in value:
        phase = _mapping(item, "phase digest")
        if set(phase) != {"phase", "sha256"}:
            raise NumericsStudyError("phase digest has missing or unknown fields")
        names.append(_string(phase, "phase"))
        _sha256(phase, "sha256")
    return tuple(names)


def _validate_source_record(value: object) -> None:
    source = _mapping(value, "source")
    if set(source) != {"source_commit", "source_dirty"} or (
        type(source["source_commit"]) is not str
        or re.fullmatch(r"[0-9a-f]{40}", source["source_commit"]) is None
        or type(source["source_dirty"]) is not bool
    ):
        raise NumericsStudyError("worker source record requires its actual commit and dirty state")


def _parse_record(document: object, request: StudyRequest) -> dict[str, object]:
    root = _mapping(document, "worker record")
    if set(root) != _RECORD_FIELDS:
        raise NumericsStudyError("worker record has missing or unknown fields")
    if root.get("schema") != _STUDY_SCHEMA or root.get("study_id") != STUDY_ID:
        raise NumericsStudyError("worker record has the wrong schema or study identity")
    if _record_request(root) != request:
        raise NumericsStudyError("worker record does not bind the requested configuration")
    if root.get("unsupported_mechanisms") != list(_UNSUPPORTED_MECHANISMS):
        raise NumericsStudyError("worker record omits the unsupported mechanism inventory")
    if root.get("sensitivity_hypotheses") != list(_SENSITIVITY_HYPOTHESES):
        raise NumericsStudyError("worker record changes the preregistered sensitivity hypotheses")
    if root.get("mode_matrix_rows") != list(_MODE_MATRIX_ROWS):
        raise NumericsStudyError("worker record changes the explicit numerical mode matrix")
    for key in ("configuration_identity_sha256", "input_identity_sha256"):
        _sha256(root, key)
    _validate_source_record(root.get("source"))
    _string(root, "numerics_id")
    if _validate_phases(root.get("phase_digests")) != _PHASE_ORDER:
        raise NumericsStudyError("worker record does not contain the exact ordered phase inventory")
    try:
        runtime.validate_attestation(root.get("runtime_attestation"), request)
    except runtime.NumericsRuntimeError as error:
        raise NumericsStudyError(str(error)) from error
    return dict(root)


def run_study(request: StudyRequest) -> dict[str, object]:
    try:
        runtime.validate_request(request)
    except runtime.NumericsRuntimeError as error:
        raise NumericsStudyError(str(error)) from error
    project_root = Path(__file__).resolve().parents[2]
    repository_root = project_root.parent
    source_path = os.pathsep.join(
        str(path)
        for path in (project_root, project_root / "src", repository_root / "tools/test-harness/src")
    )
    environment = runtime.isolated_environment(
        os.environ,
        request,
        source_path,
    )
    command = (
        sys.executable,
        "-m",
        "witnesses.numerics_study.numerics_configuration_study",
        "--worker",
        *runtime.request_arguments(request),
    )
    completed = subprocess.run(
        command,
        capture_output=True,
        check=False,
        # Patched coverage subprocesses record paths relative to their startup directory.
        cwd=repository_root,
        env=environment,
        text=True,
        timeout=60,
    )
    if completed.returncode != 0 or completed.stderr:
        detail = completed.stderr.strip() or f"worker exited {completed.returncode}"
        raise NumericsStudyError(detail)
    try:
        document = json.loads(completed.stdout)
    except json.JSONDecodeError as error:
        raise NumericsStudyError("worker did not emit one JSON document") from error
    record = _parse_record(document, request)
    if completed.stdout != canonical_json(record):
        raise NumericsStudyError("worker JSON is not canonical or contains unknown fields")
    return record


def _normalized_openblas(
    attestation: Mapping[str, object], changed_variable: str
) -> Mapping[str, object]:
    normalized = dict(deepcopy(_mapping(attestation.get("openblas"), "resolved OpenBLAS")))
    if changed_variable == "OPENBLAS_NUM_THREADS":
        normalized["thread_count"] = "{threads}"
    elif changed_variable == "OPENBLAS_CORETYPE":
        core = _string(normalized, "core")
        normalized["core"] = "{core}"
        normalized["runtime_configuration"] = _string(normalized, "runtime_configuration").replace(
            core, "{core}"
        )
    return normalized


def _control_is_comparable(attestation: Mapping[str, object], variable: str) -> bool:
    controls = _mapping(attestation.get("controls"), "resolved control matrix")
    entry = _mapping(controls.get(variable), f"resolved {variable}")
    return entry.get("resolution") == "attested"


def compare_studies(left: Mapping[str, object], right: Mapping[str, object]) -> dict[str, object]:
    left_request, right_request = _record_request(left), _record_request(right)
    _parse_record(left, left_request)
    _parse_record(right, right_request)
    identity_fields = (
        "configuration_identity_sha256",
        "input_identity_sha256",
        "numerics_id",
    )
    if left["source"] != right["source"] or any(
        _string(left, field) != _string(right, field) for field in identity_fields
    ):
        raise NumericsStudyError(
            "study arms do not share source, configuration, input, and numerics"
        )
    if left_request[:3] != right_request[:3]:
        raise NumericsStudyError("study arms changed an OpenBLAS identity field")
    left_environment = runtime.requested_environment(left_request)
    right_environment = runtime.requested_environment(right_request)
    changed = [
        name
        for name in runtime.CONTROL_VARIABLES
        if left_environment[name] != right_environment[name]
    ]
    if len(changed) != 1:
        raise NumericsStudyError("study comparison must change exactly one mechanism")
    variable = changed[0]
    left_attestation = _mapping(left.get("runtime_attestation"), "left runtime attestation")
    right_attestation = _mapping(right.get("runtime_attestation"), "right runtime attestation")
    if not _control_is_comparable(left_attestation, variable) or not _control_is_comparable(
        right_attestation, variable
    ):
        raise NumericsStudyError("changed mechanism has no observable resolved effect")
    left_controls = _mapping(left_attestation.get("controls"), "left resolved controls")
    right_controls = _mapping(right_attestation.get("controls"), "right resolved controls")
    if any(
        left_controls[name] != right_controls[name]
        for name in runtime.CONTROL_VARIABLES
        if name != variable
    ):
        raise NumericsStudyError("study arms contain non-mechanism resolved control drift")
    if _normalized_openblas(left_attestation, variable) != _normalized_openblas(
        right_attestation, variable
    ):
        raise NumericsStudyError("study arms contain non-mechanism OpenBLAS runtime drift")
    left_phases = cast(list[dict[str, str]], left["phase_digests"])
    right_phases = cast(list[dict[str, str]], right["phase_digests"])
    first_difference = next(
        (
            first["phase"]
            for first, second in zip(left_phases, right_phases, strict=True)
            if first["sha256"] != second["sha256"]
        ),
        None,
    )
    return {
        "changed_mechanism": variable,
        "first_differing_phase": first_difference,
        "left": dict(left),
        "right": dict(right),
        "schema": "kamerton.canonical-numerics-configuration-comparison/v1",
    }


def _worker_request(arguments: list[str]) -> StudyRequest:
    if len(arguments) != _WORKER_ARGUMENT_COUNT or arguments[0] != "--worker":
        raise NumericsStudyError("the module is an internal launcher/worker, not a public CLI")
    try:
        return runtime.request_from_arguments(arguments[1:])
    except runtime.NumericsRuntimeError as error:
        raise NumericsStudyError(str(error)) from error


def _main() -> int:
    try:
        record = _execute_study(_worker_request(sys.argv[1:]))
    except (NumericsStudyError, runtime.NumericsRuntimeError, OSError, ValueError) as error:
        print(str(error), file=sys.stderr)
        return 2
    sys.stdout.write(canonical_json(record))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
