"""Join existing Julia Reactant capability observations to the ordinary snapshot producer."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path

from ..jsonio import (
    BenchmarkError,
    JsonObject,
    canonical_json_bytes,
    regular_descriptor_identity,
    require_array,
    require_exact_fields,
    require_object,
    require_sha256,
    require_string,
    sha256_bytes,
    validate_relative_path,
)
from .routes import admitted_julia_route

_REACTANT_SCHEMA = "kamerton.julia_reactant_capability_evidence/v1"
_HOST_TARGET_SCHEME = "julia_machine_cpu_tuple"
_REACTANT_CPU_RUNTIME_SONAME = re.compile(r"libReactantExtra\.so(?:\.[0-9]+)*\Z")


@dataclass(frozen=True, slots=True)
class RuntimeObservation:
    root: Path
    identity: JsonObject
    deadline_ns: int | None = None
    authenticate_live_files: bool = field(kw_only=True)


def verify_registered_gpu_observation(
    root: Path,
    identity: JsonObject,
    report: JsonObject,
    evidence: JsonObject,
    *,
    authenticate_live_files: bool,
) -> None:
    """Replay after ordinary capability authentication; this joins facts, not numerical verdicts."""
    execution = require_object(identity["requested_execution"], "observed execution")
    engine = require_string(identity["engine_id"], "observed engine")
    route = admitted_julia_route(engine, execution)
    if route.runs_on_host_cpu and route.backend_id != "reactant_xla":
        return
    observation = RuntimeObservation(
        root, identity, authenticate_live_files=authenticate_live_files
    )
    if route.runs_on_host_cpu:
        _verify_reactant_cpu_observation(observation, execution, report, evidence)
        return
    _verify_reactant_gpu_observation(observation, execution, report, evidence)


def _verify_reactant_envelope(evidence: JsonObject, label: str) -> None:
    if evidence.get("schema") != _REACTANT_SCHEMA or evidence.get(
        "assessment_identity"
    ) != sha256_bytes(
        canonical_json_bytes(
            {name: value for name, value in evidence.items() if name != "assessment_identity"}
        )
    ):
        raise BenchmarkError(
            "BENCH_RUNTIME_IDENTITY", f"{label} assessment does not bind its public observation"
        )


def _extract_toolchain(producer: JsonObject, required: set[str], label: str) -> dict[str, str]:
    toolchain = {
        require_string(
            require_object(value, "runtime entry")["name"], "runtime name"
        ): require_string(require_object(value, "runtime entry")["version"], "runtime version")
        for value in require_array(producer["toolchain"], "actual runtime toolchain")
    }
    if not required.issubset(toolchain):
        raise BenchmarkError(
            "BENCH_RUNTIME_IDENTITY", f"{label} producer lacks its executed runtime toolchain"
        )
    return toolchain


def _verify_reactant_device(
    capabilities: JsonObject, evidence: JsonObject, expected: JsonObject, label: str
) -> None:
    devices = require_array(capabilities.get("device_rows"), "observed devices")
    if (
        evidence.get("device_key") != expected
        or len(devices) != 1
        or any(
            require_object(devices[0], "observed device").get(name) != value
            for name, value in expected.items()
        )
    ):
        raise BenchmarkError(
            "BENCH_RUNTIME_IDENTITY", f"{label} runtime observation belongs to another target"
        )
    _require_target_predicate(capabilities, evidence, expected, label)


def _verify_reactant_gpu_observation(
    observation: RuntimeObservation,
    execution: JsonObject,
    report: JsonObject,
    evidence: JsonObject,
) -> None:
    producer = require_object(observation.identity["producer"], "actual producer")
    _verify_reactant_envelope(evidence, "GPU")
    target: JsonObject = {"scheme": "hip_gcn_arch_name", "value": execution["device_id"]}
    expected: JsonObject = {
        **{
            name: execution[name]
            for name in ("engine_id", "backend_id", "provider_id", "device_id")
        },
        "target_identity": target,
    }
    capabilities = require_object(report.get("capabilities"), "observed capabilities")
    _verify_reactant_device(capabilities, evidence, expected, "GPU")
    toolchain = _extract_toolchain(
        producer, {"julia", "hip_runtime", "Reactant.jl", "Reactant_jll"}, "GPU"
    )
    observed = require_string(evidence.get("executed_runtime_identity"), "actual GPU runtime")
    if observed != f"Reactant {toolchain['Reactant.jl']} / HIP {toolchain['hip_runtime']}":
        raise BenchmarkError(
            "BENCH_RUNTIME_IDENTITY", "GPU executed runtime differs from its actual producer"
        )
    _verify_reactant_join(observation, evidence, producer, toolchain, target)


def _verify_reactant_cpu_observation(
    observation: RuntimeObservation,
    execution: JsonObject,
    report: JsonObject,
    evidence: JsonObject,
) -> None:
    producer = require_object(observation.identity["producer"], "actual producer")
    _verify_reactant_envelope(evidence, "Reactant CPU")
    capabilities = require_object(report.get("capabilities"), "observed capabilities")
    devices = require_array(capabilities.get("device_rows"), "observed devices")
    if len(devices) != 1:
        raise BenchmarkError(
            "BENCH_RUNTIME_IDENTITY", "Reactant CPU runtime observation belongs to another target"
        )
    device_row = require_object(devices[0], "observed device")
    raw_target = require_object(device_row.get("target_identity"), "observed host target")
    if raw_target.get("scheme") != _HOST_TARGET_SCHEME:
        raise BenchmarkError(
            "BENCH_RUNTIME_IDENTITY", "Reactant CPU runtime observation belongs to another target"
        )
    target_value = require_string(raw_target.get("value"), "observed host target value")
    expected: JsonObject = {
        **{
            name: execution[name]
            for name in ("engine_id", "backend_id", "provider_id", "device_id")
        },
        "target_identity": {"scheme": _HOST_TARGET_SCHEME, "value": target_value},
    }
    _verify_reactant_device(capabilities, evidence, expected, "Reactant CPU")
    toolchain = _extract_toolchain(
        producer, {"julia", "Reactant.jl", "Reactant_jll"}, "Reactant CPU"
    )
    observed = require_string(
        evidence.get("executed_runtime_identity"), "actual Reactant CPU runtime"
    )
    if observed != f"Reactant {toolchain['Reactant.jl']} / PJRT CPU":
        raise BenchmarkError(
            "BENCH_RUNTIME_IDENTITY",
            "Reactant CPU executed runtime differs from its actual producer",
        )
    _verify_reactant_cpu_join(observation, evidence, target_value)


def _require_target_predicate(
    capabilities: JsonObject, evidence: JsonObject, expected: JsonObject, label: str = "GPU"
) -> None:
    predicate = (
        ".".join(str(expected[name]) for name in ("engine_id", "backend_id", "provider_id"))
        + ".target_identity_observed"
    )
    for report_side, values in (
        (True, capabilities.get("predicate_rows")),
        (False, evidence.get("provider_predicates")),
    ):
        if values is None:
            raise BenchmarkError(
                "BENCH_RUNTIME_IDENTITY", f"{label} target was not affirmatively observed"
            )
        rows = [
            require_object(value, "target predicate")
            for value in require_array(values, "predicates")
        ]
        selected = [row for row in rows if row.get("predicate_id") == predicate]
        if len(selected) != 1 or selected[0].get("predicate_value") is not True:
            raise BenchmarkError(
                "BENCH_RUNTIME_IDENTITY", f"{label} target was not affirmatively observed"
            )
        if report_side and any(selected[0].get(name) != value for name, value in expected.items()):
            raise BenchmarkError(
                "BENCH_RUNTIME_IDENTITY", f"{label} target predicate belongs to another device"
            )


def _ordinal(value: object) -> int:
    # Existing Julia target join uses the nonnegative Cint PJRT/HIP device ordinal.
    if (
        not isinstance(value, str)
        or re.fullmatch(r"0|[1-9][0-9]*", value) is None
        or int(value) > (1 << 31) - 1
    ):
        raise BenchmarkError("BENCH_RUNTIME_IDENTITY", "GPU hardware ordinal is invalid")
    return int(value)


def _verify_reactant_cpu_join(
    observation: RuntimeObservation, evidence: JsonObject, target_value: str
) -> None:
    raw_join = evidence.get("target_join")
    if not isinstance(raw_join, dict):
        raise BenchmarkError("BENCH_RUNTIME_IDENTITY", "Reactant CPU actual target join is missing")
    require_exact_fields(
        raw_join,
        frozenset({"pjrt_local_hardware_id", "target_value", "runtime_path", "runtime_sha256"}),
        "Reactant CPU actual target join",
    )
    _ordinal(raw_join["pjrt_local_hardware_id"])
    if raw_join["target_value"] != target_value:
        raise BenchmarkError("BENCH_RUNTIME_IDENTITY", "Reactant PJRT CPU target join differs")
    require_sha256(
        raw_join["runtime_sha256"], "runtime_sha256", error_code="BENCH_RUNTIME_IDENTITY"
    )
    raw_path = require_string(raw_join["runtime_path"], "observed Reactant CPU runtime path")
    runtime = Path(raw_path)
    if (
        "\x00" in raw_path
        or not runtime.is_absolute()
        or any(part in {".", ".."} for part in runtime.parts)
        or _REACTANT_CPU_RUNTIME_SONAME.fullmatch(runtime.name) is None
    ):
        raise BenchmarkError(
            "BENCH_RUNTIME_IDENTITY", "observed Reactant CPU runtime path is invalid"
        )
    if observation.authenticate_live_files:
        if runtime.is_symlink():
            raise BenchmarkError(
                "BENCH_RUNTIME_IDENTITY", "observed Reactant CPU runtime path is a symlink"
            )
        _verify_observed_file(runtime, raw_join["runtime_sha256"], "Reactant CPU runtime")


def _verify_reactant_join(
    observation: RuntimeObservation,
    evidence: JsonObject,
    producer: JsonObject,
    toolchain: dict[str, str],
    target: JsonObject,
) -> None:
    join = require_object(evidence.get("target_join"), "Reactant actual target join")
    require_exact_fields(
        join,
        frozenset(
            {
                "pjrt_local_hardware_id",
                "hip_device_ordinal",
                "target_value",
                "runtime_version",
                "runtime_path",
                "runtime_sha256",
                "shim_path",
                "shim_sha256",
            }
        ),
        "Reactant actual target join",
    )
    if _ordinal(join["pjrt_local_hardware_id"]) != _ordinal(join["hip_device_ordinal"]) or (
        join["target_value"] != target["value"]
        or join["runtime_version"] != toolchain["hip_runtime"]
        or re.fullmatch(r"[1-9][0-9]*", toolchain["hip_runtime"]) is None
    ):
        raise BenchmarkError("BENCH_RUNTIME_IDENTITY", "Reactant PJRT/HIP runtime join differs")
    for name in ("runtime_sha256", "shim_sha256"):
        require_sha256(join[name], name, error_code="BENCH_RUNTIME_IDENTITY")
    artifacts = require_object(producer["build_artifacts"], "loaded project artifacts")
    if {"path": join["shim_path"], "sha256": join["shim_sha256"]} not in require_array(
        artifacts["files"], "loaded artifacts"
    ):
        raise BenchmarkError(
            "BENCH_RUNTIME_IDENTITY",
            "Reactant observation shim is not its loaded producer artifact",
        )
    shim = validate_relative_path(require_string(join["shim_path"], "observed shim path"), "shim")
    root = observation.root
    if observation.authenticate_live_files and not (root / shim).resolve().is_relative_to(
        root.resolve()
    ):
        raise BenchmarkError("BENCH_RUNTIME_IDENTITY", "observed shim escapes its source root")
    runtime = Path(require_string(join["runtime_path"], "observed runtime path"))
    if not runtime.is_absolute() or any(part in {".", ".."} for part in runtime.parts):
        raise BenchmarkError("BENCH_RUNTIME_IDENTITY", "observed HIP runtime path is invalid")
    # Offline replay authenticates retained receipts and producer joins only.
    # Live pre-clock admission also checks that the observed loaded bytes persist.
    if observation.authenticate_live_files:
        _verify_observed_file(root / shim, join["shim_sha256"], "shim")
        _verify_observed_file(runtime, join["runtime_sha256"], "HIP runtime")


def _verify_observed_file(path: Path, expected: object, description: str) -> None:
    try:
        # Loaded libraries may be hardlinked by their system package manager.
        # This is read-only byte custody, not executable launch-descriptor custody.
        resolved = path.resolve(strict=True)
        descriptor = os.open(resolved, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW | os.O_NONBLOCK)
        try:
            _, digest = regular_descriptor_identity(descriptor, error_code="BENCH_RUNTIME_IDENTITY")
        finally:
            os.close(descriptor)
    except (OSError, BenchmarkError) as error:
        raise BenchmarkError(
            "BENCH_RUNTIME_IDENTITY", f"actual observed {description} cannot be authenticated"
        ) from error
    if digest != expected:
        raise BenchmarkError(
            "BENCH_RUNTIME_IDENTITY", f"actual observed {description} digest differs"
        )
