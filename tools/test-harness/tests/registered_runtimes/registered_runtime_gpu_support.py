"""Synthetic Julia route authority and GPU metadata joins; no Julia, GPU or numerical evidence."""

from __future__ import annotations

import copy
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

from benchmark_measurement_support import reference
from benchmark_registered_runtime_support import (
    CORE_PROJECT,
    ENTRY,
    REACTANT_MANIFEST,
    TEMPLATE,
    registered_repository,
)
from benchmark_source_support import declare_synthetic_inputs
from benchmark_support import run_git
from capability_admission.test_benchmark_family_admission import layout_cell
from kamerton_benchmark.jsonio import (
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    load_json,
    require_object,
    sha256_bytes,
)
from kamerton_benchmark.measurement.measurement_routes import _route_identity, runtime_input_closure
from kamerton_benchmark.models import BenchmarkCell
from kamerton_benchmark.runtime import runtime_identity
from kamerton_benchmark.runtime.interpreted_runtime import query_runtime_identity
from kamerton_benchmark.runtime.registered_runtime import capture_registered_runtime
from kamerton_benchmark.runtime.registered_runtime_gpu import verify_registered_gpu_observation
from kamerton_benchmark.runtime.runtime_identity import RuntimeQuery
from kamerton_benchmark.runtime.source_binding import bound_source_environment, source_projection

_SHIM_BYTES = b"TEST_ONLY real temporary shim file"
_SHIM: JsonObject = {
    "path": "build/reactant-hip-target/libkamerton_reactant_hip_target.so",
    "sha256": sha256_bytes(_SHIM_BYTES),
}

# Adds one route's own producer facts (and launcher additions) before the authority commit.
type RouteFacts = Callable[[Path, str, JsonObject], None]


def _route_source_layout(row: JsonObject) -> JsonObject:
    return {
        "engines": [row],
        "runtime_source_inputs": {
            "julia": {
                "cpu_blas": [CORE_PROJECT, REACTANT_MANIFEST],
                "reactant_xla": [CORE_PROJECT, REACTANT_MANIFEST],
            },
        },
    }


def _bound_fixture_environment(query: RuntimeQuery, source: JsonObject) -> dict[str, str]:
    environment = {
        name: value
        for name, value in query.environment.items()
        if name not in {"KAMERTON_SOURCE_TREE", "KAMERTON_SOURCE_COMMIT"}
    }
    return bound_source_environment(environment, source)


def adapted_route(
    tmp_path: Path, row_and_cell: tuple[JsonObject, BenchmarkCell], route_facts: RouteFacts
) -> tuple[RuntimeQuery, JsonObject, JsonObject]:
    """Adapt synthetic launcher authority to one Julia layout route, never actual runtime facts.

    The caller supplies the route's layout row and cell and its own producer facts; this commits
    the synthetic authority and captures the runtime identity the probe must reproduce.
    """
    query, _cell, producer, _identity = registered_repository(tmp_path)
    row, cell = row_and_cell
    engine = cell.engine_id
    entry = "build/bin/kamerton-engine-" + engine
    (query.root / entry).write_bytes((query.root / ENTRY).read_bytes())
    (query.root / entry).chmod(0o755)
    row["executable"] = {"build_artifact": entry, "source_template": TEMPLATE}
    (query.root / "spec/julia-package-layout.json").write_bytes(
        canonical_json_bytes(_route_source_layout(row))
    )
    manifest = REACTANT_MANIFEST
    producer = copy.deepcopy(producer)
    require_object(producer["implementation"], "scope")["family_id"] = engine
    producer["dependency_locks"] = {
        "files": [{"path": manifest, "sha256": sha256_bytes((query.root / manifest).read_bytes())}],
        "absence_reason": None,
    }
    route_facts(query.root, entry, producer)
    declare_synthetic_inputs(query.root, engine, (manifest, CORE_PROJECT, TEMPLATE))
    run_git(query.root, "add", ".")
    run_git(query.root, "commit", "--quiet", "-m", "synthetic Julia route protocol authority")
    source = runtime_identity.source_identity(query.root, engine_id=engine)
    require_object(producer["source"], "source").update(
        commit=source["source_commit"], tree=source["source_tree"]
    )
    # Every adapted route launches, as its real launcher does, with one OpenBLAS thread; only the
    # OpenBLAS route sets its own count.
    query = replace(
        query,
        engine_id=engine,
        interpreter=query.root / entry,
        execution=require_object(query.execution, "execution") | cell.requested_execution,
        environment=_bound_fixture_environment(query, source) | {"OPENBLAS_NUM_THREADS": "1"},
    )
    identity = capture_registered_runtime(query, producer, source)
    (query.root / "build/synthetic-producer.json").write_bytes(canonical_json_bytes(producer))
    return query, producer, identity


def sorted_toolchain(entries: list[JsonValue]) -> list[JsonValue]:
    """Producer toolchain rows in their required name order."""
    return sorted(entries, key=lambda value: str(require_object(value, "entry")["name"]))


def _gpu_route_facts(root: Path, entry: str, producer: JsonObject) -> None:
    """HIP toolchain rows, the loaded Reactant shim and an observed HIP runtime file."""
    _gpu_public_launcher(root, entry)
    producer["toolchain"] = sorted_toolchain(
        [
            {"name": "julia", "version": "1.13.1"},
            {"name": "hip_runtime", "version": "70100000"},
            {"name": "Reactant.jl", "version": "0.2.0"},
            {"name": "Reactant_jll", "version": "0.1.0"},
        ]
    )
    shim_file = root / str(_SHIM["path"])
    shim_file.parent.mkdir(parents=True, exist_ok=True)
    shim_file.write_bytes(_SHIM_BYTES)
    (root / "build/observed-runtime.so").write_bytes(b"TEST_ONLY real temporary HIP file")
    producer["build_artifacts"] = {"files": [_SHIM], "absence_reason": None}


def gpu_observation(
    tmp_path: Path, engine: str
) -> tuple[RuntimeQuery, JsonObject, JsonObject, Path]:
    """Adapt synthetic launcher authority to one GPU route, never actual Julia runtime facts."""
    query, producer, identity = adapted_route(
        tmp_path,
        layout_cell(engine, "reactant_xla", "gfx1151"),
        _gpu_route_facts,
    )
    directory = query.root / "build/gpu-probe-control"
    (directory / "capabilities/outputs").mkdir(parents=True)
    evidence, report = _observations(query, producer, _SHIM)
    (directory / "capabilities/outputs/capability.json").write_bytes(canonical_json_bytes(evidence))
    (directory / "capabilities/outputs/report.json").write_bytes(canonical_json_bytes(report))
    return query, producer, identity, directory


def probe_replay_binding(
    query: RuntimeQuery, identity: JsonObject, producer: JsonObject
) -> JsonObject:
    """Exactly the binding fields the retained public-probe replay reads; all synthetic."""
    return {
        **source_projection(identity),
        "repository_root": str(query.root),
        "requested_execution": query.execution,
        "argv": [str(query.interpreter)],
        "environment": dict(query.environment),
        "producer_identity_sha256": sha256_bytes(canonical_json_bytes(producer)),
    }


def _gpu_public_launcher(root: Path, entry: str) -> None:
    """Optional fake transport payload, never a GPU or numerical implementation."""
    source = (root / TEMPLATE).read_text(encoding="utf-8")
    source += """
if request["verb"] == "capabilities" and "FAKE_GPU_OBSERVATION" in os.environ:
    observed = json.loads(Path(os.environ["FAKE_GPU_OBSERVATION"]).read_bytes())
    observed["producer_identity_sha256"] = hashlib.sha256(encode(producer)).hexdigest()
    observed.pop("assessment_identity", None)
    observed["assessment_identity"] = hashlib.sha256(encode(observed)).hexdigest()
    output = report["outputs"][0]
    capabilities = report["capabilities"]
    capabilities.update(synthetic_route_capabilities(
        request["requested_execution"], observed, output))
    Path(output["path"]).write_bytes(encode(observed))
    report_path.write_bytes(encode(report))
"""
    (root / TEMPLATE).write_text(source, encoding="utf-8")
    (root / entry).write_text(source, encoding="utf-8")
    (root / entry).chmod(0o755)


def _observations(
    query: RuntimeQuery, producer: JsonObject, shim: JsonObject
) -> tuple[JsonObject, JsonObject]:
    execution = require_object(query.execution, "execution")
    device: JsonObject = {
        **{
            name: execution[name]
            for name in ("engine_id", "backend_id", "provider_id", "device_id")
        },
        "target_identity": {"scheme": "hip_gcn_arch_name", "value": "gfx1151"},
    }
    predicate: JsonObject = {
        "predicate_id": ".".join(
            str(execution[name]) for name in ("engine_id", "backend_id", "provider_id")
        )
        + ".target_identity_observed",
        "predicate_value": True,
    }
    evidence: JsonObject = {
        "schema": "kamerton.julia_reactant_capability_evidence/v1",
        "device_key": device,
        "executed_runtime_identity": "Reactant 0.2.0 / HIP 70100000",
        "producer_identity_sha256": sha256_bytes(canonical_json_bytes(producer)),
        "provider_predicates": [predicate],
    }
    witness_ids = (
        "environment",
        *(f"log32.{index}" for index in range(19)),
        *(f"div32.{index}" for index in range(10)),
        *(f"sqrt32.{index}" for index in range(17)),
    )
    prefix = ".".join(str(execution[name]) for name in ("engine_id", "backend_id", "provider_id"))
    evidence["battery_revision"] = "julia-strict-scalar-v1"
    evidence["fixture_identity"] = {
        "source_path": "synthetic/fixture.json",
        "byte_count": "1",
        "sha256": "0" * 64,
        "schema_version": "synthetic_v1",
    }
    evidence["predicate_id"] = prefix + ".execution_environment_strict_scalar_semantics"
    evidence["predicate_value"] = True
    evidence["witness_results"] = [
        {
            "witness_id": witness_id,
            "expected_bits": "0000000000000001",
            "observed_bits": "0000000000000001",
            "passed": True,
        }
        for witness_id in witness_ids
    ]
    evidence["target_join"] = {
        "pjrt_local_hardware_id": "0",
        "hip_device_ordinal": "0",
        "target_value": "gfx1151",
        "runtime_version": "70100000",
        "runtime_path": str(query.root / "build/observed-runtime.so"),
        "runtime_sha256": sha256_bytes((query.root / "build/observed-runtime.so").read_bytes()),
        "shim_path": shim["path"],
        "shim_sha256": shim["sha256"],
    }
    evidence["assessment_identity"] = sha256_bytes(canonical_json_bytes(evidence))
    report: JsonObject = {
        "outputs": [{"path": "outputs/capability.json"}],
        "capabilities": {"device_rows": [device], "predicate_rows": [device | predicate]},
    }
    return evidence, report


def save_evidence(directory: Path, evidence: JsonObject) -> None:
    """Reauthenticate a deliberate metadata mutation so the specific join check is exercised."""
    evidence.pop("assessment_identity", None)
    evidence["assessment_identity"] = sha256_bytes(canonical_json_bytes(evidence))
    (directory / "capabilities/outputs/capability.json").write_bytes(canonical_json_bytes(evidence))


def verify_gpu_fixture(query: RuntimeQuery, identity: JsonObject, directory: Path) -> None:
    """Only unit-fixture I/O; production joins the already authenticated captured documents."""
    verify_registered_gpu_observation(
        query.root,
        identity,
        load_json(directory / "capabilities/outputs/report.json", "GPU report control"),
        load_json(directory / "capabilities/outputs/capability.json", "GPU evidence control"),
        authenticate_live_files=True,
    )


def public_gpu_probe(
    tmp_path: Path, engine: str, *, hardlink_runtime: bool = False
) -> tuple[RuntimeQuery, JsonObject, Path, JsonObject]:
    """Real synthetic public protocol receipts, explicitly not a physical GPU observation."""
    query, producer, identity, metadata = gpu_observation(tmp_path, engine)
    if hardlink_runtime:
        runtime = query.root / "build/observed-runtime.so"
        runtime.with_name("observed-runtime-hardlink.so").hardlink_to(runtime)
        expected_link_count = 2
        assert runtime.stat().st_nlink == expected_link_count
    directory = query.root / "build/public-gpu-positive"
    query = replace(
        query,
        log_directory=directory,
        environment=query.environment
        | {
            "FAKE_GPU_OBSERVATION": str(metadata / "capabilities/outputs/capability.json"),
            "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
            "XLA_REACTANT_GPU_PREALLOCATE": "false",
        },
    )
    assert query_runtime_identity(query) == identity
    launcher = require_object(identity["launcher"], "launcher")
    execution = require_object(query.execution, "execution")
    engine_row, cell = layout_cell(engine, str(execution["backend_id"]), "gfx1151")
    binding: JsonObject = {
        **probe_replay_binding(query, identity, producer),
        "engine_id": identity["engine_id"],
        "route": _route_identity(engine_row, cell),
        "runtime_inputs": runtime_input_closure(
            query.root,
            engine,
            [reference(query.root, "build/public-gpu-positive/runtime-identity.json")],
            execution=execution,
        ),
        "build_outputs": [
            reference(query.root, query.interpreter.relative_to(query.root).as_posix())
        ],
        "build_configuration": {"runtime_identity": identity},
        "build_commands": [["/bin/true", "--release"]],
        "executable_sha256": launcher["sha256"],
        "executable_byte_count": launcher["byte_count"],
        "training_profile": query.training_profile,
        "qualification": None,
    }
    return query, identity, directory, binding
