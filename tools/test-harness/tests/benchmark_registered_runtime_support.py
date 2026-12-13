"""Synthetic public protocol fixture; never Julia or numerical qualification evidence."""

from __future__ import annotations

import inspect
import os
import sys
from dataclasses import replace
from pathlib import Path
from typing import cast

from benchmark_capability_answer_support import (
    _prepare_synthetic_evidence,
    synthetic_capability_reference,
    synthetic_route_capabilities,
)
from benchmark_measurement_support import reference
from benchmark_source_support import RUNTIME_LOCK_PATH, declare_synthetic_inputs
from benchmark_support import run_git
from capability_admission.test_benchmark_family_admission import layout_cell
from kamerton_benchmark.jsonio import (
    JsonObject,
    canonical_json_bytes,
    load_json,
    require_array,
    require_object,
    sha256_bytes,
)
from kamerton_benchmark.models import BenchmarkCell
from kamerton_benchmark.ordinary.ordinary_requests import output_declaration
from kamerton_benchmark.runtime import runtime_identity
from kamerton_benchmark.runtime.registered_runtime import capture_registered_runtime
from kamerton_benchmark.runtime.runtime_identity import RuntimeQuery
from kamerton_benchmark.runtime.source_binding import bound_source_environment, source_projection
from measurement.test_benchmark_measurement_build import interpreted_repository

REACTANT_MANIFEST = "src/julia/Kamerton/environments/reactant/Manifest.toml"
CORE_PROJECT = "src/julia/Kamerton/Project.toml"
MANIFEST = REACTANT_MANIFEST
ENTRY = "build/bin/kamerton-engine-julia"
TEMPLATE = "src/julia/TEST_ONLY_FAKE_ENTRY.in"
# The synthetic OpenBLAS launcher ends its executed runtime with the BLAS setting it ran, as the
# shipped launcher does; FAKE_EXECUTED_RUNTIME replaces the whole string in refusal controls.
SYNTHETIC_EXECUTED_RUNTIME = "julia 1.13.1 TEST_ONLY_cpu mechanism=pinned_sgemm threads=4"


def registered_repository(
    tmp_path: Path,
) -> tuple[RuntimeQuery, BenchmarkCell, JsonObject, JsonObject]:
    """One fake Python executable stands in for the registered Julia launcher in controls."""
    root, old, producer, _packages = interpreted_repository(tmp_path)
    manifest, layout = _registered_authority(root)
    _write_synthetic_launcher(root)
    host = root / "build/host/julia"
    host.parent.mkdir(parents=True)
    host.symlink_to(Path(sys.executable).resolve())
    environment = {
        name: str(value)
        for name, value in require_object(
            require_object(old.route_binding, "route")["environment"], "environment"
        ).items()
    }
    environment.update(
        PATH=str(host.parent) + os.pathsep + environment.get("PATH", ""),
        KAMERTON_JULIA_ROCM_DEPOT_PATH=str(root / "build/synthetic-rocm-depot"),
        FAKE_PUBLIC_PRODUCER=str(root / "build/synthetic-producer.json"),
    )
    execution = old.requested_execution | layout.requested_execution
    producer["implementation"] = {
        "projection_id": "julia",
        "family_id": "julia",
        "engine_id": "julia",
        "registered": True,
    }
    producer["toolchain"] = [{"name": "julia", "version": "1.13.1"}]
    producer["dependency_locks"] = {
        "files": [{"path": MANIFEST, "sha256": sha256_bytes(manifest.read_bytes())}],
        "absence_reason": None,
    }
    producer["build_artifacts"] = {
        "files": [{"path": "build/synthetic-control.so", "sha256": "d" * 64}],
        "absence_reason": None,
    }
    declare_synthetic_inputs(root, "julia", (MANIFEST, CORE_PROJECT, TEMPLATE))
    decoy_lock = root / RUNTIME_LOCK_PATH
    decoy_lock.parent.mkdir(parents=True, exist_ok=True)
    decoy_lock.write_bytes(b"synthetic non-julia lock; no engine was executed\n")
    run_git(root, "add", ".")
    run_git(root, "commit", "--quiet", "-m", "synthetic public protocol authority")
    source = runtime_identity.source_identity(root, engine_id="julia")
    environment = bound_source_environment(environment, source)
    require_object(producer["source"], "source").update(
        commit=source["source_commit"],
        tree=source["source_tree"],
        roots=["src/julia/Kamerton"],
    )
    (root / "build/synthetic-producer.json").write_bytes(canonical_json_bytes(producer))
    query = RuntimeQuery(
        root,
        root / ENTRY,
        "julia",
        environment,
        execution=execution,
        training_profile=old.training_profile,
    )
    identity = capture_registered_runtime(query, producer, source)
    (root / "build/runtime-identity.json").write_bytes(canonical_json_bytes(identity))
    declaration: JsonObject = require_object(old.route_binding, "route") | {
        "argv": [str(root / ENTRY)],
        "environment": cast(JsonObject, environment),
        "runtime_inputs": [
            reference(root, path)
            for path in ("build/runtime-identity.json", MANIFEST, CORE_PROJECT, TEMPLATE)
        ],
        "build_outputs": [reference(root, ENTRY)],
        "producer_identity_sha256": sha256_bytes(canonical_json_bytes(producer)),
    }
    cell = replace(old, engine_id="julia", requested_execution=execution, route_binding=declaration)
    return query, cell, producer, identity


def retained_binding(query: RuntimeQuery, cell: BenchmarkCell, identity: JsonObject) -> JsonObject:
    """Exactly the fields replayed by the binding validator, all synthetic."""
    launcher = require_object(identity["launcher"], "launcher")
    return {
        "repository_root": str(query.root),
        **{name: identity[name] for name in ("engine_id", "requested_execution")},
        **source_projection(identity),
        **require_object(cell.route_binding, "route"),
        "build_commands": [["/bin/true", "--release"]],
        "build_configuration": {"runtime_identity": identity},
        "executable_sha256": launcher["sha256"],
        "executable_byte_count": launcher["byte_count"],
    }


def _synthetic_launcher_evidence_patch() -> str:
    return (
        "public_evidence = json.loads(evidence)\n"
        'is_reactant = request["requested_execution"]["backend_id"] == "reactant_xla"\n'
        'public_evidence["schema"] = ('
        '"kamerton.julia_reactant_capability_evidence/v1" if is_reactant '
        'else "kamerton.julia_capability_evidence/v1")\n'
        'public_evidence["battery_revision"] = "julia-strict-scalar-v1"\n'
        'public_evidence["provider_predicates"] = []\n'
        'public_evidence["predicate_id"] = ".".join('
        'request["requested_execution"][k] for k in ("engine_id", "backend_id", "provider_id")'
        ') + ".execution_environment_strict_scalar_semantics"\n'
        'public_evidence["predicate_value"] = True\n'
        '_witness_ids = ("environment", '
        '*(f"log32.{i}" for i in range(19)), '
        '*(f"div32.{i}" for i in range(10)), '
        '*(f"sqrt32.{i}" for i in range(17)))\n'
        'public_evidence["witness_results"] = ['
        '{"witness_id": wid, "expected_bits": "0000000000000001", '
        '"observed_bits": "0000000000000001", "passed": True} for wid in _witness_ids]\n'
        'public_evidence["producer_identity_sha256"] = '
        "hashlib.sha256(encode(producer)).hexdigest()\n"
        'public_evidence["executed_runtime_identity"] = os.environ.get('
        f'"FAKE_EXECUTED_RUNTIME", {SYNTHETIC_EXECUTED_RUNTIME!r})\n'
        "evidence = encode(public_evidence)\nevidence_path.write_bytes(evidence)"
    )


def _write_synthetic_launcher(root: Path) -> None:
    """Extend only the existing fake executable's public fixture, never real engine math."""
    source = next(
        (root / "build/dotnet/bin").rglob("kamerton-engine-dotnet_educational")
    ).read_text(encoding="utf-8")
    source = source.replace('("init", "train")', '("init", "train", "forward")')
    forward_outputs = [output_declaration(name) for name in ("output", "activation_cache")]
    source = source.replace(
        '    if request["expected_outputs"] != declarations:',
        '    if request["verb"] == "init" and '
        'request["configuration"]["optimizer_configuration"] is None:\n'
        "        declarations = [row for row in declarations "
        'if row["name"] in {"initial_parameters", "initialization_record"}]\n'
        '    if request["verb"] == "forward":\n'
        f"        declarations = {forward_outputs!r}\n"
        '    if request["expected_outputs"] != declarations:',
    )
    source = source.replace(
        '"snapshots": [], "train_steps": steps',
        '"snapshots": ([snapshot] if request["verb"] == "forward" else []), "train_steps": steps',
    )
    insertion = (
        'producer = json.loads(Path(os.environ["FAKE_PUBLIC_PRODUCER"]).read_bytes())\n'
        'snapshot = {"snapshot_identity": {"producer_verb":"forward","phase":"forward",'
        '"type":"activation_cache_v1","payload_artifact_name":"activation_cache"}, '
        '"execution_identities":{"requested_execution":request["requested_execution"],'
        '"resolved_execution":request["requested_execution"]}, "producer_identity":producer, '
        '"optimizer_state_identity":None,"prng_identity":None,"target_artifact_identity":None,'
        '"input_artifact_identities":[],"payload_inventory_identity":{},'
        '"spec_versions":{"synthetic_fixture":"TEST_ONLY_synthetic_v1"},'
        '"file_format_versions":{},"protocol_versions":{},"configuration_sha256":"d"*64,'
        '"parameter_inventory_sha256":"e"*64,"parameter_generation_id":"f"*64,'
        '"parameter_fingerprint_sha256":"0"*64}\n'
        'if request["verb"] == "forward" and "FAKE_PROBE_SLEEP" in os.environ:\n'
        '    Path(os.environ["FAKE_PROBE_PID"]).write_text(str(os.getpid()))\n'
        '    __import__("time").sleep(float(os.environ["FAKE_PROBE_SLEEP"]))\n'
    )
    source = source.replace(
        'if request["verb"] in ("init", "train", "forward"):',
        insertion + 'if request["verb"] in ("init", "train", "forward"):',
    )
    source = source.replace(
        "evidence_path.write_bytes(evidence)", _synthetic_launcher_evidence_patch()
    )
    source += (
        "\nimport copy\nfrom typing import Any\ncanonical_json_bytes = encode\n"
        + inspect.getsource(synthetic_capability_reference)
        + "\n"
        + inspect.getsource(_prepare_synthetic_evidence)
        + "\n"
        + inspect.getsource(synthetic_route_capabilities)
        + "\npublic_evidence = json.loads(evidence_path.read_bytes())\n"
        'report["capabilities"].update(synthetic_route_capabilities('
        'request["requested_execution"], public_evidence, report["outputs"][0]))\n'
        "evidence_path.write_bytes(encode(public_evidence))\n"
        '\nreport["capabilities"]["training_state_residency"] = '
        '[{"resolved_execution":request["requested_execution"],"status":"implemented"}]\n'
        'report["capabilities"]["repeatability"] = '
        '[{"resolved_execution":request["requested_execution"],'
        '"declaration":"repeatable","status":"not_assessed"}]\n'
        "report_path.write_bytes(encode(report))\n"
    )
    (root / TEMPLATE).write_text(source, encoding="utf-8")
    (root / ENTRY).parent.mkdir(parents=True)
    (root / ENTRY).write_text(source, encoding="utf-8")
    (root / ENTRY).chmod(0o755)


def _registered_authority(root: Path) -> tuple[Path, BenchmarkCell]:
    """Install a closed synthetic registry and Manifest, not registered Julia evidence."""
    for path, array, key in (
        ("spec/engines.json", "engines", "engine_id"),
        ("spec/quality-gates.json", "components", "component_id"),
    ):
        document = load_json(root / path, "synthetic registry")
        row = require_object(require_array(document[array], array)[0], "row")
        row[key] = "julia"
        if key == "component_id":
            require_object(row["gates"], "gates")["build"] = [["/bin/true", "--release"]]
        (root / path).write_bytes(canonical_json_bytes(document))
    row, layout = layout_cell("julia", "cpu_blas", "cpu")
    row["executable"] = {"build_artifact": ENTRY, "source_template": TEMPLATE}
    (root / "spec/julia-package-layout.json").write_bytes(
        canonical_json_bytes(
            {
                "engines": [row],
                "runtime_source_inputs": {
                    "julia": {
                        "cpu_blas": [CORE_PROJECT, REACTANT_MANIFEST],
                        "reactant_xla": [CORE_PROJECT, REACTANT_MANIFEST],
                    },
                },
            }
        )
    )
    manifest = root / REACTANT_MANIFEST
    manifest.parent.mkdir(parents=True)
    manifest.write_text(
        '[[deps.Kamerton]]\nuuid="shared-control"\nversion="0.1.0"\n',
        encoding="utf-8",
    )
    project = root / CORE_PROJECT
    project.write_text(
        'name = "Kamerton"\nuuid = "shared-control"\nversion = "0.1.0"\n',
        encoding="utf-8",
    )
    return manifest, layout
