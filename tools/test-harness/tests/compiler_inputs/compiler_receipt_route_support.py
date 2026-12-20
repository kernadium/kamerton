"""Explicit fake route builds around real source admission; never numerical acceptance evidence."""

from __future__ import annotations

import json
import shutil
from collections.abc import Callable
from pathlib import Path

import pytest
from benchmark_adaptive_worker_support import stub_build
from benchmark_measurement_support import create_measurement_repository, healthy_boundary, reference
from benchmark_registered_runtime_support import ENTRY, TEMPLATE, _write_synthetic_launcher
from benchmark_support import FakeRepository, engine_registry_row, run_git
from kamerton_benchmark.jsonio import (
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    load_json,
    require_array,
    require_object,
    require_string,
    sha256_bytes,
)
from kamerton_benchmark.machine.readiness import observe_readiness
from kamerton_benchmark.measurement import measurement_routes
from kamerton_benchmark.measurement.measurement_build import (
    BuildRunOptions,
    registered_build_commands,
)
from kamerton_benchmark.measurement.measurement_work import StorageContext
from kamerton_benchmark.measurement.session_measurement import SESSION_TIMING_SCOPE
from kamerton_benchmark.models import load_plan
from kamerton_benchmark.results.report import CampaignContext, expected_result_identity
from kamerton_benchmark.runtime.route_inputs import make_cpp_build_intent
from kamerton_benchmark.runtime.source_binding import capture_source_binding
from meas_policy_test_support import install_synthetic_meas_policy, load_synthetic_session_settings

from compiler_inputs.cpp_compiler_fixture import (
    configure_native,
    prepare_native_repository,
    write_native_metadata,
)
from compiler_inputs.rust_compiler_inputs_support import (
    rebind_synthetic_receipt,
    synthetic_repository,
)


def retain_scope_observation(
    storage: StorageContext, binding: JsonObject
) -> tuple[JsonObject, JsonObject]:
    """Complete real replay-scope inputs, not a fabricated full result or timing receipt."""
    store, bundle = storage
    root = Path(require_string(binding["repository_root"], "synthetic repository"))
    plan = load_plan(root, bundle / "plan.json")
    cell = plan.cells[0]
    identity = expected_result_identity(
        CampaignContext("TEST_ONLY-campaign", "TEST_ONLY-job", "TEST_ONLY-state", (cell.cell_id,)),
        plan,
        cell,
    )
    readiness = observe_readiness(
        sys_root=root / "TEST_ONLY-sys", proc_root=root / "TEST_ONLY-proc", logical_cpu_count=1
    )
    store.create_once_json(bundle / "readiness.json", readiness)
    parameters = require_object(plan.measurement_parameters, "measurement parameters")
    # This synthetic lock is a scope-only negative-control seam, not physical lock evidence.
    lock: JsonObject = {"resolved_path": parameters["lock_identity"], "device": 1, "inode": 2}
    boundary = healthy_boundary()
    boundary["lock"] = dict(lock)
    raw: JsonObject = {
        **identity,
        "binding": binding,
        "readiness": readiness,
        "binding_sha256": sha256_bytes(canonical_json_bytes(binding)),
        "requested_execution": cell.requested_execution,
        "requested_execution_sha256": sha256_bytes(canonical_json_bytes(cell.requested_execution)),
        "measurement_parameters": parameters,
        "report_kind": plan.report_kind,
        "timing_scope": SESSION_TIMING_SCOPE,
        "measurement_lock": lock,
        "session_start": boundary,
        "pairs": [],
        "publication_eligible": False,
        "qualification": "unqualified",
    }
    return raw, identity


def install_fake_route_build(
    monkeypatch: pytest.MonkeyPatch,
    receipt_path: str,
    *,
    rebuilt: Callable[[Path], None] | None = None,
) -> list[int]:
    """Only the route's labelled build boundary is fake; source/binding/replay remain real."""
    builds: list[int] = []

    def fake_build(
        root: Path,
        engine_id: str,
        environment: dict[str, str],
        logs: Path,
        *,
        options: BuildRunOptions,
    ) -> list[JsonValue]:
        commands = stub_build(root, engine_id, environment, logs, options=options)
        builds.append(len(builds) + 1)
        # Different serialized proof bytes force binding to use the post-build reference.
        proof = load_json(root / receipt_path, "TEST_ONLY rebuilt compiler proof")
        (root / receipt_path).write_text(json.dumps(proof, indent=builds[-1]))
        if rebuilt is not None:
            rebuilt(root)
        return commands

    monkeypatch.setattr(measurement_routes, "_registered_build", fake_build)
    return builds


def create_receipt_route_repository(
    tmp_path: Path, engine: str, *, native_intent: bool = False, untimed_train: bool = False
) -> tuple[FakeRepository, str]:
    """Reuse ordinary plan/workload fixtures, changing only their labelled native source owner.

    A native intent belongs to a timed forward session, or with ``untimed_train`` to the
    untimed train cell of a correctness plan, as the learning check prepares it.
    """
    fake = create_measurement_repository(tmp_path, kind="build")
    family = engine.split("_", 1)[0]
    if family == "rust":
        receipt = synthetic_repository(fake.root, "sha1", initialized=True)
    else:
        prepare_native_repository(fake.root)  # Tiny real host compiler fixture; requires native GO.
    plan = load_json(fake.plan, "TEST_ONLY native route plan")
    execution: JsonObject = {}
    for value in require_array(plan["cells"], "cells"):
        cell = require_object(value, "cell")
        cell["engine_id"] = engine
        execution = require_object(cell["requested_execution"], "execution")
        execution["engine_id"] = engine
    layout_path = fake.root / f"spec/{family}-package-layout.json"
    layout = load_json(layout_path, "TEST_ONLY native layout")
    layout["engines"] = [
        {
            "engine_id": engine,
            **{
                name: execution[name]
                for name in ("backend_id", "provider_id", "device_id", "target_id")
            },
        }
    ]
    if native_intent:
        _native_intent_metadata(fake, layout, plan, untimed_train=untimed_train)
    layout_path.write_bytes(canonical_json_bytes(layout))
    (fake.root / "spec/engines.json").write_bytes(
        canonical_json_bytes(
            {
                "engines": [engine_registry_row(engine)],
            }
        )
    )
    fake.plan.write_bytes(canonical_json_bytes(plan))
    run_git(fake.root, "add", ".")
    run_git(fake.root, "commit", "--quiet", "-m", "TEST_ONLY native route metadata")
    if family == "rust":
        rebind_synthetic_receipt(fake.root, receipt)
    else:
        configure_native(fake.root)
        write_native_metadata(fake.root)
    declaration = require_object(
        require_object(layout["consumed_inputs"], "input providers")[engine], "provider"
    )
    return fake, require_string(declaration["compiler_inputs"], "compiler receipt path")


def _native_intent_metadata(
    fake: FakeRepository, layout: JsonObject, plan: JsonObject, *, untimed_train: bool
) -> None:
    """Four explicitly fake registered build rows surround the genuine tiny compiler proof."""
    row = require_object(require_array(layout["engines"], "engines")[0], "engine")
    row["executable"] = {
        "project_path": "src/cpp/hip/CMakeLists.txt",
        "name": "TEST_ONLY-native-image",
    }
    registry = load_json(fake.root / "spec/quality-gates.json", "TEST_ONLY registry")
    owner = next(
        require_object(value, "component")
        for value in require_array(registry["components"], "components")
        if require_object(value, "component")["component_id"] == "cpp_hip"
    )
    commands = require_array(require_object(owner["gates"], "gates")["build"], "build")
    require_array(commands[0], "configure").append("-DCMAKE_BUILD_TYPE=Release")
    commands.extend(
        [
            ["cmake", "--build", "build/cpp-hip/gate-device-release"],
            [
                "cmake",
                "--fresh",
                "-S",
                "TEST_ONLY-other-project",
                "-B",
                "build/TEST_ONLY-other",
                "-DCMAKE_BUILD_TYPE=Release",
            ],
            ["cmake", "--build", "build/TEST_ONLY-other"],
        ]
    )
    (fake.root / "spec/quality-gates.json").write_bytes(canonical_json_bytes(registry))
    project = Path(__file__).resolve().parents[4]
    # The committed route settings name the shared measurement settings; the production loader
    # resolves them into the measurement parameters every prepared session plan carries.
    settings = load_synthetic_session_settings(
        Path("benchmarks/plans/cpp-hip-forward-session.json")
    ).document
    execution = require_object(settings["requested_execution"], "execution")
    row.update(
        {
            field: execution[field]
            for field in ("backend_id", "provider_id", "device_id", "target_id")
        }
    )
    if untimed_train:
        plan["report_kind"] = "correctness"
        for value in require_array(plan["cells"], "cells"):
            require_object(value, "cell").update(
                backend_id=execution["backend_id"], requested_execution=execution
            )
        return
    original_parameters = require_object(plan["measurement_parameters"], "synthetic parameters")
    plan["report_kind"] = "benchmark"
    plan["measurement_parameters"] = settings["measurement_parameters"]
    parameters = require_object(plan["measurement_parameters"], "parameters")
    parameters["lock_identity"] = str(fake.root / "build/machine.lock")
    require_object(parameters["fitness"], "fitness")["power_profile"] = require_object(
        original_parameters["fitness"], "synthetic fitness"
    )["power_profile"]
    decisions = require_object(plan["decision_digests"], "decisions")
    _, meas_sha = install_synthetic_meas_policy(fake.root)
    decisions["MEAS-001"] = meas_sha
    scen_path = "spec/decisions/SCEN-001.json"
    shutil.copyfile(project / scen_path, fake.root / scen_path)
    decisions["SCEN-001"] = sha256_bytes((fake.root / scen_path).read_bytes())
    for value in require_array(plan["cells"], "cells"):
        cell = require_object(value, "cell")
        workload_path = require_string(
            require_object(cell["training_profile"], "workload reference")["path"], "workload path"
        )
        workload = load_json(fake.root / workload_path, "synthetic forward workload")
        workload["optimizer_configuration"] = None
        (fake.root / workload_path).write_bytes(canonical_json_bytes(workload))
        cell["training_profile"] = reference(fake.root, workload_path)
        cell.update(
            operation="forward",
            phase_id="ordinary_forward_session_completed_work_v1",
            backend_id=execution["backend_id"],
            requested_execution=execution,
            timeout_seconds=10,
        )


def install_cpp_intent_fixture(
    fake: FakeRepository, monkeypatch: pytest.MonkeyPatch, receipt_path: str
) -> list[int]:
    """Use the existing synthetic public protocol executable, never a physical C++ engine."""
    root = fake.root
    source = capture_source_binding(root, "cpp_hip")
    (root / TEMPLATE).parent.mkdir(parents=True, exist_ok=True)
    _write_synthetic_launcher(root)
    image = root / Path(receipt_path).parent / "TEST_ONLY-native-image"
    program = (root / ENTRY).read_text()
    for field in ("spec_versions", "file_format_versions", "protocol_versions"):
        old = '{"synthetic_fixture":"TEST_ONLY_synthetic_v1"}' if field == "spec_versions" else "{}"
        program = program.replace(
            '"' + field + '":' + old,
            '"' + field + '":' + canonical_json_bytes(source[field]).decode(),
        )
    program = program.replace(
        '    if request["expected_outputs"] != declarations:',
        '    if request["verb"] == "init" and '
        'request["configuration"]["optimizer_configuration"] is None:\n'
        "        declarations = [row for row in declarations "
        'if row["name"] in {"initial_parameters", "initialization_record"}]\n'
        '    if request["expected_outputs"] != declarations:',
    )
    image.write_text(program)
    image.chmod(0o755)
    (root / TEMPLATE).unlink()
    plan = load_json(fake.plan, "TEST_ONLY intent plan")
    for value in require_array(plan["cells"], "cells"):
        cell = require_object(value, "cell")
        old_route = require_object(cell["route_binding"], "old route")
        environment = require_object(old_route["environment"], "environment")
        environment["FAKE_PUBLIC_PRODUCER"] = str(root / "build/TEST_ONLY-producer.json")
        intent = make_cpp_build_intent(
            root, "cpp_hip", source, registered_build_commands(root, "cpp_hip")
        )
        cell["route_binding"] = {
            "build_intent": intent,
            "argv": [str(image)],
            "environment": environment,
            "runtime_inputs": [],
            "qualification": None,
            "gpu_device_path": "/sys/TEST_ONLY-device",
        }
    fake.plan.write_bytes(canonical_json_bytes(plan))

    def retain_rebuilt_image(root: Path) -> None:
        image.write_text(program + f"\n# TEST_ONLY rebuilt image {len(builds)}\n")
        _retain_fake_cpp_producer(root, source, image, receipt_path)

    builds = install_fake_route_build(monkeypatch, receipt_path, rebuilt=retain_rebuilt_image)
    # The executable is Python and no GPU is queried; this isolates the physical sysfs boundary.
    monkeypatch.setattr(measurement_routes, "validate_gpu_path", lambda *_args, **_kwargs: None)
    return builds


def _retain_fake_cpp_producer(
    root: Path, source: JsonObject, image: Path, receipt_path: str
) -> None:
    """Synthetic producer payload of the genuine public shape; never an acceptance receipt."""
    files: list[JsonValue] = [
        {"path": str(path), "sha256": sha256_bytes(path.read_bytes())}
        for path in (root / receipt_path, image)
    ]
    producer: JsonObject = {
        "implementation": {
            "projection_id": "cpp",
            "family_id": "cpp_hip",
            "engine_id": "cpp_hip",
            "registered": True,
        },
        "source": {"commit": None, "tree": source["source_tree"], "roots": ["src/cpp/hip"]},
        "toolchain": [{"name": "TEST_ONLY", "version": "synthetic"}],
        "dependency_locks": {"files": [], "absence_reason": "TEST_ONLY no lock"},
        "build_artifacts": {
            "files": sorted(
                files,
                key=lambda row: require_string(require_object(row, "artifact")["path"], "path"),
            ),
            "absence_reason": None,
        },
    }
    (root / "build/TEST_ONLY-producer.json").write_bytes(canonical_json_bytes(producer))
