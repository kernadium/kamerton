"""Supervised fake ordinary_forward_session_completed_work_v1 repository and bundle fixtures."""

from __future__ import annotations

import base64
import hashlib
import shutil
import struct
from contextlib import closing
from pathlib import Path
from typing import NamedTuple

import pytest
from benchmark_adaptive_worker_support import run_queued_job, stub_build
from benchmark_fake_engine import _capabilities, _evidence, _residency_rows, render_fake_engine
from benchmark_measurement_support import (
    create_measurement_repository,
    reference,
    synthetic_fitness,
)
from benchmark_source_support import committed_synthetic_source_identity
from benchmark_support import FakeRepository, file_digest, run_git
from benchmark_train_support import create_training_repository
from kamerton_benchmark.forward_session.parameters import SESSION_BASIS
from kamerton_benchmark.jsonio import (
    JsonObject,
    canonical_json_bytes,
    load_json,
    require_array,
    require_object,
    sha256_bytes,
)
from kamerton_benchmark.machine import measurement_cpu, measurement_fitness
from kamerton_benchmark.measurement import measurement_routes
from kamerton_benchmark.models import load_plan
from kamerton_benchmark.runtime import runtime_identity
from kamerton_benchmark.storage.store import FileStore
from kamerton_benchmark.time_budget.measurement_selection import forward_session_parameters
from kamerton_canonical.tensorpack import (
    TensorDType,
    TensorPackResourceBudget,
    TensorRecord,
    encode_tensor_records,
    tensorpack_extent,
)
from meas_policy_test_support import (
    FAST_FORWARD_TIME_BUDGET,
    STANDARD_FORWARD_TIME_BUDGET,
    STANDARD_SAMPLING,
    install_synthetic_meas_policy,
)
from supervision.test_benchmark_processor_use import producer_windows

_FAST_FORWARD_TIME_BUDGET: JsonObject = dict(FAST_FORWARD_TIME_BUDGET)


def _pack_fp32_2x2(name: str, values: tuple[float, float, float, float]) -> bytes:
    payload = struct.pack("<4f", *values)
    file_bytes, count, payload_bytes = tensorpack_extent(((name, 4, (2, 2)),))
    budget = TensorPackResourceBudget(
        maximum_file_byte_count=file_bytes,
        maximum_tensor_count=count,
        maximum_total_payload_byte_count=payload_bytes,
    )
    return encode_tensor_records(
        (TensorRecord(name=name, dtype=TensorDType.FP32, shape=(2, 2), payload=payload),), budget
    )


def _pack_bf16_2x2(name: str, bits: tuple[int, int, int, int]) -> bytes:
    payload = struct.pack("<4H", *bits)
    file_bytes, count, payload_bytes = tensorpack_extent(((name, 2, (2, 2)),))
    budget = TensorPackResourceBudget(
        maximum_file_byte_count=file_bytes,
        maximum_tensor_count=count,
        maximum_total_payload_byte_count=payload_bytes,
    )
    return encode_tensor_records(
        (TensorRecord(name=name, dtype=TensorDType.BF16, shape=(2, 2), payload=payload),), budget
    )


_FORWARD_HANDLER_TEMPLATE = """
if request["verb"] in ("init", "forward"):
    import base64
    out_bytes = base64.b64decode("__OUTPUT_B64__")
    param_bytes = base64.b64decode("__PARAM_B64__")
    outputs = []
    for declaration in request["expected_outputs"]:
        if declaration["name"] == "output":
            payload = out_bytes
        elif declaration["media_type"] == "application/vnd.kamerton.tensorpack.v1":
            payload = param_bytes
        else:
            payload = encode({"TEST_ONLY_FAKE": declaration["name"]})
        Path(declaration["path"]).write_bytes(payload)
        outputs.append(
            dict(
                declaration,
                byte_count=str(len(payload)),
                sha256=hashlib.sha256(payload).hexdigest(),
            )
        )
    report = {
        "capabilities": None,
        "contract_id": request["contract_id"],
        "error": None,
        "exit_code": 0,
        "inputs": request["inputs"],
        "outputs": outputs,
        "provenance": {
            "snapshots": [],
            "train_steps": [],
            "selftest": None,
            "update_evidence": None,
            "source_state_configuration_sha256": None,
        },
        "refusal": None,
        "request_id": request["request_id"],
        "request_sha256": hashlib.sha256(request_bytes).hexdigest(),
        "requested_execution": request["requested_execution"],
        "resolved_execution": request["requested_execution"],
        "status": "success",
        "verb": request["verb"],
    }
    report_path.write_bytes(encode(report))
    sys.exit(0)
"""

_FORWARD_SESSION_TEMPLATE = """
if "--session" in sys.argv:
    import base64
    from kamerton_benchmark.ordinary.ordinary_session import (
        FrameReader,
        decode_body,
        encode_frame,
        received_open_request,
    )
    out_bytes = base64.b64decode("__OUTPUT_B64__")
    src = json.loads(Path("source-binding.json").read_bytes())
    in_fd, out_fd = os.dup(0), os.dup(1)
    os.dup2(2, 1)
    reader = FrameReader()
    pending = []

    def receive():
        while not pending:
            chunk = os.read(in_fd, 65536)
            if not chunk:
                raise SystemExit(2)
            pending.extend(reader.feed(chunk))
        return pending.pop(0)

    def reply(body):
        os.write(out_fd, encode_frame(encode(body)))

    opening, req_bytes = received_open_request(receive())
    req = opening["request"]
    req_sha = hashlib.sha256(req_bytes).hexdigest()
    sid = opening["session_id"]
    completed = 0
    reply(
        {
            "kind": "ready",
            "sequence": 0,
            "session_id": sid,
            "initial_request_sha256": req_sha,
            "source_binding": src,
            "session_work_limit": opening["session_work_limit"],
        }
    )
    run_sleeps = __PASS_SLEEPS__
    run_index = 0
    while True:
        cmd = decode_body(receive())
        kind = cmd["kind"]
        seq = cmd["sequence"]
        if kind == "empty":
            reply({"kind": "empty", "sequence": seq, "session_id": sid})
        elif kind == "run":
            if run_sleeps:
                delay = run_sleeps[min(run_index, len(run_sleeps) - 1)]
                run_index += 1
                time.sleep(delay)
            else:
                time.sleep(0.001 * cmd["work_count"])
            completed += cmd["work_count"]
            reply(
                {
                    "kind": "completed",
                    "sequence": seq,
                    "session_id": sid,
                    "completed_work": cmd["work_count"],
                    "completed_total_work": completed,
                }
            )
        elif kind == "finish":
            outputs = []
            for decl in req["expected_outputs"]:
                Path(decl["path"]).write_bytes(out_bytes)
                outputs.append(
                    dict(
                        decl,
                        byte_count=str(len(out_bytes)),
                        sha256=hashlib.sha256(out_bytes).hexdigest(),
                    )
                )
            report_doc = {
                "capabilities": None,
                "contract_id": req["contract_id"],
                "error": None,
                "exit_code": 0,
                "inputs": req["inputs"],
                "outputs": outputs,
                "provenance": {
                    "snapshots": [],
                    "train_steps": [],
                    "selftest": None,
                    "update_evidence": None,
                    "source_state_configuration_sha256": None,
                },
                "refusal": None,
                "request_id": req["request_id"],
                "request_sha256": req_sha,
                "requested_execution": req["requested_execution"],
                "resolved_execution": req["requested_execution"],
                "status": "success",
                "verb": "forward",
            }
            payload = encode(report_doc)
            Path("outputs/report.json").write_bytes(payload)
            reply(
                {
                    "kind": "finished",
                    "sequence": seq,
                    "session_id": sid,
                    "completed_total_work": completed,
                    "report": {
                        "name": "report",
                        "contract_id": "kamerton:engine_protocol:1.0",
                        "media_type": "application/json",
                        "path": "outputs/report.json",
                        "byte_count": str(len(payload)),
                        "sha256": hashlib.sha256(payload).hexdigest(),
                    },
                }
            )
            sys.exit(0)
"""


def _fake_forward_engine_source(
    *, extra_comment: str = "", pass_sleeps_s: tuple[float, ...] | None = None
) -> str:
    producer = hashlib.sha256(b"fake-assembly\n").hexdigest()
    evidence = _evidence(producer)
    residency = _residency_rows()
    evidence["resident_forward_sequence"] = residency
    evidence_bytes = canonical_json_bytes(evidence)
    output_ref: JsonObject = {
        "byte_count": str(len(evidence_bytes)),
        "contract_id": "kamerton:engine_protocol:1.0",
        "media_type": "application/json",
        "name": "capability_evidence",
        "path": "outputs/capability.json",
        "sha256": hashlib.sha256(evidence_bytes).hexdigest(),
    }
    capabilities = _capabilities(evidence, output_ref, producer)
    capabilities["resident_forward_sequence"] = residency
    base = render_fake_engine(capabilities, evidence)
    output_b64 = base64.b64encode(
        _pack_bf16_2x2("output", (0x3FC0, 0x3FC0, 0x3FC0, 0x3FC0))
    ).decode("ascii")
    param_b64 = base64.b64encode(_pack_fp32_2x2("parameters", (0.5, 0.5, 0.5, 0.5))).decode("ascii")
    sleeps_literal = repr(list(pass_sleeps_s)) if pass_sleeps_s is not None else "[]"
    session_handler = _FORWARD_SESSION_TEMPLATE.replace("__OUTPUT_B64__", output_b64).replace(
        "__PASS_SLEEPS__", sleeps_literal
    )
    handler = _FORWARD_HANDLER_TEMPLATE.replace("__OUTPUT_B64__", output_b64).replace(
        "__PARAM_B64__", param_b64
    )
    session_anchor = 'request_path = Path(sys.argv[sys.argv.index("--request") + 1])'
    with_session = base.replace(session_anchor, session_handler + "\n" + session_anchor, 1)
    prefix, tail = with_session.split('evidence_path = Path("outputs/capability.json")', 1)
    return (
        prefix
        + handler
        + '\nevidence_path = Path("outputs/capability.json")'
        + tail
        + extra_comment
    )


class ForwardTimingFixture(NamedTuple):
    """Optional synthetic timing overrides for fake forward-session repositories."""

    budget_overrides: JsonObject | None = None
    pass_sleeps_s: tuple[float, ...] | None = None


def _rewrite_forward_plan(
    fake: FakeRepository,
    *,
    engine_id: str,
    use_installed_meas: bool,
    changed: bool,
    timing: ForwardTimingFixture | None = None,
) -> None:
    policy_path = fake.root / "spec/decisions/MEAS-001.json"
    base_budget = (
        dict(STANDARD_FORWARD_TIME_BUDGET)
        if use_installed_meas
        else dict(_FAST_FORWARD_TIME_BUDGET)
    )
    if timing is not None and timing.budget_overrides:
        base_budget.update(timing.budget_overrides)
    normative, _ = install_synthetic_meas_policy(
        fake.root,
        forward_sampling=STANDARD_SAMPLING,
        forward_budget=base_budget,
    )
    plan = load_json(fake.plan, "fake plan")
    require_object(plan["decision_digests"], "digests")["MEAS-001"] = file_digest(policy_path)
    parameters = forward_session_parameters(
        normative,
        inference_cycle_length=4,
        change={"kind": "plan", "description": "TEST_ONLY fast forward session budget"},
    )
    require_object(parameters["fitness"], "fitness")["power_profile"] = "performance"
    parameters["lock_identity"] = str(fake.root / "build/machine.lock")
    plan["measurement_parameters"] = parameters
    cell = require_object(require_array(plan["cells"], "cells")[0], "cell")
    cell.update(operation="forward", phase_id=SESSION_BASIS)
    execution = require_object(cell["requested_execution"], "execution")
    config_id = (
        "dotnet_optimized_cpu_simd_bf16"
        if engine_id == "dotnet_optimized"
        else "dotnet_educational_cpu_scalar_bf16"
    )
    execution.update(configuration_id=config_id, compute_dtype="bf16", storage_dtype="bf16")
    profile_path = fake.root / str(require_object(cell["training_profile"], "profile")["path"])
    profile = load_json(profile_path, "fake profile")
    profile["optimizer_configuration"] = None
    cycle: list[JsonObject] = []
    for index in range(4):
        step: JsonObject = {}
        for role in ("input", "target"):
            leaf = profile_path.parent / f"fwd-{role}-{index}.tpk"
            val = (index + 1) / 4.0
            leaf.write_bytes(_pack_fp32_2x2(role, (val, val, val, val)))
            step[role] = reference(fake.root, leaf.relative_to(fake.root).as_posix())
        cycle.append(step)
    profile["steps"] = [cycle[index % 4] for index in range(4096)]
    profile_path.write_bytes(canonical_json_bytes(profile))
    cell["training_profile"] = reference(fake.root, profile_path.relative_to(fake.root).as_posix())
    route = require_object(cell["route_binding"], "route")
    executable = Path(str(require_array(route["argv"], "argv")[0]))
    suffix = "\n# TEST_ONLY changed forward engine\n" if changed else ""
    executable.write_text(
        _fake_forward_engine_source(
            extra_comment=suffix,
            pass_sleeps_s=None if timing is None else timing.pass_sleeps_s,
        ),
        encoding="utf-8",
    )
    executable.chmod(0o755)
    outputs = require_array(route["build_outputs"], "build_outputs")
    for idx, value in enumerate(outputs):
        row = require_object(value, "output")
        if fake.root / str(row["path"]) == executable:
            outputs[idx] = reference(fake.root, str(row["path"]))
    fake.plan.write_bytes(canonical_json_bytes(plan))


def forward_session_repository(
    tmp_path: Path,
    *,
    changed: bool = False,
    engine_id: str = "dotnet_educational",
    use_installed_meas: bool = False,
    timing: ForwardTimingFixture | None = None,
) -> FakeRepository:
    """Create a supervised fake ordinary_forward_session_completed_work_v1 repository."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    base = create_training_repository(tmp_path, engine_id=engine_id)
    fake = create_measurement_repository(tmp_path, fake=base)
    _rewrite_forward_plan(
        fake,
        engine_id=engine_id,
        use_installed_meas=use_installed_meas,
        changed=changed,
        timing=timing,
    )
    run_git(fake.root, "add", ".")
    run_git(fake.root, "commit", "--quiet", "-m", "TEST_ONLY fake forward session setup")
    return fake


def restore_forward_preparation(store: FileStore, source_bundle: Path, bundle: Path) -> None:
    """Restore disposed initial-state files for a fake forward-session preparation bundle."""
    source = source_bundle / "preparation"
    shutil.copytree(source, bundle / "preparation")
    report = load_json(source / "outputs/report.json", "initial report", canonical=True)
    param_bytes = _pack_fp32_2x2("parameters", (0.5, 0.5, 0.5, 0.5))
    for value in require_array(report["outputs"], "outputs"):
        output = require_object(value, "output")
        payload = (
            param_bytes
            if output["media_type"] == "application/vnd.kamerton.tensorpack.v1"
            else canonical_json_bytes({"TEST_ONLY_FAKE": output["name"]})
        )
        assert sha256_bytes(payload) == output["sha256"], "fake initial-state bytes changed"
        store.create_once_bytes(bundle / "preparation" / str(output["path"]), payload)


@pytest.fixture(scope="module")
def measured_bundle(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Real fast forward-session bundle supplying authentic custody and report identities."""
    fake = forward_session_repository(tmp_path_factory.mktemp("schema-forward-bundle"))
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(runtime_identity, "source_identity", committed_synthetic_source_identity)
        patch.setattr(measurement_routes, "_registered_build", stub_build)
        patch.setattr(measurement_fitness, "observe_fitness", synthetic_fitness)
        patch.setattr(
            measurement_cpu, "_observe_window", lambda _proc_root: dict(producer_windows([1])[0])
        )
        with closing(FileStore(fake.root / "build/benchmark")) as store:
            store.add_job(
                load_plan(fake.root, fake.plan),
                expected_revision=0,
                client_request_id="schema-bundle-add",
            )
            result = run_queued_job(fake.root, store)
            return (
                fake.root
                / "build/benchmark"
                / str(require_array(result["result_bundles"], "bundles")[0])
            )
