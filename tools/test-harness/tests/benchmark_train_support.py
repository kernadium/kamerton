"""Explicitly fake ordinary init/train artifacts; never numerical authority."""

from __future__ import annotations

import hashlib
import os
import shutil
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

from benchmark_support import FakeRepository, create_fake_repository
from kamerton_benchmark.jsonio import (
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    descriptor_identity,
    load_json,
    parse_json_bytes,
    require_array,
    require_object,
)
from kamerton_benchmark.models import BenchmarkCell, load_plan
from kamerton_benchmark.ordinary.ordinary_requests import initialization_outputs, output_declaration
from kamerton_benchmark.runtime.registry import _resolve_executable
from kamerton_benchmark.storage.store import FileStore
from kamerton_benchmark.supervision.worker import WorkerClient
from kamerton_quality.coverage_core import coverage_gate
from kamerton_quality.coverage_dotnet import coverage_dotnet_build
from kamerton_quality.coverage_execution import coverage_execution
from ordinary_preparation_support import prepare_sample, prepare_training, tiny_profile_reference


@contextmanager
def coverage_built_runner(root: Path, cell: BenchmarkCell) -> Iterator[tuple[int, str]]:
    """Consume the existing current forced-Release receipt; never build or search outputs."""
    prebuild_sha, _digests, _production, _tests = coverage_gate.coverage_input(
        root, coverage_execution.default_coverage_paths(root), prebuild=True
    )
    coverage_dotnet_build.load_build_receipt(root, prebuild_sha)
    layout = load_json(root / "spec/dotnet-package-layout.json", "package layout")
    executable, _output_root, _sdk = _resolve_executable(root, layout, cell)
    descriptor = os.open(executable, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        # Receipt is build authority. This descriptor hash only guards the executed bytes.
        _byte_count, digest = descriptor_identity(descriptor)
        yield descriptor, digest
    finally:
        os.close(descriptor)


def create_training_repository(
    tmp_path: Path,
    *,
    engine_id: str = "dotnet_educational",
    source: str | None = None,
    cell_ids: tuple[str, ...] = ("cell-one",),
) -> FakeRepository:
    fake = create_fake_repository(tmp_path, cell_ids, engine_id=engine_id, source=source)
    add_training_fixture(fake)
    return fake


def add_training_fixture(fake: FakeRepository) -> None:
    """Install the same explicitly synthetic ordinary producer for live queue fixtures."""
    source_root = Path(__file__).resolve().parents[3]
    if not (fake.root / "benchmarks/profiles").exists():
        shutil.copytree(source_root / "benchmarks/profiles", fake.root / "benchmarks/profiles")
    plan = load_json(fake.plan, "fake plan")
    cells = [require_object(value, "cell") for value in require_array(plan["cells"], "cells")]
    engine_id = str(cells[0]["engine_id"])
    family = "Educational" if engine_id == "dotnet_educational" else "Optimized"
    executable = (
        fake.root
        / f"build/dotnet/bin/Kamerton.{family}.Runner/Release/net11.0"
        / f"kamerton-engine-{engine_id}"
    )
    source = executable.read_text(encoding="utf-8")
    ordinary_source = _ORDINARY_TEMPLATE.replace(
        "__INIT_OUTPUT_DECLARATIONS__", repr(initialization_outputs())
    ).replace(
        "__TRAIN_OUTPUT_DECLARATIONS__",
        repr(
            [
                output_declaration("next_" + role)
                for role in (
                    "parameters",
                    "optimizer_state_tensorpack",
                    "optimizer_state",
                    "neuron_reset_ledger",
                )
            ]
        ),
    )
    if ordinary_source not in source:
        prefix, tail = source.split('evidence_path = Path("outputs/capability.json")', 1)
        executable.write_text(
            prefix + ordinary_source + '\nevidence_path = Path("outputs/capability.json")' + tail,
            encoding="utf-8",
        )
    executable_rel = executable.relative_to(fake.root).as_posix()
    executable_bytes = executable.read_bytes()
    executable_sha = hashlib.sha256(executable_bytes).hexdigest()
    for cell in cells:
        route = require_object(cell["route_binding"], "route_binding")
        for output in require_array(route["build_outputs"], "build_outputs"):
            record = require_object(output, "build output")
            if record["path"] == executable_rel:
                record.update(byte_count=len(executable_bytes), sha256=executable_sha)
    fake.plan.write_bytes(canonical_json_bytes(plan))


def _first_short(root: Path) -> JsonObject:
    raw = load_json(root / "raw.json", "raw", canonical=True)
    if "train_session" in raw:
        intervals = require_array(
            require_object(raw["train_session"], "train_session")["intervals"], "intervals"
        )
        return require_object(require_object(intervals[0], "interval")["sample"], "sample")
    pair = require_object(require_array(raw["pairs"], "pairs")[0], "pair")
    return require_object(require_array(pair["A"], "short samples")[0], "short sample")


def _index(value: object) -> dict[str, JsonObject]:
    assert isinstance(value, list)
    return {
        str(require_object(item, "artifact")["name"]): require_object(item, "artifact")
        for item in value
    }


def raw_samples(raw: JsonObject) -> list[JsonValue]:
    samples = list(require_array(raw["warmup"], "warmup"))
    if "train_session" in raw:
        ts = require_object(raw["train_session"], "train_session")
        if isinstance(ts.get("calibration"), dict):
            samples.append(require_object(ts["calibration"], "cal")["sample"])
        if isinstance(ts.get("finish_reference"), dict):
            samples.append(require_object(ts["finish_reference"], "ref")["sample"])
        samples.extend(
            require_object(item, "iv")["sample"]
            for item in require_array(ts["intervals"], "intervals")
        )
    for value in require_array(raw["pairs"], "pairs"):
        pair = require_object(value, "pair")
        samples.extend(require_array(pair["A"], "A"))
        samples.extend(require_array(pair["B"], "B"))
    return samples


def _rebind_finish_report(directory: Path) -> None:
    trace_path = directory / "session-trace.json"
    report_path = directory / "outputs/report.json"
    index_path = directory / "session-exchanges.jsonl"
    received_path = directory / "session-received.bin"
    if not (trace_path.is_file() and report_path.is_file() and index_path.is_file()):
        return
    report_bytes = report_path.read_bytes()
    report_sha = hashlib.sha256(report_bytes).hexdigest()
    report_len = str(len(report_bytes))
    trace = load_json(trace_path, "trace", canonical=True)
    finish = require_object(require_array(trace["exchanges"], "exchanges")[-1], "FINISH")
    ack = require_object(finish["acknowledgement"], "FINISH acknowledgement")
    require_object(ack["report"], "FINISH report").update(byte_count=report_len, sha256=report_sha)
    trace_path.write_bytes(canonical_json_bytes(trace))
    lines = [line for line in index_path.read_bytes().splitlines() if line]
    last = require_object(parse_json_bytes(lines[-1], "last exchange"), "last exchange")
    last_ack = require_object(
        require_object(last["record"], "record")["acknowledgement"], "acknowledgement"
    )
    require_object(last_ack["report"], "FINISH report").update(
        byte_count=report_len, sha256=report_sha
    )
    body = canonical_json_bytes(last_ack)
    frame = len(body).to_bytes(4, "big") + body
    received_slice = require_object(last["received"], "received slice")
    offset = int(str(received_slice["offset"]))
    received_path.write_bytes(received_path.read_bytes()[:offset] + frame)
    received_slice.update(byte_count=len(frame), sha256=hashlib.sha256(frame).hexdigest())
    lines[-1] = canonical_json_bytes(last)
    index_path.write_bytes(b"".join(line + b"\n" for line in lines))


def _rebind_manifest(root: Path) -> None:
    raw_path = root / "raw.json"
    raw = load_json(raw_path, "raw", canonical=True)
    for value in raw_samples(raw):
        sample = require_object(value, "sample")
        directory = root / "samples" / str(sample["sample_id"])
        _rebind_finish_report(directory)
        response = load_json(directory / "worker-response.json", "response", canonical=True)
        for item in require_array(response.get("completion_files", []), "completion files"):
            record = require_object(item, "consumed file")
            target = directory / str(record["path"])
            if target.is_file():
                payload = target.read_bytes()
                record.update(byte_count=len(payload), sha256=hashlib.sha256(payload).hexdigest())
        (directory / "worker-response.json").write_bytes(canonical_json_bytes(response))
        if "session_trace" in sample:
            trace_ref = require_object(sample["session_trace"], "session_trace")
            trace_bytes = (root / str(trace_ref["path"])).read_bytes()
            trace_ref.update(
                byte_count=len(trace_bytes), sha256=hashlib.sha256(trace_bytes).hexdigest()
            )
        for item in require_array(sample["artifact_files"], "sample files"):
            record = require_object(item, "file")
            target = root / str(record["path"])
            if target.is_file():
                payload = target.read_bytes()
                record.update(byte_count=len(payload), sha256=hashlib.sha256(payload).hexdigest())
    raw_path.write_bytes(canonical_json_bytes(raw))
    manifest_path = root / "manifest.json"
    manifest = load_json(manifest_path, "manifest", canonical=True)
    for value in require_array(manifest["files"], "files"):
        record = require_object(value, "file")
        payload = (root / str(record["path"])).read_bytes()
        record.update(byte_count=len(payload), sha256=hashlib.sha256(payload).hexdigest())
    manifest_path.write_bytes(canonical_json_bytes(manifest))


def _run_bound_untimed_smoke(
    root: Path,
    plan_path: Path,
    state: Path,
    executable: tuple[int, str],
    *,
    plan_root: Path | None = None,
) -> Path:
    executable_fd, executable_sha256 = executable
    cell = load_plan(root if plan_root is None else plan_root, plan_path).cells[0]
    store = FileStore(state)
    bundle = store.create_directory(Path("untimed-smoke"))
    try:
        with WorkerClient(
            executable_fd, executable_sha256, bundle, measure=False, engine_id=cell.engine_id
        ) as worker:
            training = prepare_training(
                root,
                store,
                bundle,
                replace(cell, training_profile=tiny_profile_reference(root)),
                worker,
            )
            responses: list[JsonValue] = []
            for arm in ("A", "B"):
                directory = store.create_directory(Path("untimed-smoke") / arm / "outputs").parent
                prepare_sample(
                    store,
                    bundle,
                    directory,
                    cell,
                    ("request-" + hashlib.sha256(arm.encode()).hexdigest(), arm),
                )
                response = worker.execute(arm, cell.timeout_seconds, "train")
                store.create_once_json(directory / "worker-response.json", response)
                responses.append(response)
            receipt: JsonObject = {
                "schema": "kamerton.benchmark-untimed-smoke/v1",
                "untimed": True,
                "duration_ns": None,
                "invocation_count": 3,
                "conformance_state": "no_evidence",
                "measurement_claim": "none",
                "requested_execution": cell.requested_execution,
                "training": training,
            }
            store.create_once_json(bundle / "smoke-receipt.json", receipt)
    finally:
        store.close()
    return state / "untimed-smoke"


_ORDINARY_TEMPLATE = """
if request["verb"] in ("init", "train"):
    declarations = (__INIT_OUTPUT_DECLARATIONS__ if request["verb"] == "init"
                    else __TRAIN_OUTPUT_DECLARATIONS__)
    if request["expected_outputs"] != declarations:
        print("TEST_ONLY_FAKE: ordinary output declaration/order differs", file=sys.stderr)
        sys.exit(2)
    def content(reference):
        return {key: value for key, value in reference.items() if key != "path"}
    outputs = []
    for declaration in request["expected_outputs"]:
        payload = encode({"TEST_ONLY_FAKE": declaration["name"]})
        Path(declaration["path"]).write_bytes(payload)
        outputs.append(dict(declaration, byte_count=str(len(payload)),
                            sha256=hashlib.sha256(payload).hexdigest()))
    inputs = {value["name"]: value for value in request["inputs"]}
    pair_count = sum(
        1 for name in inputs if name.endswith("_input") and name.startswith("step_")
    )
    if "train_sequence_control" in inputs:
        ctrl_path = Path(inputs["train_sequence_control"]["path"])
        count = json.loads(ctrl_path.read_bytes())["step_count"]
        final_ord = (count - 1) % pair_count
        steps = [{
            "step_ordinal": f"{final_ord:08d}",
            "input_artifact_identity": content(inputs[f"step_{final_ord:08d}_input"]),
            "target_artifact_identity": content(inputs[f"step_{final_ord:08d}_target"]),
            "loss": 0.125,
            "incoming_parameter_generation_id": f"{count - 1:064x}",
            "outgoing_parameter_generation_id": f"{count:064x}",
        }]
    else:
        count = pair_count
        steps = [{
            "step_ordinal": f"{ordinal:08d}",
            "input_artifact_identity": content(inputs[f"step_{ordinal:08d}_input"]),
            "target_artifact_identity": content(inputs[f"step_{ordinal:08d}_target"]),
            "loss": 0.125,
            "incoming_parameter_generation_id": f"{ordinal:064x}",
            "outgoing_parameter_generation_id": f"{ordinal + 1:064x}",
        } for ordinal in range(count)]
    roles = ("parameters", "optimizer_state_tensorpack", "optimizer_state", "neuron_reset_ledger")
    evidence = None
    if request["verb"] == "train":
        final = {value["name"]: value for value in outputs}
        before = {role: content(inputs[role]) for role in roles}
        after = {role: content(final["next_" + role]) for role in roles}
        before.update(parameter_generation_id="0" * 64, update_count="0")
        after.update(parameter_generation_id=f"{count:064x}", update_count=str(count))
        evidence = {"before": before, "after": after,
                    "freeze_selection_artifact_identity": content(inputs["freeze_selection"])}
    report = {
        "capabilities": None,
        "contract_id": request["contract_id"], "error": None, "exit_code": 0,
        "inputs": request["inputs"], "outputs": outputs,
        "provenance": {"snapshots": [], "train_steps": steps, "selftest": None,
                       "update_evidence": evidence, "source_state_configuration_sha256": None},
        "refusal": None, "request_id": request["request_id"],
        "request_sha256": hashlib.sha256(request_bytes).hexdigest(),
        "requested_execution": request["requested_execution"],
        "resolved_execution": request["requested_execution"],
        "status": "success", "verb": request["verb"],
    }
    report_path.write_bytes(encode(report))
    sys.exit(0)
"""
