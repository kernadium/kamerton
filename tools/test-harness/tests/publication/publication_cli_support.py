"""Deterministic real-bundle fixture helpers for publication CLI tests."""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path

import pytest
from benchmark_adaptive_worker_support import run_queued_job, stub_build
from benchmark_measurement_support import (
    create_measurement_repository,
    healthy_boundary,
    synthetic_fitness,
)
from benchmark_support import FakeRepository, command_environment, run_git
from benchmark_train_support import create_training_repository
from cyclic_train_session_support import fake_cyclic_engine_source
from kamerton_benchmark.jsonio import (
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    load_json,
    require_array,
    require_object,
    sha256_bytes,
)
from kamerton_benchmark.machine import measurement_fitness
from kamerton_benchmark.measurement import measurement_routes
from kamerton_benchmark.measurement.measurement_report import derive_measurement_report
from kamerton_benchmark.models import load_plan
from kamerton_benchmark.repeatability.assessment import (
    assess_point,
    execution_fingerprint,
    invocation_bounds,
    observed_invocation,
)
from kamerton_benchmark.results.verify import verify_result_bundle
from kamerton_benchmark.runtime.git_runner import open_git_runner
from kamerton_benchmark.storage.store import FileStore
from kamerton_benchmark.train_session.parameters import TrainTimeBudget
from kamerton_benchmark.train_session.policy import check_finish_growth, train_point_outcome
from kamerton_benchmark.train_session.session import verify_train_session_trace

_ROOT = Path(__file__).resolve().parents[4]


@dataclass(frozen=True)
class _BundleContext:
    bundle: Path
    binding: JsonObject
    parameters: JsonObject
    per_step_ns: int
    updates: dict[str, bytes]


def _update_artifact_record(sample: JsonObject, rel_path: str, payload: bytes) -> None:
    for artifact in require_array(sample["artifact_files"], "artifact files"):
        item = require_object(artifact, "artifact")
        if item["path"] == rel_path:
            item["byte_count"] = len(payload)
            item["sha256"] = sha256_bytes(payload)


def _sync_exchange_index(
    ctx: _BundleContext, sample: JsonObject, sample_id: str, exchanges: list[JsonObject]
) -> None:
    index_rel = f"samples/{sample_id}/session-exchanges.jsonl"
    index_path = ctx.bundle / index_rel
    lines = index_path.read_bytes().splitlines()
    assert len(lines) == len(exchanges)
    rewritten: list[bytes] = []
    for raw_line, ex in zip(lines, exchanges, strict=True):
        entry = require_object(json.loads(raw_line.decode("utf-8")), "exchange index row")
        entry["record"] = {key: value for key, value in ex.items() if key != "ordinary_completion"}
        rewritten.append(canonical_json_bytes(entry))
    index_bytes = b"\n".join(rewritten) + b"\n"
    index_path.write_bytes(index_bytes)
    ctx.updates[index_rel] = index_bytes
    _update_artifact_record(sample, index_rel, index_bytes)


def _rewrite_scored_worker_response(
    ctx: _BundleContext, sample: JsonObject, sample_id: str, duration_ns: JsonValue
) -> None:
    sample_dir = ctx.bundle / "samples" / sample_id
    resp_rel = f"samples/{sample_id}/worker-response.json"
    resp_path = ctx.bundle / resp_rel
    resp_doc = load_json(resp_path, "worker response", canonical=True)
    resp_doc["duration_ns"] = duration_ns
    resp_bytes = canonical_json_bytes(resp_doc)
    resp_path.write_bytes(resp_bytes)
    ctx.updates[resp_rel] = resp_bytes
    _update_artifact_record(sample, resp_rel, resp_bytes)
    state_rel = f"samples/{sample_id}/state-record.json"
    state_path = ctx.bundle / state_rel
    step_count: int | None = None
    if state_path.is_file():
        state_doc = load_json(state_path, "state record", canonical=True)
        step_count = int(str(state_doc["step_count"]))
        state_doc["worker_response"] = resp_doc
        state_bytes = canonical_json_bytes(state_doc)
        state_path.write_bytes(state_bytes)
        ctx.updates[state_rel] = state_bytes
        _update_artifact_record(sample, state_rel, state_bytes)
    inv_rel = f"samples/{sample_id}/invocation-observation.json"
    inv_path = ctx.bundle / inv_rel
    if inv_path.is_file():
        inv_doc = load_json(inv_path, "observed invocation", canonical=True)
        start, end = invocation_bounds(inv_doc)
        new_inv = observed_invocation(start, end, resp_doc)
        inv_bytes = canonical_json_bytes(new_inv)
        inv_path.write_bytes(inv_bytes)
        ctx.updates[inv_rel] = inv_bytes
        _update_artifact_record(sample, inv_rel, inv_bytes)
        if step_count is not None and "repeatability_fingerprint" in sample:
            request = load_json(sample_dir / "request.json", "bound request", canonical=True)
            completion = load_json(sample_dir / "outputs/report.json", "completion", canonical=True)
            sample["repeatability_fingerprint"] = execution_fingerprint(
                ctx.binding, request, completion, step_count, new_inv
            )


def _sync_prior_scored_context(
    ctx: _BundleContext,
    sample: JsonObject,
    sample_id: str,
    trace: JsonObject,
    prior_scored_run_ns: int,
) -> None:
    require_object(trace["context"], "trace context")["prior_scored_run_ns"] = prior_scored_run_ns
    if "session_context" in sample and isinstance(sample["session_context"], dict):
        sample["session_context"]["prior_scored_run_ns"] = prior_scored_run_ns
    request_rel = f"samples/{sample_id}/request.json"
    request_path = ctx.bundle / request_rel
    if request_path.is_file():
        req_doc = load_json(request_path, "bound request", canonical=True)
        req_context = req_doc.get("session_context")
        if isinstance(req_context, dict):
            req_context["prior_scored_run_ns"] = prior_scored_run_ns
            req_bytes = canonical_json_bytes(req_doc)
            request_path.write_bytes(req_bytes)
            ctx.updates[request_rel] = req_bytes
            _update_artifact_record(sample, request_rel, req_bytes)


def stabilized_run_duration_ns(stage: str, exchange: JsonObject, per_step_ns: int) -> int:
    """Keep recorded calibration RUN durations; normalize scored and reference work."""
    if stage == "calibration":
        return int(str(exchange["duration_ns"]))
    ack = require_object(exchange["acknowledgement"], "ack")
    return per_step_ns * int(str(ack["completed_work"]))


def _stabilize_session_trace(
    ctx: _BundleContext, obs: JsonObject, *, prior_scored_run_ns: int = 0
) -> JsonObject:
    """Keep recorded calibration timing; remove synthetic jitter from scored traces."""
    sample = require_object(obs["sample"], "sample")
    stage = str(require_object(obs["position"], "position")["stage"])
    sample_id = str(sample["sample_id"])
    trace_rel = f"samples/{sample_id}/session-trace.json"
    trace_path = ctx.bundle / trace_rel
    trace = load_json(trace_path, "session trace", canonical=True)
    if stage == "score":
        _sync_prior_scored_context(ctx, sample, sample_id, trace, prior_scored_run_ns)
    exchanges = [
        require_object(item, "exchange") for item in require_array(trace["exchanges"], "ex")
    ]
    completed_runs = [
        ex
        for ex in exchanges
        if require_object(ex["acknowledgement"], "ack")["kind"] == "completed"
    ]
    cursor = int(str(require_object(exchanges[1]["wall_observation"], "wall")["completed_ns"]))
    run_idx = 0
    for ex in exchanges[2:]:
        ack = require_object(ex["acknowledgement"], "ack")
        kind = str(ack["kind"])
        if kind == "completed":
            dur = stabilized_run_duration_ns(stage, ex, ctx.per_step_ns)
            run_idx += 1
        elif kind == "finished":
            dur = 100_000
        else:
            continue
        cursor += 10_000
        ex["duration_ns"] = dur
        wall = require_object(ex["wall_observation"], "wall")
        wall["started_ns"] = cursor
        wall["completed_ns"] = cursor + dur
        wall["duration_ns"] = dur
        cursor += dur
    assert run_idx == len(completed_runs)
    trace_bytes = canonical_json_bytes(trace)
    trace_path.write_bytes(trace_bytes)
    ctx.updates[trace_rel] = trace_bytes
    _update_artifact_record(sample, trace_rel, trace_bytes)
    _sync_exchange_index(ctx, sample, sample_id, exchanges)
    replayed, _ = verify_train_session_trace(
        ctx.bundle / "samples" / sample_id, trace, ctx.parameters
    )
    sample["session_time_budget"] = replayed
    sample["finish_duration_ns"] = replayed["finish_duration_ns"]
    if stage == "score":
        sample["duration_ns"] = replayed["measured_duration_ns"]
        _rewrite_scored_worker_response(ctx, sample, sample_id, replayed["measured_duration_ns"])
    return replayed


def _stabilize_observation_fitness(
    ctx: _BundleContext, obs: JsonObject, healthy_env: JsonObject
) -> None:
    """Make one observation's host boundaries and utilization environment deterministic."""
    for side in ("before", "after"):
        boundary = healthy_boundary()
        boundary["lock"] = require_object(obs[side], side)["lock"]
        obs[side] = boundary
    sample = require_object(obs["sample"], "sample")
    require_object(sample["environment_diagnostics"], "env").update(healthy_env)
    util_ref = require_object(sample["utilization"], "utilization")
    util_path = str(util_ref["path"])
    util_doc = load_json(ctx.bundle / util_path, "utilization", canonical=True)
    require_object(util_doc["environment_diagnostics"], "util env").update(healthy_env)
    util_bytes = canonical_json_bytes(util_doc)
    (ctx.bundle / util_path).write_bytes(util_bytes)
    util_ref["byte_count"] = len(util_bytes)
    util_ref["sha256"] = sha256_bytes(util_bytes)
    _update_artifact_record(sample, util_path, util_bytes)
    ctx.updates[util_path] = util_bytes


def _write_manifest_and_cost(
    bundle: Path, raw_bytes: bytes, report_bytes: bytes, updates: dict[str, bytes]
) -> None:
    manifest = load_json(bundle / "manifest.json", "manifest", canonical=True)
    updates.update({"raw.json": raw_bytes, "report.json": report_bytes})
    for entry in require_array(manifest["files"], "manifest files"):
        row = require_object(entry, "manifest entry")
        name = str(row["path"])
        if name in updates:
            row["byte_count"] = len(updates[name])
            row["sha256"] = sha256_bytes(updates[name])
    (bundle / "manifest.json").write_bytes(canonical_json_bytes(manifest))
    cost = bundle.with_name(bundle.name + ".cost.json")
    if cost.is_file():
        cost_doc = load_json(cost, "point cost", canonical=True)
        cost_binding = require_object(cost_doc["binding"], "cost binding")
        cost_binding["raw_sha256"] = sha256_bytes(raw_bytes)
        cost_binding["report_sha256"] = sha256_bytes(report_bytes)
        cost.write_bytes(canonical_json_bytes(cost_doc))


def stabilize_bundle_fitness_for_host(bundle: Path, repo_root: Path) -> None:
    """Keep all real planted secrets and session data while making host fitness deterministic."""
    raw = load_json(bundle / "raw.json", "raw", canonical=True)
    binding = require_object(raw["binding"], "binding")
    parameters = require_object(raw["measurement_parameters"], "parameters")
    budget = TrainTimeBudget.from_parameters(parameters)
    healthy_env: JsonObject = {
        "poll_count": 1,
        "mains_online_throughout": True,
        "profile_values": ["performance"],
        "profile_assessable": True,
    }
    train = require_object(raw["train_session"], "train_session")
    frozen = require_object(train["frozen"], "frozen")
    measured_n = int(str(frozen["N"]))
    per_step_ns = max(
        budget.round_target_ns, (budget.target_duration_ns + measured_n - 1) // measured_n
    )
    observations: list[JsonObject] = [
        require_object(train[key], key)
        for key in ("calibration", "finish_reference")
        if isinstance(train.get(key), dict)
    ]
    observations.extend(
        require_object(item, "interval") for item in require_array(train["intervals"], "intervals")
    )
    ctx = _BundleContext(bundle, binding, parameters, per_step_ns, {})
    scored_records: list[JsonObject] = []
    prior_scored_ns = 0
    for obs in observations:
        _stabilize_observation_fitness(ctx, obs, healthy_env)
        stage = str(require_object(obs["position"], "position")["stage"])
        replayed = _stabilize_session_trace(
            ctx, obs, prior_scored_run_ns=prior_scored_ns if stage == "score" else 0
        )
        if stage == "score":
            scored_records.append(replayed)
            prior_scored_ns += sum(
                int(str(item))
                for item in require_array(replayed["measured_intervals_ns"], "measured intervals")
            )
    raw_ref = train.get("finish_reference")
    finish_ref = require_object(raw_ref, "finish_reference") if isinstance(raw_ref, dict) else None
    finish_growth = check_finish_growth(frozen, finish_ref, scored_records)
    train["finish_growth_check"] = finish_growth
    train["outcome"] = train_point_outcome(
        train,
        finish_growth,
        require_object(train["repeatability_observation"], "repeatability"),
        budget.interval_count,
    )
    raw["warmup_stability_observed"] = train["outcome"] == "scored"
    raw_bytes = canonical_json_bytes(raw)
    (bundle / "raw.json").write_bytes(raw_bytes)
    finished_path = bundle / "state-point-finished.json"
    if finished_path.is_file():
        finished_doc = load_json(finished_path, "point disposition", canonical=True)
        finished_doc["matching_reruns"] = assess_point(raw)
        finished_bytes = canonical_json_bytes(finished_doc)
        finished_path.write_bytes(finished_bytes)
        ctx.updates["state-point-finished.json"] = finished_bytes
    report = derive_measurement_report(raw, policy_root=repo_root)
    report_bytes = canonical_json_bytes(report)
    (bundle / "report.json").write_bytes(report_bytes)
    _write_manifest_and_cost(bundle, raw_bytes, report_bytes, ctx.updates)
    verify_result_bundle(bundle)


def _create_delayed_measurement_repository(workspace: Path, step_delay_s: float) -> FakeRepository:
    base_fake = create_training_repository(workspace)
    host_path = (
        base_fake.root
        / "build/dotnet/bin/Kamerton.Educational.Runner/Release/net11.0"
        / "kamerton-engine-dotnet_educational"
    )
    host_path.write_text(
        fake_cyclic_engine_source(host_path.read_text(encoding="utf-8"), step_delay_s=step_delay_s),
        encoding="utf-8",
    )
    host_path.chmod(0o755)
    return create_measurement_repository(workspace, fake=base_fake)


def build_real_bundle_with_planted_secrets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    step_delay_s: float = 0.001,
) -> tuple[Path, Path, tuple[str, ...], str, str]:
    """Run one real queued measurement job carrying planted host, user, serial, and path strings."""
    planted_folder = "home-alice-workstation-SN998877"
    planted_host = "alice-secret-host.local"
    planted_user = "alice-secret-user"
    planted_serial = "SN-9988776655"
    workspace = tmp_path / planted_folder
    workspace.mkdir()
    fake = _create_delayed_measurement_repository(workspace, step_delay_s)
    (fake.root / "VERSION").write_text("0.1.0\n", encoding="ascii")
    shutil.copytree(_ROOT / "benchmarks", fake.root / "benchmarks", dirs_exist_ok=True)
    shutil.copy2(
        _ROOT / "spec/python-package-layout.json", fake.root / "spec/python-package-layout.json"
    )
    registered_plan = load_json(
        _ROOT / "benchmarks/plans/dotnet-educational-forward-session.json",
        "registered dotnet educational plan",
    )
    plan = load_json(fake.plan, "fake plan")
    plan["plan_id"] = "dotnet-educational-training-network_2_batch16384_adamw32"
    cell = require_object(require_array(plan["cells"], "cells")[0], "cell")
    cell["requested_execution"] = require_object(
        registered_plan["requested_execution"], "registered execution"
    )
    binding = require_object(cell["route_binding"], "route binding")
    env: JsonObject = {
        **command_environment(fake, block_second=False),
        "HOSTNAME": planted_host,
        "USER": planted_user,
        "DEVICE_SERIAL": planted_serial,
    }
    env["PYTHONPATH"] = str(require_object(binding["environment"], "env")["PYTHONPATH"])
    binding["environment"] = env
    fake.plan.write_bytes(canonical_json_bytes(plan))
    run_git(fake.root, "add", ".")
    run_git(fake.root, "commit", "--quiet", "-m", "align synthetic plan to active roster")
    runner = open_git_runner(fake.root)
    commit = runner.execute("rev-parse", "HEAD").decode("ascii").strip()
    root_tree = runner.execute("rev-parse", "HEAD^{tree}").decode("ascii").strip()
    monkeypatch.setattr(measurement_routes, "_registered_build", stub_build)
    monkeypatch.setattr(measurement_fitness, "observe_fitness", synthetic_fitness)
    store = FileStore(fake.root / "build/benchmark")
    try:
        store.add_job(
            load_plan(fake.root, fake.plan),
            expected_revision=0,
            client_request_id="export-cli-add",
        )
        run_reply = run_queued_job(fake.root, store)
        bundle = (
            fake.root
            / "build/benchmark"
            / str(require_array(run_reply["result_bundles"], "bundles")[0])
        )
    finally:
        store.close()
    stabilize_bundle_fitness_for_host(bundle, fake.root)
    return (
        fake.root,
        bundle,
        (planted_folder, planted_host, planted_user, planted_serial),
        commit,
        root_tree,
    )
