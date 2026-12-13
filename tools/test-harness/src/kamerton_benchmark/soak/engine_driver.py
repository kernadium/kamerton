"""Soak session driver reusing WorkerClient and OrdinarySessionClient supervision."""

from __future__ import annotations

import os
import shutil
from contextlib import closing, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

from kamerton_canonical.configuration import initialization_input_bytes

from ..forward_session.route_outputs import route_command_and_outputs
from ..forward_session.runtime_routes import runtime_environment, uses_runtime
from ..forward_session.workload_profile import (
    WorkloadProfile,
    load_workload_profile,
    training_optimizer_configuration,
)
from ..jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    descriptor_identity,
    load_json,
    require_array,
    require_integer,
    require_object,
    require_string,
    sha256_bytes,
)
from ..learning.artifacts import decode_loss_scalar
from ..learning.route_discovery import discover_registered_routes
from ..machine.exclusive_gpu import require_exclusive_gpu_access
from ..ordinary.ordinary_requests import (
    artifact_reference,
    configuration,
    initialization_outputs,
    ordinary_request,
    output_declaration,
)
from ..ordinary.ordinary_train import INITIAL_ROLES, PROTOCOL, TENSORPACK
from ..runtime.runtime_identity import source_identity
from ..runtime.source_binding import SOURCE_BINDING_ARTIFACT_PATH, source_projection
from ..storage.store import FileStore
from ..supervision.session_client import OrdinarySessionClient, SessionDeclaration
from ..supervision.session_io import MAXIMUM_STANDARD_COMMAND_TIMEOUT_SECONDS
from ..supervision.worker import LaunchBinding, WorkerClient
from ..time_budget.time_budget_core import (
    DEFAULT_ANSWER_WAIT_LIMIT_SECONDS,
    MAXIMUM_STEP_SAFETY_LIMIT_SECONDS,
)
from ..time_budget.train_sequence_inputs import (
    MAXIMUM_SESSION_TRAIN_STEPS,
    TRAIN_SEQUENCE_CONTROL_ROLE,
    train_sequence_control,
)
from ..time_budget.training_cycle_inputs import (
    TrainingCycleSpec,
    TrainingInputLimits,
    materialize_training_cycle_steps,
)
from .spec import SoakRouteSpec

DEFAULT_COMMAND_TIMEOUT_SECONDS = 300
_TENSORPACK_MEDIA = "application/vnd.kamerton.tensorpack.v1"
_JSON_MEDIA = "application/json"
_SOAK_CYCLE_BATCHES = 8
_SOAK_CYCLE_BYTE_BUDGET = 1 << 30
_LARGEST_DURATION_NS = (1 << 63) - 1
_TRAIN_OUTPUTS = tuple(role for role in INITIAL_ROLES if role != "initialization_record")


class RouteLaunch(NamedTuple):
    argv: tuple[str, ...]
    env: dict[str, str]
    requested_execution: JsonObject
    source_binding: JsonObject


@dataclass(frozen=True, slots=True)
class SoakDriverOptions:
    launch: RouteLaunch | None = None
    cycle_batches: int = _SOAK_CYCLE_BATCHES
    command_timeout_seconds: int = DEFAULT_COMMAND_TIMEOUT_SECONDS
    step_timeout_seconds: int = MAXIMUM_STEP_SAFETY_LIMIT_SECONDS
    answer_wait_limit_seconds: int = DEFAULT_ANSWER_WAIT_LIMIT_SECONDS


DEFAULT_SOAK_DRIVER_OPTIONS = SoakDriverOptions()


def resolve_route_launch(
    repo_root: Path,
    route: SoakRouteSpec,
    *,
    command_override: tuple[str, ...] | None = None,
) -> RouteLaunch:
    """Resolve existing launch argv, environment, execution, and source binding for a route."""
    root = repo_root.resolve(strict=True)
    key = (route.engine_id, route.backend_id, route.device)
    matches = [
        item
        for item in discover_registered_routes(root)
        if (item.engine_id, item.backend_id, item.device) == key
    ]
    if len(matches) != 1:
        raise ValueError(
            f"no unique registered route descriptor for "
            f"{route.engine_id}/{route.backend_id} on {route.device}"
        )
    execution = dict(matches[0].requested_execution)
    env = dict(os.environ)
    if command_override is not None:
        argv = tuple(command_override)
    else:
        argv = tuple(route_command_and_outputs(root, route.engine_id, execution)[0])
        if uses_runtime(route.engine_id):
            env = runtime_environment(root, execution, env)
    return RouteLaunch(argv, env, execution, source_identity(root, engine_id=route.engine_id))


def _load_soak_profile(repo_root: Path, route: SoakRouteSpec) -> tuple[JsonObject, WorkloadProfile]:
    net_slug = route.network_profile.replace("_", "-")
    profile_rel = Path(f"benchmarks/profiles/{net_slug}-batch{route.batch_size}.json")
    workload = load_workload_profile(repo_root, profile_rel)
    opt_slug = route.optimizer_variant.replace("_", "-")
    opt_template = load_json(
        repo_root / f"benchmarks/profiles/training-network-1-batch1-{opt_slug}.json",
        "optimizer recipe template",
    )
    opt_raw = require_object(opt_template["optimizer_configuration"], "optimizer configuration")
    optimizer = training_optimizer_configuration(repo_root, workload, opt_raw)
    raw = load_json(repo_root / profile_rel, "soak workload profile")
    profile_doc: JsonObject = {
        "model_configuration": raw["model_configuration"],
        "workload_configuration": raw["workload_configuration"],
        "optimizer_configuration": optimizer,
    }
    return profile_doc, workload


def _copy_single_link(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def _stage_tensorpack_input(
    work_dir: Path, ref: JsonObject, target_dir: Path, name: str
) -> JsonObject:
    _copy_single_link(work_dir / require_string(ref["path"], name), target_dir / "inputs" / name)
    return {
        "name": name,
        "path": f"inputs/{name}",
        "byte_count": str(ref["byte_count"]),
        "sha256": ref["sha256"],
        "contract_id": TENSORPACK,
        "media_type": _TENSORPACK_MEDIA,
    }


def _report_outputs_by_name(report: JsonObject) -> dict[str, JsonObject]:
    return {
        require_string(require_object(item, "output")["name"], "output name"): require_object(
            item, "output"
        )
        for item in require_array(report["outputs"], "outputs")
    }


def _open_worker(launch: RouteLaunch, work_dir: Path, engine_id: str) -> WorkerClient:
    executable = Path(launch.argv[0]).resolve(strict=True)
    argv = launch.argv
    if executable.stat().st_nlink != 1:
        staged = work_dir / "staged-executable"
        shutil.copy2(executable, staged)
        staged.chmod(0o755)
        executable = staged
        argv = (str(staged), *launch.argv[1:])
    env = dict(launch.env)
    package_root = os.fspath(Path(__file__).resolve().parents[2])
    parts = [part for part in env.get("PYTHONPATH", "").split(os.pathsep) if part]
    if package_root not in parts:
        env["PYTHONPATH"] = os.pathsep.join((package_root, *parts))
    descriptor = os.open(executable, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW)
    try:
        _size, digest = descriptor_identity(descriptor)
        worker = WorkerClient.for_route(
            descriptor,
            digest,
            work_dir,
            LaunchBinding(engine_id=engine_id, prefix=argv, environment=env),
        )
    finally:
        os.close(descriptor)
    worker.disable_utilization_for_qualification()
    worker.enable_measurement_state_records()
    return worker


class EngineSoakDriver:
    """Live soak driver wired onto the harness's existing WorkerClient and OrdinarySessionClient."""

    def __init__(
        self,
        repo_root: Path,
        route: SoakRouteSpec,
        work_dir: Path,
        *,
        options: SoakDriverOptions = DEFAULT_SOAK_DRIVER_OPTIONS,
    ) -> None:
        require_exclusive_gpu_access("standalone training soak driver")
        self._launch = options.launch or resolve_route_launch(repo_root, route)
        self._command_timeout_seconds = options.command_timeout_seconds
        self._step_timeout_seconds = options.step_timeout_seconds
        self._answer_wait_limit_seconds = options.answer_wait_limit_seconds
        self._work_dir = work_dir.resolve()
        self._work_dir.mkdir(parents=True, exist_ok=True)
        self._profile_doc, workload = _load_soak_profile(repo_root, route)
        self._cycle_pairs = self._materialize_cycle(workload, options.cycle_batches)
        self._worker: WorkerClient | None = _open_worker(
            self._launch, self._work_dir, route.engine_id
        )
        self._session: OrdinarySessionClient | None = None
        self._session_outputs: dict[str, JsonObject] | None = None
        try:
            self._init_dir, self._init_outputs = self._run_init(workload)
            self._session_dir = self._work_dir / "session"
            src_ref = self._stage_train(
                self._session_dir, "soak-live-train", MAXIMUM_SESSION_TRAIN_STEPS
            )
            self._session = self._open_train_session(
                "session", src_ref, MAXIMUM_SESSION_TRAIN_STEPS
            )
        except BaseException as initial_error:
            self.close(cause=initial_error)
            raise

    def _require_worker(self) -> WorkerClient:
        if self._worker is None:
            raise RuntimeError("soak worker is closed")
        return self._worker

    def _open_train_session(
        self, work_directory: str, source_ref: JsonObject, step_limit: int
    ) -> OrdinarySessionClient:
        return self._require_worker().ordinary_session(
            SessionDeclaration(
                work_directory=work_directory,
                operation="train",
                timeout_seconds=min(
                    self._command_timeout_seconds, MAXIMUM_STANDARD_COMMAND_TIMEOUT_SECONDS
                ),
                work_limit=step_limit,
                source_binding=source_projection(self._launch.source_binding),
                source_binding_reference=source_ref,
                positive_prefix=True,
                open_timeout_seconds=self._command_timeout_seconds,
                answer_wait_limit_seconds=self._answer_wait_limit_seconds,
            )
        )

    def _run_oneshot(self, subdir: str, verb: str) -> JsonObject:
        response = self._require_worker().execute(
            subdir, self._command_timeout_seconds, verb, measure=False
        )
        if response.get("status") != "succeeded":
            raise BenchmarkError(
                f"BENCH_SOAK_{verb.upper()}",
                f"engine {verb} failed (status={response.get('status')!r}, "
                f"exit={response.get('exit_code')!r})",
            )
        report = load_json(
            self._work_dir / subdir / "outputs/report.json", f"{verb} report", canonical=True
        )
        if report.get("status") != "success":
            raise RuntimeError(f"engine {verb} report status={report.get('status')!r}")
        return report

    def _materialize_cycle(self, workload: WorkloadProfile, batches: int) -> list[JsonObject]:
        cycle_dir = self._work_dir / "cycle"
        cycle_dir.mkdir(parents=True, exist_ok=True)
        defn = workload.definition
        if defn.input_stream_id is None or defn.target_stream_id is None:
            raise ValueError("workload profile lacks registered stream ids")
        with closing(FileStore(cycle_dir)) as store:
            result = materialize_training_cycle_steps(
                TrainingCycleSpec(
                    input_stream_id=defn.input_stream_id,
                    target_stream_id=defn.target_stream_id,
                    parameter_seed=defn.initialization_input.parameter_seed,
                    input_width=defn.graph_configuration.input_width,
                    output_width=defn.graph_configuration.output_width,
                    batch_size=workload.batch_size,
                    step_count=batches,
                    limits=TrainingInputLimits(_SOAK_CYCLE_BYTE_BUDGET, batches * 2),
                ),
                store,
                repository=self._work_dir,
                destination=cycle_dir,
                directory=store.root,
            )
        return [require_object(item, "cycle step") for item in result.steps[: result.batch_count]]

    def _run_init(self, workload: WorkloadProfile) -> tuple[Path, dict[str, JsonObject]]:
        init_dir = self._work_dir / "init"
        (init_dir / "outputs").mkdir(parents=True, exist_ok=True)
        seed = initialization_input_bytes(workload.definition.initialization_input.parameter_seed)
        (init_dir / "seed.json").write_bytes(seed)
        request = ordinary_request(
            "soak-init",
            "init",
            self._launch.requested_execution,
            configuration(self._profile_doc, self._launch.requested_execution, training=False),
            (
                [
                    artifact_reference(
                        "initialization_input", "seed.json", seed, PROTOCOL, _JSON_MEDIA
                    )
                ],
                initialization_outputs(),
            ),
        )
        (init_dir / "request.json").write_bytes(canonical_json_bytes(request))
        return init_dir, _report_outputs_by_name(self._run_oneshot("init", "init"))

    def _stage_train(self, target_dir: Path, request_id: str, step_limit: int) -> JsonObject:
        (target_dir / "inputs").mkdir(parents=True, exist_ok=True)
        (target_dir / "outputs").mkdir(parents=True, exist_ok=True)
        sb_bytes = canonical_json_bytes(source_projection(self._launch.source_binding))
        (target_dir / SOURCE_BINDING_ARTIFACT_PATH).write_bytes(sb_bytes)
        source_ref: JsonObject = {
            "path": SOURCE_BINDING_ARTIFACT_PATH,
            "byte_count": len(sb_bytes),
            "sha256": sha256_bytes(sb_bytes),
        }
        inputs: list[JsonValue] = []
        for role, init_role in INITIAL_ROLES.items():
            orig = self._init_outputs[init_role]
            _copy_single_link(
                self._init_dir / require_string(orig["path"], role), target_dir / "inputs" / role
            )
            inputs.append({**orig, "name": role, "path": f"inputs/{role}"})
        freeze = canonical_json_bytes({"frozen_cohort_ordinals": []})
        (target_dir / "inputs/freeze_selection").write_bytes(freeze)
        inputs.append(
            artifact_reference(
                "freeze_selection", "inputs/freeze_selection", freeze, PROTOCOL, _JSON_MEDIA
            )
        )
        ctrl = train_sequence_control(step_limit, cycle_length=len(self._cycle_pairs))
        (target_dir / "inputs" / TRAIN_SEQUENCE_CONTROL_ROLE).write_bytes(ctrl)
        inputs.append(
            artifact_reference(
                TRAIN_SEQUENCE_CONTROL_ROLE,
                f"inputs/{TRAIN_SEQUENCE_CONTROL_ROLE}",
                ctrl,
                PROTOCOL,
                _JSON_MEDIA,
            )
        )
        inputs.extend(
            _stage_tensorpack_input(
                self._work_dir,
                require_object(pair[role], role),
                target_dir,
                f"step_{ordinal:08d}_{role}",
            )
            for ordinal, pair in enumerate(self._cycle_pairs)
            for role in ("input", "target")
        )
        request = ordinary_request(
            request_id,
            "train",
            self._launch.requested_execution,
            configuration(self._profile_doc, self._launch.requested_execution, training=True),
            (inputs, [output_declaration(f"next_{role}") for role in _TRAIN_OUTPUTS]),
        )
        (target_dir / "request.json").write_bytes(canonical_json_bytes(request))
        return source_ref

    def _evaluate_fixed_batch_loss(
        self, eval_dir: Path, param_ref: JsonObject, param_src: Path
    ) -> float:
        (eval_dir / "inputs").mkdir(parents=True, exist_ok=True)
        (eval_dir / "outputs").mkdir(parents=True, exist_ok=True)
        _copy_single_link(param_src, eval_dir / "inputs/parameters")
        batch_zero = self._cycle_pairs[0]
        inputs: list[JsonValue] = [
            {**param_ref, "name": "parameters", "path": "inputs/parameters"},
            *(
                _stage_tensorpack_input(
                    self._work_dir, require_object(batch_zero[role], role), eval_dir, role
                )
                for role in ("input", "target")
            ),
        ]
        fwd_profile = {**self._profile_doc, "optimizer_configuration": None}
        request = ordinary_request(
            f"soak-loss-{eval_dir.name}",
            "forward",
            self._launch.requested_execution,
            configuration(fwd_profile, self._launch.requested_execution, training=True),
            (inputs, [output_declaration("output"), output_declaration("loss")]),
        )
        (eval_dir / "request.json").write_bytes(canonical_json_bytes(request))
        report = self._run_oneshot(eval_dir.name, "forward")
        loss_ref = _report_outputs_by_name(report)["loss"]
        return decode_loss_scalar(
            (eval_dir / require_string(loss_ref["path"], "loss")).read_bytes()
        )

    def pids(self) -> set[int]:
        if self._session is None or self._worker is None:
            return set()
        return self._worker.engine_pids()

    def run_step(self) -> int:
        if self._session is None:
            raise RuntimeError("soak session is not open")
        try:
            ack = self._session.run(
                1, timeout_seconds=self._step_timeout_seconds, allow_session_overrun=True
            )
        except BaseException:
            self._session = None
            raise
        return require_integer(ack["duration_ns"], 0, _LARGEST_DURATION_NS, "step duration")

    def finish(self) -> None:
        if self._session is None:
            raise RuntimeError("soak session is not open")
        session = self._session
        self._session = None
        session.finish(
            timeout_seconds=self._command_timeout_seconds,
            allow_session_overrun=True,
            slow_point_cleanup=False,
        )
        report = load_json(
            self._session_dir / "outputs/report.json", "train session report", canonical=True
        )
        self._session_outputs = _report_outputs_by_name(report)

    def replay_warmup_loss(self, warmup_steps: int) -> float | None:
        if warmup_steps < 1:
            return None
        replay_dir = self._work_dir / "warmup_replay"
        step_limit = max(warmup_steps, len(self._cycle_pairs))
        src_ref = self._stage_train(replay_dir, "soak-warmup-replay", step_limit)
        replay_timeout = (
            self._step_timeout_seconds
            if warmup_steps == 1
            else min(self._step_timeout_seconds, MAXIMUM_STANDARD_COMMAND_TIMEOUT_SECONDS)
        )
        with self._open_train_session("warmup_replay", src_ref, step_limit) as replay:
            replay.run(warmup_steps, timeout_seconds=replay_timeout, allow_session_overrun=True)
            replay.finish(
                timeout_seconds=self._command_timeout_seconds,
                allow_session_overrun=True,
                slow_point_cleanup=False,
            )
        report = load_json(
            replay_dir / "outputs/report.json", "warmup replay report", canonical=True
        )
        param_ref = _report_outputs_by_name(report)["next_parameters"]
        param_src = replay_dir / require_string(param_ref["path"], "next_parameters")
        return self._evaluate_fixed_batch_loss(self._work_dir / "warmup_loss", param_ref, param_src)

    def measure_end_loss(self) -> float | None:
        if self._session_outputs is None:
            return None
        param_ref = self._session_outputs["next_parameters"]
        param_src = self._session_dir / require_string(param_ref["path"], "next_parameters")
        return self._evaluate_fixed_batch_loss(self._work_dir / "end_loss", param_ref, param_src)

    def close(self, *, cause: BaseException | None = None) -> None:
        cleanup_error: BenchmarkError | None = None
        try:
            if self._session is not None:
                session = self._session
                self._session = None
                try:
                    session.close()
                except BenchmarkError as error:
                    cleanup_error = error
        finally:
            if self._worker is not None:
                worker = self._worker
                self._worker = None
                try:
                    worker.close()
                except BenchmarkError as error:
                    if cleanup_error is None or error.code == "BENCH_DESCENDANT_CLEANUP":
                        cleanup_error = error
        if cleanup_error is not None:
            if cause is not None and cleanup_error.code == "BENCH_DESCENDANT_CLEANUP":
                raise BenchmarkError(cleanup_error.code, str(cleanup_error)) from cause
            if cause is None or cleanup_error.code == "BENCH_DESCENDANT_CLEANUP":
                raise cleanup_error
        with suppress(OSError):
            (self._work_dir / "staged-executable").unlink()

    def __enter__(self) -> EngineSoakDriver:
        return self

    def __exit__(
        self,
        _exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        _exc_tb: object,
    ) -> None:
        self.close(cause=exc_val)
