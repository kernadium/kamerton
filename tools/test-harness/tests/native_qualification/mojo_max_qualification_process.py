"""Mojo-owned ordinary case1b capture with externally selected registration.

Only authenticated initial parameters, logical input and effective target enter
the shipping process. Cache-backward consumes that process's actual cache/report.
The shared canonical judge owns every numerical result. Development remains
unregistered; a registered capture requires its actual source-bound producer,
not relabelled historical evidence or an accepted-route claim.
"""

from __future__ import annotations

import dataclasses
import os
from pathlib import Path
from typing import Literal

from kamerton_benchmark.jsonio import (
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    descriptor_identity,
    parse_json_bytes,
    read_regular_file,
    require_array,
    require_object,
    require_string,
)
from kamerton_benchmark.ordinary.ordinary_requests import ordinary_request
from kamerton_smoke.process import controlled_environment, run_direct_child
from native_graph_qualification_comparison import (
    case_members,
    judge_graph_phase,
    native_forward_name,
    records,
    select_forward,
    selected_sources,
)
from native_graph_qualification_transport import (
    OBSERVATION_SCOPE,
    GraphCapture,
    ProducerBinding,
    authenticate_report,
    load_graph_capture,
    report_producer,
    request_inputs,
    require,
    retain_file,
    retained,
    tensor_declaration,
)

# Existing development resource grant: native TERM at 180s, KILL five seconds later.
CHILD_TIMEOUT_MILLISECONDS = 185_000
MAXIMUM_STREAM_BYTES = 8 * 1024 * 1024
Phase = Literal["forward", "backward"]


@dataclasses.dataclass(frozen=True, slots=True)
class MojoCase1bSelection:
    """External case/source/executable authority, never derived from output claims."""

    source_root: Path
    fixture_root: Path
    manifest: JsonObject
    execution: JsonObject
    executable: Path
    binding: ProducerBinding
    registered: bool = False


def _phase_directory(directory: Path, ordinal: int, phase: Phase) -> Path:
    require(ordinal in (1, 2), "only the two approved own-route runs may execute")
    require(phase in ("forward", "backward"), "case phase differs")
    return directory / f"run{ordinal}" / phase


def _authenticate_producer(report: JsonObject, selection: MojoCase1bSelection) -> JsonObject:
    producer = report_producer(report)
    source = require_object(producer["source"], "Mojo source")
    files = require_array(
        require_object(producer["build_artifacts"], "Mojo executable files")["files"],
        "Mojo executable files",
    )
    require(len(files) == 1, "Mojo producer executable closure differs")
    executable = require_object(files[0], "Mojo executable")
    commit = source["commit"]
    if commit is not None:
        commit = require_string(commit, "Mojo source commit")
    observed_binding = ProducerBinding(
        commit=commit,
        tree=require_string(source["tree"], "Mojo source tree"),
        executable_sha256=require_string(executable["sha256"], "Mojo executable digest"),
    )
    require(observed_binding == selection.binding, "Mojo producer build binding differs")
    require(type(selection.registered) is bool, "selected registration is not a boolean")
    require(
        producer["implementation"]
        == {
            "engine_id": "mojo" if selection.registered else None,
            "family_id": "mojo",
            "projection_id": "mojo",
            "registered": selection.registered,
        },
        "Mojo producer differs from the externally selected registration",
    )
    return producer


def prepare_phase(
    directory: Path, selection: MojoCase1bSelection, ordinal: int, phase: Phase
) -> JsonObject:
    """Build one ordinary request; backward uses only the actual authenticated cache."""
    configuration, sources = selected_sources(
        selection.source_root, selection.fixture_root, selection.manifest, selection.execution
    )
    outputs: tuple[str, ...] = ("output", "loss", "activation_cache")
    verb = "forward"
    if phase == "backward":
        forward = _phase_directory(directory, ordinal, "forward")
        request = parse_json_bytes(
            read_regular_file(forward / "request.json"), "Mojo forward request"
        )
        _authenticate_producer(authenticate_report(forward, request), selection)
        sources = {
            "parameters": sources["parameters"],
            "target": sources["target"],
            "activation_cache": read_regular_file(forward / "outputs/activation_cache"),
            "activation_cache_report": read_regular_file(forward / "outputs/report.json"),
        }
        outputs = ("backward_output", "gradient_snapshot")
        verb = "backward-from-cache"
    phase_directory = _phase_directory(directory, ordinal, phase)
    phase_directory.mkdir(parents=True)
    # NativeArtifactWriter requires a pre-existing, nonsymlink publication root.
    (phase_directory / "outputs").mkdir()
    return ordinary_request(
        f"mojo-case1b-{phase}-{ordinal}",
        verb,
        selection.execution,
        configuration,
        (
            request_inputs(phase_directory, sources),
            [tensor_declaration(name) for name in outputs],
        ),
    )


def invoke_phase(
    directory: Path, selection: MojoCase1bSelection, ordinal: int, phase: Phase
) -> JsonObject:
    """One bounded native invocation; original terminal evidence survives any refusal."""
    require(selection.executable.name == "kamerton-engine-mojo", "Mojo executable name differs")
    descriptor = os.open(
        selection.executable, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW | os.O_NONBLOCK
    )
    try:
        require(
            descriptor_identity(descriptor)[1] == selection.binding.executable_sha256,
            "Mojo executable changed",
        )
    finally:
        os.close(descriptor)
    request = prepare_phase(directory, selection, ordinal, phase)
    phase_directory = _phase_directory(directory, ordinal, phase)
    retain_file(phase_directory, "request.json", canonical_json_bytes(request))
    task_environment = {
        "HIP_VISIBLE_DEVICES": "0",
        "KAMERTON_SOURCE_TREE": selection.binding.tree,
    }
    if selection.binding.commit is not None:
        task_environment["KAMERTON_SOURCE_COMMIT"] = selection.binding.commit
    argv = (
        "/usr/bin/timeout",
        "-s",
        "TERM",
        "-k",
        "5s",
        "180s",
        "/usr/bin/env",
        *(name + "=" + value for name, value in task_environment.items()),
        str(selection.executable),
        str(request["verb"]),
        "--request",
        "request.json",
        "--report",
        "outputs/report.json",
    )
    result = run_direct_child(
        argv, phase_directory, CHILD_TIMEOUT_MILLISECONDS, MAXIMUM_STREAM_BYTES
    )
    retain_file(phase_directory, "stdout", result.stdout.retained)
    retain_file(phase_directory, "stderr", result.stderr.retained)
    diagnostic = dataclasses.asdict(result)
    for name in ("stdout", "stderr"):
        diagnostic[name].pop("retained")
    diagnostic.update(
        argv=list(argv),
        environment=controlled_environment(argv) | task_environment,
        publishable=False,
    )
    retain_file(phase_directory, "process.json", canonical_json_bytes(diagnostic))
    require(
        result.exit_code == 0 and not result.timed_out and result.launch_error is None,
        "ordinary Mojo child failed; original process.json/streams retained",
    )
    require(
        result.output_complete and not result.stdout.truncated and not result.stderr.truncated,
        "SMOKE_OUTPUT_COMPLETE: complete per-product evidence is required",
    )
    require(not result.stdout.retained, "ordinary Mojo stdout is not empty")
    report = authenticate_report(phase_directory, request)
    _authenticate_producer(report, selection)
    return report


def _observed_runs(
    directory: Path, selection: MojoCase1bSelection
) -> tuple[JsonObject, list[dict[str, bytes]]]:
    """Authenticate both actual phase producers before exposing persisted stores."""
    own_runs: list[dict[str, bytes]] = []
    selected_phases: tuple[Phase, ...] = ("forward", "backward")
    producer = None
    for ordinal in (1, 2):
        run: dict[str, bytes] = {}
        for phase in selected_phases:
            phase_directory = _phase_directory(directory, ordinal, phase)
            request = parse_json_bytes(
                read_regular_file(phase_directory / "request.json"), "Mojo phase request"
            )
            observed_producer = _authenticate_producer(
                authenticate_report(phase_directory, request), selection
            )
            require(producer is None or producer == observed_producer, "own-phase producer differs")
            producer = observed_producer
        forward = _phase_directory(directory, ordinal, "forward")
        backward = _phase_directory(directory, ordinal, "backward")
        run["activation_cache"] = read_regular_file(forward / "outputs/activation_cache")
        run["backward"] = read_regular_file(backward / "outputs/backward_output")
        run["gradients"] = read_regular_file(backward / "outputs/gradient_snapshot")
        own_runs.append(run)
    require(own_runs[0] == own_runs[1], "actual own-route native stores are not repeatable")
    require(producer is not None, "Mojo producer is absent")
    assert producer is not None
    return producer, own_runs


def retain_registered_capture(directory: Path, selection: MojoCase1bSelection) -> GraphCapture:
    """Use the shared capture contract only for an actual selected registered build."""
    require(selection.registered, "development evidence cannot become a registered capture")
    producer, own_runs = _observed_runs(directory, selection)
    rows: list[JsonValue] = []
    for ordinal, run in enumerate(own_runs, start=1):
        rows.append(
            {
                name: retain_file(directory, f"captured/run{ordinal}/{name}", payload)
                for name, payload in run.items()
            }
        )
    index: JsonObject = {
        "capture_kind": "graph",
        "case_manifest": selection.manifest,
        "execution": selection.execution,
        "observation_scope": OBSERVATION_SCOPE,
        "phase_id": "phase01",
        "producer": producer,
        "runs": rows,
    }
    reference = retain_file(directory, "capture.json", canonical_json_bytes(index))
    return load_graph_capture(
        directory,
        expected_index_sha256=require_string(reference["sha256"], "capture digest"),
        expected_binding=selection.binding,
        expected_execution=selection.execution,
    )


def judge_runs(directory: Path, selection: MojoCase1bSelection) -> JsonObject:
    """Judge actual stores twice without claiming acceptance or full qualification."""
    members = case_members(selection.fixture_root, selection.manifest)
    producer, own_runs = _observed_runs(directory, selection)
    phases: list[JsonValue] = []
    selected_phases: tuple[Phase, ...] = ("forward", "backward")
    for phase in selected_phases:
        expected = records(retained(selection.fixture_root, members["phase01_expected_" + phase]))
        judgments: list[JsonValue] = []
        for run in own_runs:
            observed = (
                select_forward(
                    expected, records(run["activation_cache"]), forward_name=native_forward_name
                )
                if phase == "forward"
                else records(run["backward"]) + records(run["gradients"])
            )
            judgments.append(
                [
                    dataclasses.asdict(item)
                    for item in judge_graph_phase(
                        selection.source_root,
                        selection.fixture_root,
                        selection.manifest,
                        phase,
                        observed,
                    )
                ]
            )
        phases.append({"phase": phase, "runs": judgments})
    result: JsonObject = {
        "case_manifest": selection.manifest,
        "execution": selection.execution,
        "source": {"commit": selection.binding.commit, "tree": selection.binding.tree},
        "producer": producer,
        "executable_sha256": selection.binding.executable_sha256,
        "own_route_repeat": True,
        "qualification_complete": False,
        "scope": (
            "registered_actual_persisted_graph_roles_only"
            if selection.registered
            else "unregistered_development_actual_persisted_graph_roles_only"
        ),
        "phases": phases,
    }
    retain_file(directory, "development-judgments.json", canonical_json_bytes(result))
    return result
