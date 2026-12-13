"""Retained BF16 sources and TOL-001 canonical verdicts for the Triton qualification suite.

Run by the family's quality interpreter, which carries the test harness's dependencies; the
Triton runtime interpreter, which runs the device test, does not. Usage:
    calibrated_case1b_judge.py prepare REPOSITORY_ROOT DIRECTORY
    calibrated_case1b_judge.py judge REPOSITORY_ROOT DIRECTORY [largest-logit-halved]
    calibrated_case1b_judge.py prepare-scenario REPOSITORY_ROOT DIRECTORY ROSTER_ID
    calibrated_case1b_judge.py judge-scenario REPOSITORY_ROOT DIRECTORY ROSTER_ID
    calibrated_case1b_judge.py verify-golden-transport REPOSITORY_ROOT DIRECTORY ROSTER_ID
    calibrated_case1b_judge.py verify-phase-tables REPOSITORY_ROOT
    calibrated_case1b_judge.py verify-planted-negatives REPOSITORY_ROOT
"""

import dataclasses
import json
import sys
from pathlib import Path

import numpy as np
from kamerton_canonical.diagnostics.tolerance_numeric import (
    ComparisonNoEvidence,
    NumericComparisonDiagnostic,
)
from kamerton_canonical.diagnostics.tolerance_resolution import NoEvidence
from kamerton_canonical.runner.current_answers.placement import answer_directory
from kamerton_canonical.runner.optimizer_composition.optimizer_stored_comparison import (
    stored_optimizer_members,
)
from kamerton_canonical.tensorpack import TensorRecord, encode_tensorpack
from kamerton_python_test_support.graph_qualification import (
    SIX_SCENARIO_GRAPH_CASES,
    SIX_SCENARIO_OPTIMIZER_CASES,
    GraphPhaseJudgments,
    OptimizerPhaseJudgments,
    ScenarioPhaseContext,
    ScenarioPhaseJudgments,
    ScenarioPhaseRef,
    assert_graph_phase_roles,
    assert_optimizer_phase_roles,
    assert_planted_wrong_graph_rejected,
    assert_planted_wrong_optimizer_rejected,
    assert_six_scenario_phase_tables_complete,
    judge_scenario_graph_phase,
    judge_scenario_optimizer_phase,
    load_scenario_case_bundle,
    retain_scenario_judgments,
)
from native_graph_qualification_comparison import (
    judge_graph_stores,
    records,
    selected_case1b_manifest,
    selected_sources,
)

# The Triton BF16 GPU route on which the device test runs every retained scenario.
_ROUTE = {
    "engine_id": "python_triton",
    "backend_id": "gpu_triton",
    "provider_id": "project_owned_triton",
    "configuration_id": "graph_forward_test",
    "target_id": "gpu",
    "device_id": "hip_gpu0",
    "master_dtype": "fp32",
    "compute_dtype": "bf16",
    "accumulation_dtype": "fp32",
    "storage_dtype": "bf16",
    "materialization_permission": "forbid",
}
_LOGITS_STORE = "activation_cache.output_projection"
_BACKWARD_OUTPUT_ROLES = frozenset({"loss", "input_gradient"})


def triton_forward_name(name: str) -> str:
    """Map retained canonical forward role names across all six scenarios to Triton cache keys."""
    if name in ("logits", "prediction"):
        return "activation_cache.output_projection"
    if name.endswith(".normalized"):
        return (
            "activation_cache." + name.removesuffix(".normalized") + ".normalized_residual_stream"
        )
    return "activation_cache." + name


def _prepare(root: Path, directory: Path) -> None:
    fixture_root = answer_directory(root, "docs/evidence/goldens/v1")
    document, sources = selected_sources(
        root, fixture_root, selected_case1b_manifest(fixture_root, source_root=root), {**_ROUTE}
    )
    (directory / "configuration.json").write_text(json.dumps(document))
    for name, payload in sources.items():
        (directory / f"{name}.tensorpack").write_bytes(payload)


def _largest_logit_halved(record: TensorRecord) -> TensorRecord:
    if record.name != _LOGITS_STORE:
        return record
    words = np.frombuffer(record.payload, dtype="<u2").copy()
    values = (words.astype(np.uint32) << 16).view(np.float32)
    largest = int(np.argmax(np.abs(values)))
    values[largest] /= 2
    words[largest] = int(values[largest : largest + 1].view(np.uint32)[0] >> 16)
    return dataclasses.replace(record, payload=words.tobytes())


def _judge(root: Path, directory: Path, halved: bool) -> None:
    forward = records((directory / "activation_cache.tensorpack").read_bytes())
    if halved:
        forward = tuple(_largest_logit_halved(record) for record in forward)
    backward = records((directory / "backward_output.tensorpack").read_bytes()) + records(
        (directory / "gradient_snapshot.tensorpack").read_bytes()
    )
    evidence = directory / ("evidence-halved" if halved else "evidence")
    judgments = judge_graph_stores(
        root,
        evidence,
        forward,
        backward,
        forward_name=triton_forward_name,
    )
    verdicts = {
        f"{phase}:{row.stored_name}": (
            row.result.reason_id if isinstance(row.result, NoEvidence) else row.result.passed
        )
        for phase, rows in judgments.items()
        for row in rows
    }
    print(json.dumps(verdicts, sort_keys=True))


def _expected_phase_ids(roster_id: str, cases: tuple[object, ...]) -> frozenset[str]:
    phase_ids: set[str] = set()
    for entry in cases:
        values = getattr(entry, "values", ())
        if values and isinstance(values[0], ScenarioPhaseRef) and values[0].roster_id == roster_id:
            phase_ids.add(values[0].phase_id)
    return frozenset(phase_ids)


def _write_phase_sources(phase_dir: Path, context: ScenarioPhaseContext) -> dict[str, object]:
    phase_dir.mkdir(parents=True, exist_ok=True)
    (phase_dir / "starting_parameters.tensorpack").write_bytes(context.starting_parameters_bytes())
    has_optimizer = context.has_optimizer_phase()
    if has_optimizer:
        for file_name, role_suffix in (
            ("starting_optimizer_state.json", "starting_optimizer_state"),
            ("starting_optimizer_state.tensorpack", "starting_optimizer_state_tensorpack"),
            ("starting_neuron_reset_ledger.json", "starting_neuron_reset_ledger"),
            ("expected_gradient_snapshot.tensorpack", "expected_gradient_snapshot"),
            ("freeze_selection.json", "freeze_selection"),
        ):
            (phase_dir / file_name).write_bytes(context.read(f"{context.phase_id}_{role_suffix}"))
    forward_roles = records(context.read(f"{context.phase_id}_expected_forward"))
    backward_roles = records(context.read(f"{context.phase_id}_expected_backward"))
    return {
        "phase_id": context.phase_id,
        "has_optimizer": has_optimizer,
        "expected_forward_cache_names": [triton_forward_name(item.name) for item in forward_roles],
        "expected_backward_roles": [item.name for item in backward_roles],
    }


def _prepare_scenario(root: Path, directory: Path, roster_id: str) -> None:
    bundle = load_scenario_case_bundle(root, roster_id)
    document = json.loads(bundle.configuration_bytes)
    document["execution_configuration"] = {**_ROUTE}
    (directory / "configuration.json").write_text(json.dumps(document))
    (directory / "input.tensorpack").write_bytes(bundle.input_bytes)
    (directory / "target.tensorpack").write_bytes(bundle.target_bytes)
    phases = [_write_phase_sources(directory / ctx.phase_id, ctx) for ctx in bundle.phases]
    manifest = json.dumps(phases, sort_keys=True)
    (directory / "phases.json").write_text(manifest)
    print(manifest)


def _summarize_graph(phase: GraphPhaseJudgments) -> dict[str, object]:
    judged = frozenset(row.stored_name for row in phase.judgments)
    passed = sum(
        1
        for row in phase.judgments
        if isinstance(row.result, NumericComparisonDiagnostic) and row.result.passed
    )
    gaps = sum(1 for row in phase.judgments if isinstance(row.result, NoEvidence))
    return {
        "total_roles": len(phase.judgments),
        "passed_roles": passed,
        "calibration_control_gaps": gaps,
        "expected_passed_roles": len(phase.expected_role_names - phase.expected_control_gap_names),
        "expected_control_gaps": len(phase.expected_control_gap_names),
        "role_key_set_exact": judged == phase.expected_role_names,
    }


def _summarize_optimizer(phase: OptimizerPhaseJudgments) -> dict[str, object]:
    rows = phase.comparison.comparisons
    judged = frozenset(name for name, _result in rows)
    passed = sum(
        1
        for _name, result in rows
        if isinstance(result, NumericComparisonDiagnostic) and result.passed
    )
    gaps = sum(
        1 for _name, result in rows if isinstance(result, (NoEvidence, ComparisonNoEvidence))
    )
    return {
        "total_roles": len(rows),
        "passed_roles": passed,
        "calibration_control_gaps": gaps,
        "expected_passed_roles": len(phase.expected_role_names - phase.expected_control_gap_names),
        "expected_control_gaps": len(phase.expected_control_gap_names),
        "exact_failure_count": len(phase.comparison.exact_failure_reason_ids),
        "role_key_set_exact": judged == phase.expected_role_names,
    }


def _judge_phase(
    phase_dir: Path,
    context: ScenarioPhaseContext,
) -> ScenarioPhaseJudgments:
    forward_records = records((phase_dir / "activation_cache.tensorpack").read_bytes())
    backward_records = records((phase_dir / "backward_output.tensorpack").read_bytes()) + records(
        (phase_dir / "gradient_snapshot.tensorpack").read_bytes()
    )
    forward = judge_scenario_graph_phase(
        context, "forward", forward_records, forward_name=triton_forward_name
    )
    backward = judge_scenario_graph_phase(context, "backward", backward_records)
    assert_graph_phase_roles(forward)
    assert_graph_phase_roles(backward)
    optimizer: OptimizerPhaseJudgments | None = None
    if context.has_optimizer_phase():
        optimizer = judge_scenario_optimizer_phase(
            context,
            {
                "parameters": (phase_dir / "next_parameters.tensorpack").read_bytes(),
                "descriptor": (phase_dir / "next_optimizer_state.json").read_bytes(),
                "state": (phase_dir / "next_optimizer_state.tensorpack").read_bytes(),
                "ledger": (phase_dir / "next_neuron_reset_ledger.json").read_bytes(),
            },
        )
        assert_optimizer_phase_roles(optimizer)
    return ScenarioPhaseJudgments(forward=forward, backward=backward, optimizer=optimizer)


def _judge_scenario(root: Path, directory: Path, roster_id: str) -> None:
    bundle = load_scenario_case_bundle(root, roster_id)
    expected_graph_phases = _expected_phase_ids(roster_id, SIX_SCENARIO_GRAPH_CASES)
    expected_optimizer_phases = _expected_phase_ids(roster_id, SIX_SCENARIO_OPTIMIZER_CASES)
    if expected_graph_phases != frozenset(ctx.phase_id for ctx in bundle.phases):
        raise AssertionError(f"graph phases for {roster_id} differ from scenario manifest")
    if expected_optimizer_phases != frozenset(
        ctx.phase_id for ctx in bundle.phases if ctx.has_optimizer_phase()
    ):
        raise AssertionError(f"optimizer phases for {roster_id} differ from scenario manifest")
    results: dict[str, ScenarioPhaseJudgments] = {}
    summary: dict[str, object] = {}
    for ctx in bundle.phases:
        judged = _judge_phase(directory / ctx.phase_id, ctx)
        results[ctx.phase_id] = judged
        summary[ctx.phase_id] = {
            "forward": _summarize_graph(judged.forward),
            "backward": _summarize_graph(judged.backward),
            "optimizer": (
                None if judged.optimizer is None else _summarize_optimizer(judged.optimizer)
            ),
        }
    retain_scenario_judgments(directory / "evidence", roster_id, results)
    print(json.dumps(summary, sort_keys=True))


def _verify_golden_transport(root: Path, directory: Path, roster_id: str) -> None:
    bundle = load_scenario_case_bundle(root, roster_id)
    for ctx in bundle.phases:
        phase_dir = directory / ctx.phase_id
        phase_dir.mkdir(parents=True, exist_ok=True)
        forward_golden = records(ctx.read(f"{ctx.phase_id}_expected_forward"))
        triton_cache = [
            dataclasses.replace(item, name=triton_forward_name(item.name))
            for item in forward_golden
        ]
        (phase_dir / "activation_cache.tensorpack").write_bytes(encode_tensorpack(triton_cache))
        backward_golden = records(ctx.read(f"{ctx.phase_id}_expected_backward"))
        backward_output = [item for item in backward_golden if item.name in _BACKWARD_OUTPUT_ROLES]
        gradient_snapshot = [
            item for item in backward_golden if item.name not in _BACKWARD_OUTPUT_ROLES
        ]
        (phase_dir / "backward_output.tensorpack").write_bytes(encode_tensorpack(backward_output))
        (phase_dir / "gradient_snapshot.tensorpack").write_bytes(
            encode_tensorpack(gradient_snapshot)
        )
        if ctx.has_optimizer_phase():
            expected = stored_optimizer_members(ctx.phase_id, ctx.read)
            (phase_dir / "next_parameters.tensorpack").write_bytes(expected["parameters"])
            (phase_dir / "next_optimizer_state.json").write_bytes(expected["descriptor"])
            (phase_dir / "next_optimizer_state.tensorpack").write_bytes(expected["state"])
            (phase_dir / "next_neuron_reset_ledger.json").write_bytes(expected["ledger"])
    _judge_scenario(root, directory, roster_id)


def _verify_phase_tables(root: Path) -> None:
    assert_six_scenario_phase_tables_complete(root)
    print(json.dumps({"phase_tables_closed": True}, sort_keys=True))


def _verify_planted_negatives(root: Path) -> None:
    assert_planted_wrong_graph_rejected(root)
    assert_planted_wrong_optimizer_rejected(root)
    print(json.dumps({"graph_rejected": True, "optimizer_rejected": True}, sort_keys=True))


def _dispatch(argv: list[str]) -> None:
    action = argv[0]
    root = Path(argv[1])
    if action == "prepare":
        _prepare(root, Path(argv[2]))
    elif action == "judge":
        _judge(root, Path(argv[2]), argv[3:] == ["largest-logit-halved"])
    elif action == "prepare-scenario":
        _prepare_scenario(root, Path(argv[2]), argv[3])
    elif action == "judge-scenario":
        _judge_scenario(root, Path(argv[2]), argv[3])
    elif action == "verify-golden-transport":
        _verify_golden_transport(root, Path(argv[2]), argv[3])
    elif action == "verify-phase-tables":
        _verify_phase_tables(root)
    elif action == "verify-planted-negatives":
        _verify_planted_negatives(root)
    else:
        raise ValueError(f"unsupported qualification judge action: {action}")


if __name__ == "__main__":
    _dispatch(sys.argv[1:])
