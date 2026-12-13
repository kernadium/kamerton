"""Bind the existing finite declared cases to the first independent stored-graph witness.

This is witness composition, not a checker, golden generator or second evaluator.
All numerical outputs are this witness's own; no expected intermediate state is adopted.
"""

import argparse
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, cast

import rfc8785

from kamerton_canonical.runner.artifacts.content_store import ContentAddressedBundle
from witnesses.pytorch_lifecycle.pytorch_lifecycle_evidence import (
    _graph_record,
    _record,
    _state,
    _step,
    runtime_provenance,
    source_provenance,
)
from witnesses.pytorch_lifecycle.pytorch_lifecycle_reset import (
    LifecycleReset,
    ResetMaterial,
    reset_lifecycle_cohorts,
)
from witnesses.pytorch_lifecycle.pytorch_lifecycle_state import H_STORE_BOUNDARIES, STORED_PROFILE
from witnesses.pytorch_lifecycle.pytorch_lifecycle_suite_inputs import (
    DeclaredCaseInputs,
    InputAuthority,
    load_declared_case_inputs,
)
from witnesses.pytorch_lifecycle.pytorch_lifecycle_suite_reset import load_declared_reset_material
from witnesses.pytorch_lifecycle.pytorch_lifecycle_training import (
    TrainingWitnessStep,
    train_graph_step,
)
from witnesses.pytorch_lifecycle.pytorch_lifecycle_transport import (
    training_lifecycle_requires_reset,
)
from witnesses.pytorch_witnesses.pytorch_graph import (
    PyTorchGraphWitnessResult,
    TargetArray,
    evaluate_pytorch_graph_witness,
)
from witnesses.pytorch_witnesses.pytorch_suite import (
    WitnessCase,
    WitnessSuite,
    load_current_witness_suite,
)

_RESET_AFTER = 2


@dataclass(frozen=True, slots=True)
class DeclaredCaseEvaluation:
    inputs: DeclaredCaseInputs
    graph_only: PyTorchGraphWitnessResult | None
    steps: tuple[TrainingWitnessStep, ...]
    reset_material: ResetMaterial | None
    reset: LifecycleReset | None
    authorities: tuple[InputAuthority, ...]


def _require_graph_sites(case: WitnessCase, graph: PyTorchGraphWitnessResult) -> None:
    actual = set(graph.forward_stored).union(graph.backward_stored)
    if not set(case.manifest.comparison_sites).issubset(actual):
        raise ValueError("first witness omitted a declared finite stored graph role")


def evaluate_declared_case(suite: WitnessSuite, case: WitnessCase) -> DeclaredCaseEvaluation:
    """Evaluate exactly the declared graph/single/four-apply sequence with own next states."""
    inputs = load_declared_case_inputs(suite, case)
    state = inputs.initial_state
    context = inputs.context
    if context is None or state is None:
        if len(case.phases) != 1:
            raise ValueError("first witness graph-only case requires exactly one declared phase")
        batch = inputs.batch
        graph = evaluate_pytorch_graph_witness(
            case.configuration.model_configuration,
            batch.workload,
            {record.name: record.float32() for record in inputs.parameters},
            (batch.input_tensor.float32(), cast(TargetArray, batch.target.array())),
            leg=(batch.numeric_mode, "float64"),
        )
        _require_graph_sites(case, graph)
        return DeclaredCaseEvaluation(inputs, graph, (), None, None, inputs.authorities)
    material = None
    reset = None
    authorities = inputs.authorities
    if training_lifecycle_requires_reset(
        len(case.phases),
        message="first witness declared training length is not single/four apply",
    ):
        material, reset_authorities = load_declared_reset_material(suite, inputs)
        authorities = (*authorities, *reset_authorities)
    steps: list[TrainingWitnessStep] = []
    for index, frozen in enumerate(inputs.freezes):
        step = train_graph_step(context, state, inputs.batch, frozen)
        _require_graph_sites(case, step.graph)
        steps.append(step)
        state = step.apply.state
        if material is not None and index + 1 == _RESET_AFTER:
            reset = reset_lifecycle_cohorts(context, state, material)
            state = reset.state
    return DeclaredCaseEvaluation(inputs, None, tuple(steps), material, reset, authorities)


def _authority(bundle: ContentAddressedBundle, value: InputAuthority) -> dict[str, object]:
    is_carrier_only = value.role == "reset_slice_carrier_identity_only"
    if is_carrier_only:
        if value.payload:
            raise ValueError("first witness carrier identity must not retain undisclosed bytes")
        retained: dict[str, object] | None = None
    else:
        if not value.payload:
            raise ValueError("first witness declared input authority lacks retained bytes")
        retained = asdict(bundle.add_object(value.payload))
    return {
        "role": value.role,
        "path": value.path,
        "sha256": value.sha256,
        "retained_input": retained,
        "scope": (
            "carrier identity only; selected reset bytes are separately hash-checked"
            if is_carrier_only
            else "authenticated exact declared input bytes, not independent PRNG truth"
        ),
    }


def _reset(
    bundle: ContentAddressedBundle, value: DeclaredCaseEvaluation
) -> dict[str, object] | None:
    material, reset = value.reset_material, value.reset
    if material is None or reset is None:
        return None
    return {
        "material_identity": material.identity,
        "material_source_kind": material.source_kind,
        "authority_identity": material.authority_identity,
        "initialization_identity": material.initialization_identity,
        "seed_identity": material.seed_identity,
        "prng_semantics_id": material.prng_semantics_id,
        "action_identity": material.action_identity,
        "expected_material_identity": material.expected_material_identity,
        "slices": [
            {
                "block_number": str(selection.block_number),
                "intermediate_index": str(selection.intermediate_index),
                "generation": str(selection.neuron_reset_generation),
                "records": [_record(bundle, record) for record in selection.records],
            }
            for selection in material.slices
        ],
        "before_state_identity": reset.before_identity,
        "input_identity": reset.input_identity,
        "event_identity": reset.event_identity,
        "selected_cohorts": [str(ordinal) for ordinal in reset.selected_cohorts],
        "state": _state(bundle, reset.state),
    }


def _case(bundle: ContentAddressedBundle, value: DeclaredCaseEvaluation) -> dict[str, object]:
    inputs = value.inputs
    case = inputs.case
    graph = value.graph_only
    return {
        "suite_identity": inputs.suite_identity,
        "case_manifest_identity": case.manifest_sha256,
        "roster_id": case.manifest.roster_id,
        "case_id": case.manifest.case_id,
        "variant_id": case.manifest.variant_id,
        "numeric_mode": case.manifest.numeric_mode,
        "declared_phase_ids": [phase.phase_id for phase in case.phases],
        "declared_comparison_sites": list(case.manifest.comparison_sites),
        "comparison_scope": "only declared comparison sites; extra retained internal "
        "graph records are provenance, not additional verdict rows",
        "configuration": repr(case.configuration),
        "batch_identity": inputs.batch.identity,
        "input": _record(bundle, inputs.batch.input_tensor),
        "target": _record(bundle, inputs.batch.target),
        "initial_parameters": [_record(bundle, record) for record in inputs.parameters],
        "initial_state": None
        if inputs.initial_state is None
        else _state(bundle, inputs.initial_state),
        "input_authorities": [_authority(bundle, record) for record in value.authorities],
        "graph_only": None
        if graph is None
        else {
            "forward": [_graph_record(bundle, record) for record in graph.forward_stored.values()],
            "backward": [
                _graph_record(bundle, record) for record in graph.backward_stored.values()
            ],
        },
        "steps": [_step(bundle, step) for step in value.steps],
        "reset": _reset(bundle, value),
    }


def encode_declared_evidence(
    workspace_root: Path, values: tuple[DeclaredCaseEvaluation, ...], bundle: ContentAddressedBundle
) -> bytes:
    """Exact verdict-free evidence; callers must identify whether the finite census is complete."""
    identities = tuple(value.inputs.case.manifest_sha256 for value in values)
    if len(identities) != len(set(identities)) or not identities:
        raise ValueError("first witness evidence requires unique nonempty declared cases")
    suites = {value.inputs.suite_identity for value in values}
    if len(suites) != 1:
        raise ValueError("first witness evidence cannot mix suite identities")
    document = {
        "evidence_kind": "first_independent_declared_stored_graph_lifecycle",
        "claim_boundary": "one evaluator only; no agreement/calibration/"
        "tolerance/conformance verdict",
        "profile": STORED_PROFILE,
        "profile_store_boundaries": list(H_STORE_BOUNDARIES),
        "runtime": runtime_provenance(),
        "implementation": source_provenance(workspace_root),
        "case_count": str(len(values)),
        "graph_state_count": str(sum(len(value.inputs.case.phases) for value in values)),
        "cases": [_case(bundle, value) for value in values],
        "shared_input_scope": "retained initialized parameters and SHA-checked "
        "selected reset slices "
        "are shared input authority, not independent PRNG/initialization votes; "
        "no intermediate/final canonical nonreset state is adopted",
    }
    return rfc8785.dumps(cast(Any, document))


def run(arguments: list[str] | None = None) -> None:
    """Emit the selected real H1 stores from this separate pinned Torch process."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace-root", type=Path, required=True)
    parser.add_argument("--expected-suite-sha256", required=True)
    parser.add_argument("--objects", type=Path, required=True)
    parser.add_argument("--roster-id", action="append", required=True)
    parser.add_argument("--numeric-mode", choices=("bf16", "fp32"), default="bf16")
    parsed = parser.parse_args(arguments)
    suite = load_current_witness_suite(
        parsed.workspace_root, expected_suite_sha256=parsed.expected_suite_sha256
    )
    selected = set(parsed.roster_id)
    cases = tuple(
        case
        for case in suite.cases
        if case.manifest.numeric_mode == parsed.numeric_mode and case.manifest.roster_id in selected
    )
    if (
        len(selected) != len(parsed.roster_id)
        or {case.manifest.roster_id for case in cases} != selected
        or len(cases) != len(selected)
    ):
        raise ValueError("first witness selection must name distinct current suite cases")
    values = tuple(evaluate_declared_case(suite, case) for case in cases)
    bundle = ContentAddressedBundle()
    report = encode_declared_evidence(parsed.workspace_root, values, bundle)
    bundle.publish(parsed.objects)
    sys.stdout.buffer.write(report)


if __name__ == "__main__":
    run()
