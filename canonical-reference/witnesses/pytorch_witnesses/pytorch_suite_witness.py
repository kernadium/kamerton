"""Run the independent PyTorch graph over every authenticated provisional-suite phase."""

from __future__ import annotations

import argparse
import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import cast, final

import numpy as np
from numpy.typing import NDArray

from kamerton_canonical.runner.suite.generation_source import generation_source_record
from kamerton_canonical.tensorpack import TensorDType, TensorRecord
from witnesses.pytorch_witnesses.pytorch_graph import (
    PyTorchGraphWitnessResult,
    TargetArray,
    WitnessTensorRecord,
    evaluate_pytorch_graph_witness,
)
from witnesses.pytorch_witnesses.pytorch_records import WitnessArray, record_mapping
from witnesses.pytorch_witnesses.pytorch_suite import (
    WitnessCase,
    WitnessPhase,
    WitnessSuite,
    load_current_witness_suite,
)
from witnesses.pytorch_witnesses.pytorch_suite_report import (
    PyTorchSuiteWitnessReport,
    WitnessPhaseRecord,
    WitnessSiteRecord,
    encode_witness_report,
    site_delta_records,
)

type Float32Array = NDArray[np.float32]


class PyTorchSuiteWitnessError(RuntimeError):
    """The authenticated suite cannot form one complete independent witness report."""


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class _CaseInputs:
    input_tensor: Float32Array
    target: TargetArray
    configuration_sha256: str
    effective_input_sha256: str
    effective_target_sha256: str


def _one_named_array(suite: WitnessSuite, case: WitnessCase, role: str, name: str) -> WitnessArray:
    values = record_mapping(suite.tensorpack(case.reference(role)))
    if tuple(values) != (name,):
        raise PyTorchSuiteWitnessError(f"{role} must contain only {name}")
    return values[name]


def _case_inputs(suite: WitnessSuite, case: WitnessCase) -> _CaseInputs:
    input_tensor = _one_named_array(suite, case, "effective_input", "input")
    target = _one_named_array(suite, case, "effective_target", "target")
    if input_tensor.dtype != np.dtype(np.float32):
        raise PyTorchSuiteWitnessError("effective input must materialize as float32")
    if target.dtype not in (np.dtype(np.float32), np.dtype(np.uint32)):
        raise PyTorchSuiteWitnessError("effective target has no graph-witness representation")
    return _CaseInputs(
        input_tensor=cast(Float32Array, input_tensor),
        target=cast(TargetArray, target),
        configuration_sha256=case.reference("configuration").sha256,
        effective_input_sha256=case.reference("effective_input").sha256,
        effective_target_sha256=case.reference("effective_target").sha256,
    )


def _parameters(
    suite: WitnessSuite, case: WitnessCase, phase: WitnessPhase
) -> Mapping[str, Float32Array]:
    values = record_mapping(suite.tensorpack(case.reference(phase.starting_parameters_role)))
    if any(value.dtype != np.dtype(np.float32) for value in values.values()):
        raise PyTorchSuiteWitnessError("starting parameters must all be float32")
    return cast(Mapping[str, Float32Array], values)


def _candidate_arrays(
    expected_names: tuple[str, ...], candidates: Mapping[str, WitnessTensorRecord]
) -> Mapping[str, WitnessArray]:
    missing = set(expected_names).difference(candidates)
    if missing:
        raise PyTorchSuiteWitnessError(f"PyTorch omitted witness sites {sorted(missing)}")
    return MappingProxyType({name: candidates[name].to_float32() for name in expected_names})


def _phase_deltas(
    suite: WitnessSuite,
    case: WitnessCase,
    phase: WitnessPhase,
    inputs: _CaseInputs,
) -> WitnessPhaseRecord:
    parameters = _parameters(suite, case, phase)
    workload = case.configuration.workload_configuration
    if workload is None:
        raise PyTorchSuiteWitnessError("graph witness case requires workload_configuration")

    # The independent candidates must exist before the canonical expected values are materialized.
    float32_result = evaluate_pytorch_graph_witness(
        case.configuration.model_configuration,
        workload,
        parameters,
        (inputs.input_tensor, inputs.target),
        leg=(case.manifest.numeric_mode, "float32"),
    )
    float64_result = evaluate_pytorch_graph_witness(
        case.configuration.model_configuration,
        workload,
        parameters,
        (inputs.input_tensor, inputs.target),
        leg=(case.manifest.numeric_mode, "float64"),
    )

    expected_forward = suite.tensorpack(case.reference(phase.expected_forward_role))
    expected_backward = suite.tensorpack(case.reference(phase.expected_backward_role))
    _require_expected_site_closure(case, expected_forward, expected_backward)
    return WitnessPhaseRecord(
        case_manifest_sha256=case.manifest_sha256,
        roster_id=case.manifest.roster_id,
        case_id=case.manifest.case_id,
        variant_id=case.manifest.variant_id,
        numeric_mode=case.manifest.numeric_mode,
        phase_id=phase.phase_id,
        configuration_sha256=inputs.configuration_sha256,
        effective_input_sha256=inputs.effective_input_sha256,
        effective_target_sha256=inputs.effective_target_sha256,
        starting_parameters_sha256=case.reference(phase.starting_parameters_role).sha256,
        forward_sites=_site_deltas(expected_forward, float32_result, float64_result, forward=True),
        backward_sites=_site_deltas(
            expected_backward,
            float32_result,
            float64_result,
            forward=False,
        ),
    )


def _require_expected_site_closure(
    case: WitnessCase,
    expected_forward: tuple[TensorRecord, ...],
    expected_backward: tuple[TensorRecord, ...],
) -> None:
    expected_names = tuple(record.name for record in (*expected_forward, *expected_backward))
    if len(expected_names) != len(frozenset(expected_names)) or frozenset(
        expected_names
    ) != frozenset(case.manifest.comparison_sites):
        raise PyTorchSuiteWitnessError(
            "expected graph records disagree with the case comparison-site closure"
        )


def _site_deltas(
    expected_records: tuple[TensorRecord, ...],
    float32_result: PyTorchGraphWitnessResult,
    float64_result: PyTorchGraphWitnessResult,
    *,
    forward: bool,
) -> tuple[WitnessSiteRecord, ...]:
    expected = record_mapping(expected_records)
    candidates32 = float32_result.forward_stored if forward else float32_result.backward_stored
    candidates64 = float64_result.forward_stored if forward else float64_result.backward_stored
    expected_names = tuple(expected)
    return site_delta_records(
        expected,
        _candidate_arrays(expected_names, candidates32),
        _candidate_arrays(expected_names, candidates64),
        bfloat16_sites=frozenset(
            record.name for record in expected_records if record.dtype is TensorDType.BF16
        ),
    )


def run_pytorch_suite_witness(
    workspace_root: Path,
    *,
    expected_suite_sha256: str,
) -> PyTorchSuiteWitnessReport:
    """Evaluate two independent arithmetic resolutions across all 12 cases and 30 phases."""

    suite = load_current_witness_suite(
        workspace_root,
        expected_suite_sha256=expected_suite_sha256,
    )
    phases: list[WitnessPhaseRecord] = []
    for case in suite.cases:
        inputs = _case_inputs(suite, case)
        phases.extend(_phase_deltas(suite, case, phase, inputs) for phase in case.phases)
    source = generation_source_record(workspace_root)
    return PyTorchSuiteWitnessReport(
        suite_id=suite.suite_id,
        suite_manifest_sha256=suite.suite_manifest_sha256,
        source_commit=source["source_commit"],
        source_dirty=source["source_dirty"],
        phases=tuple(phases),
    )


def _write_create_once(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("xb") as output:
            output.write(payload)
    except FileExistsError as error:
        raise PyTorchSuiteWitnessError("witness output already exists") from error


def main(arguments: Sequence[str] | None = None) -> int:
    """Run the suite-bound witness and retain its canonical verdict-free report once."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace-root", type=Path, default=Path.cwd())
    parser.add_argument("--expected-suite-sha256", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parsed = parser.parse_args(arguments)
    report = run_pytorch_suite_witness(
        parsed.workspace_root,
        expected_suite_sha256=parsed.expected_suite_sha256,
    )
    payload = encode_witness_report(report)
    _write_create_once(parsed.output, payload)
    print(f"{parsed.output} {len(payload)} {hashlib.sha256(payload).hexdigest()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "PyTorchSuiteWitnessError",
    "main",
    "run_pytorch_suite_witness",
]
