"""Current suite adapter into existing canonical graph and optimizer judges.

No tolerance or model equation is implemented here. Unresolved canonical prerequisites
remain no_evidence, including invalid positive controls and undisclosed elementary routes.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass, replace
from io import BytesIO
from pathlib import Path
from typing import Literal, cast

import numpy as np
from kamerton_canonical.configuration import (
    parse_configuration,
    plan_parameter_shapes,
    validate_configuration,
)
from kamerton_canonical.data_type import bfloat16_bits_from_float64, float64_from_bfloat16_bits
from kamerton_canonical.diagnostics.elementary_envelope import canonical_elementary_envelope_catalog
from kamerton_canonical.diagnostics.native_graph_comparison import (
    NativeGraphComparisonArguments,
    compare_native_graph_roles,
)
from kamerton_canonical.diagnostics.tolerance_asset_codec import decode_tolerance_asset
from kamerton_canonical.diagnostics.tolerance_calibration import CalibratedToleranceScope
from kamerton_canonical.diagnostics.tolerance_comparison_identity import phase_comparison_id
from kamerton_canonical.engine.registry import ParameterRegistry, parameter_fingerprint
from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.optimizer.ports import optimizer_parameter_specifications
from kamerton_canonical.optimizer.state_persistence.state_records import (
    optimizer_state_from_records,
)
from kamerton_canonical.optimizer.state_persistence.storage import (
    store_payload,
    validate_and_decode_payload,
)
from kamerton_canonical.optimizer.tolerance.tolerance_asset_codec import (
    decode_optimizer_tolerance_asset,
)
from kamerton_canonical.optimizer.tolerance.tolerance_comparison import (
    OptimizerApplyComparisonArguments,
    OptimizerRoleDiagnostic,
    compare_optimizer_apply_roles,
)
from kamerton_canonical.optimizer.update.core import OptimizerState, OptimizerStepResult
from kamerton_canonical.runner.current_answers.placement import answer_directory
from kamerton_canonical.runner.optimizer_composition.optimizer_registry_adapter import (
    canonical_optimizer_parameter_registry_port,
)
from kamerton_canonical.runner.protocol.artifact_identity import (
    ArtifactReference,
    CaseManifest,
    decode_case_manifest,
)
from kamerton_canonical.runner.protocol.protocol_records import read_authenticated_file
from kamerton_canonical.runner.suite.suite_records import decode_suite_manifest
from kamerton_canonical.tensorpack import (
    TensorDType,
    TensorPackResourceBudget,
    TensorRecord,
    read_tensorpack_stream,
)

from ..jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    load_json,
    parse_json_bytes,
    require_object,
    require_sha256,
    sha256_bytes,
)
from .census import judge_outcome

_MAXIMUM_ARTIFACT = 512 * 1024 * 1024


@dataclass(frozen=True)
class _CaseInputs:
    source_root: Path
    answers_root: Path
    manifest: CaseManifest
    reference: ArtifactReference
    payload: bytes
    members: dict[str, ArtifactReference]


def _payload(root: Path, reference: ArtifactReference) -> bytes:
    digest = require_sha256(reference.sha256, "answer identity", error_code="BENCH_CENSUS_INPUT")
    relative = "objects/sha256/" + digest[:2] + "/" + digest
    if (
        reference.path != relative
        or not reference.byte_count.isascii()
        or str(int(reference.byte_count)) != reference.byte_count
    ):
        raise BenchmarkError("BENCH_CENSUS_INPUT", "answer is not canonically content-addressed")
    count = int(reference.byte_count)
    if not 0 < count <= _MAXIMUM_ARTIFACT:
        raise BenchmarkError("BENCH_CENSUS_INPUT", "answer exceeds the explicit bounded reader")
    path = root / relative
    if any(parent.is_symlink() for parent in (path, *path.parents)):
        raise BenchmarkError("BENCH_CENSUS_INPUT", "answer path has a symlink component")
    payload = read_authenticated_file(path, count, digest)
    if len(payload) != count or sha256_bytes(payload) != digest:
        raise BenchmarkError("BENCH_CENSUS_INPUT", "answer payload identity differs")
    return payload


def _records(payload: bytes) -> tuple[TensorRecord, ...]:
    return read_tensorpack_stream(
        BytesIO(payload),
        expected_file_byte_count=len(payload),
        expected_sha256=sha256_bytes(payload),
        resource_budget=TensorPackResourceBudget(
            maximum_file_byte_count=len(payload),
            maximum_tensor_count=65536,
            maximum_total_payload_byte_count=len(payload),
        ),
    )


def _double_record(record: TensorRecord) -> TensorRecord:
    if record.dtype is TensorDType.FP32:
        values = np.frombuffer(record.payload, dtype="<f4")
        payload = (values * np.float32(2)).astype("<f4").tobytes()
    elif record.dtype is TensorDType.BF16:
        # Use the canonical scalar conversion owner, not a second BF16 rounding rule.
        values = np.frombuffer(record.payload, dtype="<u2")
        payload = np.array(
            [
                bfloat16_bits_from_float64(2 * float64_from_bfloat16_bits(int(value)))
                for value in values
            ],
            dtype="<u2",
        ).tobytes()
    else:
        raise BenchmarkError(
            "BENCH_CENSUS_DTYPE", "graph census expects only FP32/BF16 stored roles"
        )
    return replace(record, payload=payload)


def _scope(
    root: Path, manifest: CaseManifest, reference: ArtifactReference, payload: bytes, phase: str
) -> CalibratedToleranceScope:
    return CalibratedToleranceScope(
        source_root=root,
        calibration_data_directory=answer_directory(
            root, "docs/evidence/goldens/tolerance-calibration"
        ),
        case_id=manifest.case_id,
        roster_id=manifest.roster_id,
        case_manifest_sha256=reference.sha256,
        phase_id=phase,
        numeric_mode=manifest.numeric_mode,
        manifest_payload=payload,
        flushes_subnormals=False,
    )


def _graph_rows(inputs: _CaseInputs) -> Iterator[JsonObject]:
    root, answers = inputs.source_root, inputs.answers_root
    manifest, reference, payload, members = (
        inputs.manifest,
        inputs.reference,
        inputs.payload,
        inputs.members,
    )
    for role, member in members.items():
        match = re.fullmatch(r"(phase[0-9]+)_expected_(forward|backward)", role)
        if match is None:
            continue
        phase, direction_text = match.groups()
        direction = cast(Literal["forward", "backward"], direction_text)
        golden = _records(_payload(answers, member))
        asset_ref = members[phase + "_" + direction + "_tolerance"]
        asset_bytes = _payload(answers, asset_ref)
        asset = decode_tolerance_asset(
            asset_bytes, expected_byte_count=len(asset_bytes), expected_sha256=asset_ref.sha256
        )
        common: NativeGraphComparisonArguments = {
            "asset": asset,
            "observed_records": golden,
            "canonical_records": golden,
            "comparison_ids": {
                record.name: phase_comparison_id(record.name, phase=direction) for record in golden
            },
            "scope": _scope(root, manifest, reference, payload, phase),
            "route_bindings": (),
            "envelope_catalog": canonical_elementary_envelope_catalog(),
        }
        good = compare_native_graph_roles(**common)
        changed = common.copy()
        changed["observed_records"] = tuple(_double_record(record) for record in golden)
        wrong = compare_native_graph_roles(**changed)
        persisted = set(common["comparison_ids"].values())
        bound_only: list[JsonValue] = []
        bound_only.extend(
            sorted(
                row.comparison_id for row in asset.comparisons if row.comparison_id not in persisted
            )
        )
        for index, (positive, negative) in enumerate(zip(good, wrong, strict=True)):
            yield {
                "comparison_id": "/".join(
                    (
                        manifest.roster_id,
                        manifest.case_id,
                        manifest.variant_id,
                        manifest.numeric_mode,
                        phase,
                        direction,
                        positive.stored_name,
                    )
                ),
                "outcome": judge_outcome(positive.result, negative.result),
                "asset_sha256": asset_ref.sha256,
                "positive_control": getattr(positive.result, "passed", None),
                "wrong_answer_passed": getattr(negative.result, "passed", None),
                **({"bound_only_comparisons": bound_only} if index == 0 else {}),
            }


def _optimizer_inputs(
    inputs: _CaseInputs, phase: str, member: ArtifactReference
) -> OptimizerApplyComparisonArguments:
    root, answers, members = inputs.source_root, inputs.answers_root, inputs.members
    configuration_bytes = _payload(answers, members["configuration"])
    configuration = validate_configuration(
        parse_configuration(
            configuration_bytes,
            expected_byte_count=len(configuration_bytes),
            expected_sha256=sha256_bytes(configuration_bytes),
        )
    )
    optimizer = configuration.optimizer_configuration
    if optimizer is None:
        raise BenchmarkError("BENCH_CENSUS_INPUT", "optimizer asset lacks configuration")
    plan = plan_parameter_shapes(configuration.model_configuration)
    asset_bytes = _payload(answers, member)
    asset = decode_optimizer_tolerance_asset(
        asset_bytes, expected_byte_count=len(asset_bytes), expected_sha256=member.sha256
    )
    parameter_records = _records(_payload(answers, members[phase + "_next_parameters"]))
    by_name = {record.name: record for record in parameter_records}
    parameters = {
        spec.name: np.frombuffer(by_name[spec.name].payload, dtype="<f4").reshape(spec.shape)
        for spec in optimizer_parameter_specifications(plan)
    }
    # The retained generation remains distinct from a parameter-content fingerprint.
    state_header = load_json_bytes(_payload(answers, members[phase + "_next_optimizer_state"]))
    generation = str(state_header["parameter_generation_id"])
    state = optimizer_state_from_records(
        plan,
        _records(_payload(answers, members[phase + "_next_optimizer_state_tensorpack"])),
        optimizer_variant=optimizer.optimizer_variant,
        parameter_generation_id=generation,
    )
    registry = ParameterRegistry(
        entries=parameters,
        parameter_generation_id=generation,
        parameter_fingerprint_sha256=parameter_fingerprint(parameters),
    )
    golden = OptimizerStepResult(parameter_registry=registry, optimizer_state=state)
    return {
        "parameter_plan": plan,
        "candidate": golden,
        "optimizer": optimizer,
        "golden": golden,
        "asset": asset,
        "parameter_registry_port": canonical_optimizer_parameter_registry_port(),
        "route_bindings": (),
        "envelope_catalog": canonical_elementary_envelope_catalog(),
        "calibrated_scope": _scope(root, inputs.manifest, inputs.reference, inputs.payload, phase),
    }


def _optimizer_wrong(
    common: OptimizerApplyComparisonArguments,
) -> dict[str, OptimizerRoleDiagnostic]:
    plan, optimizer, asset, golden = (
        common["parameter_plan"],
        common["optimizer"],
        common["asset"],
        common["golden"],
    )
    state, parameters = golden.optimizer_state, golden.parameter_registry
    generation = state.parameter_generation_id
    first, second = validate_and_decode_payload(
        parameter_plan=plan,
        optimizer_variant=optimizer.optimizer_variant,
        payload=state.payload,
    )
    changed_parameters = {name: value * np.float32(2) for name, value in parameters.items()}
    changed_registry = ParameterRegistry(
        entries=changed_parameters,
        parameter_generation_id=generation,
        parameter_fingerprint_sha256=parameter_fingerprint(changed_parameters),
    )
    changed_state = OptimizerState(
        optimizer_variant=optimizer.optimizer_variant,
        parameter_generation_id=generation,
        payload=store_payload(
            parameter_plan=plan,
            optimizer_variant=optimizer.optimizer_variant,
            first_moment={name: value * np.float32(2) for name, value in first.items()},
            second_moment={name: value * np.float32(2) for name, value in second.items()},
        ),
        cohort_ages=state.cohort_ages,
    )
    changed = common.copy()
    changed["candidate"] = OptimizerStepResult(
        parameter_registry=changed_registry, optimizer_state=changed_state
    )
    wrong = dict(compare_optimizer_apply_roles(**changed).comparisons)
    products = common.copy()
    products["candidate"] = replace(
        golden,
        optimizer_state=replace(
            state,
            cohort_ages=replace(
                state.cohort_ages,
                first_beta_product=state.cohort_ages.first_beta_product * np.float32(2),
                second_beta_product=state.cohort_ages.second_beta_product * np.float32(2),
            ),
        ),
    )
    try:
        wrong_products = dict(compare_optimizer_apply_roles(**products).comparisons)
    except CanonicalReferenceError:
        # A doubled product outside [0,1] is refused before numeric comparison.
        # This is not evidence that the tolerance rejected a valid wrong candidate.
        wrong_products = {}
    for product in (asset.first_beta_product, asset.second_beta_product):
        if product.comparison_id in wrong_products:
            wrong[product.comparison_id] = wrong_products[product.comparison_id]
        else:
            wrong.pop(product.comparison_id, None)
    return wrong


def _optimizer_rows(inputs: _CaseInputs) -> Iterator[JsonObject]:
    manifest = inputs.manifest
    for role, member in inputs.members.items():
        match = re.fullmatch(r"(apply[0-9]+)_optimizer_tolerance", role)
        if match is None:
            continue
        phase = match.group(1)
        common = _optimizer_inputs(inputs, phase, member)
        asset = common["asset"]
        good = dict(compare_optimizer_apply_roles(**common).comparisons)
        wrong = _optimizer_wrong(common)
        declared = [
            *asset.master_parameters,
            *asset.first_moments,
            *asset.second_moments,
            asset.first_beta_product,
            asset.second_beta_product,
        ]
        for row in declared:
            yield {
                "comparison_id": "/".join(
                    (
                        manifest.roster_id,
                        manifest.case_id,
                        manifest.variant_id,
                        manifest.numeric_mode,
                        phase,
                        "optimizer",
                        row.comparison_id,
                    )
                ),
                "outcome": judge_outcome(good.get(row.comparison_id), wrong.get(row.comparison_id)),
                "asset_sha256": member.sha256,
                "positive_control": getattr(good.get(row.comparison_id), "passed", None),
                "wrong_answer_passed": getattr(wrong.get(row.comparison_id), "passed", None),
            }


def load_json_bytes(payload: bytes) -> JsonObject:
    return parse_json_bytes(payload, "optimizer state identity")


def suite_comparisons(source_root: Path, answers_root: Path) -> tuple[Iterator[JsonObject], str]:
    status = load_json(source_root / "spec/canonical-reference-status.json", "canonical status")
    reference = require_object(status["suite_manifest"], "suite identity")
    digest = require_sha256(reference["sha256"], "suite digest", error_code="BENCH_CENSUS_INPUT")
    relative = "objects/sha256/" + digest[:2] + "/" + digest
    payload = read_authenticated_file(
        answers_root / relative, int(str(reference["byte_count"])), digest
    )
    suite = decode_suite_manifest(
        payload, expected_byte_count=int(str(reference["byte_count"])), expected_sha256=digest
    )

    def rows() -> Iterator[JsonObject]:
        for case in suite.cases:
            manifest_payload = _payload(answers_root, case.manifest)
            manifest = decode_case_manifest(
                manifest_payload,
                expected_byte_count=len(manifest_payload),
                expected_sha256=case.manifest.sha256,
            )
            members = {member.role: member for member in manifest.artifacts}
            inputs = _CaseInputs(
                source_root, answers_root, manifest, case.manifest, manifest_payload, members
            )
            yield from _graph_rows(inputs)
            yield from _optimizer_rows(inputs)

    return rows(), digest
