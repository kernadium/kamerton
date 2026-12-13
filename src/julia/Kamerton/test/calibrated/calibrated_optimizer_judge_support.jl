# Transport glue to the existing canonical judge. No norm, allowance, baseline,
# codec, role selector or mathematical predicate is implemented here.
isdefined(@__MODULE__, :CALIBRATED_COMPARISON_JUDGE_PRELUDE) ||
    include("calibrated_comparison_judge_support.jl")
const CALIBRATED_OPTIMIZER_JUDGE =
    CALIBRATED_COMPARISON_JUDGE_PRELUDE *
    raw"""
from kamerton_canonical.diagnostics import norm2, tolerance_calibration, tolerance_numeric
from kamerton_canonical.diagnostics.tolerance_calibration import (
    CalibratedToleranceScope, calibrated_record_values,
    calibrated_tensor_diagnostic, resolve_calibrated_comparisons,
)
from kamerton_canonical.diagnostics.tolerance_resolution import NoEvidence
from kamerton_canonical.optimizer.tolerance.tolerance_asset_codec import decode_optimizer_tolerance_asset
from kamerton_canonical.runner.protocol.artifact_identity import decode_case_manifest

JUDGE_SOURCE_IDENTITY = {
    Path(module.__file__).name: hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()
    for module in (norm2, tolerance_calibration, tolerance_numeric)
}

def judge(phase):
    manifest_blob = phase["manifest"]
    manifest = decode_case_manifest(payload(manifest_blob),
        expected_byte_count=manifest_blob["byte_count"], expected_sha256=manifest_blob["sha256"])
    if (manifest_blob["sha256"] != phase["case_manifest_sha256"]
            or (manifest.case_id, manifest.roster_id, manifest.numeric_mode)
            != (phase["case_id"], phase["roster_id"], phase["numeric_mode"])):
        raise ValueError("Julia optimizer case scope differs")
    blob = phase["asset"]
    asset = decode_optimizer_tolerance_asset(
        payload(blob), expected_byte_count=blob["byte_count"], expected_sha256=blob["sha256"])
    role_rows = (
        *(("masters", row) for row in asset.master_parameters),
        *(("moments", row) for row in (*asset.first_moments, *asset.second_moments)),
        ("cohort", asset.first_beta_product), ("cohort", asset.second_beta_product),
    )
    golden = {row.name: row for row in records(phase["golden"])}
    candidate = {row.name: row for row in records(phase["candidate"])}
    names = {row.comparison_id for _, row in role_rows}
    if set(golden) != names or set(candidate) != names:
        raise ValueError("Julia comparison role closure differs")
    scope = CalibratedToleranceScope(source_root=Path(sys.argv[1]), calibration_data_directory=answer_directory(Path(sys.argv[1]), "docs/evidence/goldens/tolerance-calibration"),
        case_id=phase["case_id"], roster_id=phase["roster_id"],
        case_manifest_sha256=phase["case_manifest_sha256"], phase_id=phase["phase_id"],
        numeric_mode=manifest.numeric_mode, manifest_payload=payload(manifest_blob))
    comparisons = []
    for family, row in role_rows:
        name = row.comparison_id
        if any((record.shape != row.shape or record.dtype.value[0] != "fp32")
               for record in (golden[name], candidate[name])):
            raise ValueError("Julia optimizer comparison dtype or shape differs")
        resolved = resolve_calibrated_comparisons(scope, ((family, name),), blob["sha256"])
        if type(resolved) is NoEvidence:
            result = asdict(resolved)
        elif resolved[name] is None:
            result = {"status": "no_evidence", "reason_id": "calibrated_role_not_selected"}
        else:
            result = calibrated_tensor_diagnostic(
                resolved[name], calibrated_record_values(golden[name]),
                calibrated_record_values(candidate[name])[0])
            result = asdict(result)
            result.setdefault("status", "pass" if result.get("passed") is True else "fail")
        result["comparison_id"] = name
        comparisons.append(result)
    exact = [] if phase["update_count"] == str(asset.exact_update_count) else ["exact_update_count"]
    statuses = {row["status"] for row in comparisons}
    status = ("fail" if exact or "fail" in statuses else
              "no_evidence" if "no_evidence" in statuses else "pass")
    return {"status": status, "comparisons": comparisons, "exact_failure_reason_ids": exact,
        "case_manifest_sha256": scope.case_manifest_sha256, "phase_id": scope.phase_id,
        "asset_sha256": blob["sha256"], "candidate_sha256": phase["candidate"]["sha256"],
        "judge_source_identity": JUDGE_SOURCE_IDENTITY}


""" *
    CALIBRATED_COMPARISON_JUDGE_OUTPUT
