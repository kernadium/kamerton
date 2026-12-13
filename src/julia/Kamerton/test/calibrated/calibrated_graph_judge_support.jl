# Only transport/authentication glue; the existing canonical owner judges roles.
isdefined(@__MODULE__, :CALIBRATED_COMPARISON_JUDGE_PRELUDE) ||
    include("calibrated_comparison_judge_support.jl")
const CALIBRATED_GRAPH_JUDGE =
    CALIBRATED_COMPARISON_JUDGE_PRELUDE *
    raw"""
from kamerton_canonical.diagnostics import native_graph_comparison, norm2, tolerance_calibration, tolerance_numeric
from kamerton_canonical.diagnostics.elementary_envelope import canonical_elementary_envelope_catalog
from kamerton_canonical.diagnostics.native_graph_comparison import compare_native_graph_roles
from kamerton_canonical.diagnostics.tolerance_asset_codec import decode_tolerance_asset
from kamerton_canonical.diagnostics.tolerance_calibration import CalibratedToleranceScope
from kamerton_canonical.runner.artifacts.phase_artifacts import phase_comparison_id
from kamerton_canonical.runner.protocol.artifact_identity import decode_case_manifest

JUDGE_SOURCE_IDENTITY = {
    Path(module.__file__).name: hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()
    for module in (native_graph_comparison, norm2, tolerance_calibration, tolerance_numeric)
}


def judge(phase):
    manifest_blob = phase["manifest"]
    manifest = decode_case_manifest(payload(manifest_blob),
        expected_byte_count=manifest_blob["byte_count"], expected_sha256=manifest_blob["sha256"])
    if (manifest_blob["sha256"] != phase["case_manifest_sha256"] or manifest.numeric_mode != phase["numeric_mode"]
            or manifest.case_id != phase["case_id"] or manifest.roster_id != phase["roster_id"]):
        raise ValueError("Julia graph case scope differs")
    artifacts = {row.role: row for row in manifest.artifacts}
    for key, role in (("asset", phase["phase_id"]+"_"+phase["direction"]+"_tolerance"),
                      ("golden", phase["phase_id"]+"_expected_"+phase["direction"])):
        identity = artifacts[role]
        if phase[key]["sha256"] != identity.sha256 or phase[key]["byte_count"] != int(identity.byte_count):
            raise ValueError("Julia graph retained artifact binding differs")
    blob = phase["asset"]
    asset = decode_tolerance_asset(payload(blob), expected_byte_count=blob["byte_count"],
        expected_sha256=blob["sha256"])
    direction = phase["direction"]
    if direction not in ("forward", "backward") or asset.phase != "canonical_"+direction+"_v1":
        raise ValueError("Julia graph tolerance direction differs")
    scope = CalibratedToleranceScope(source_root=Path(sys.argv[1]), calibration_data_directory=answer_directory(Path(sys.argv[1]), "docs/evidence/goldens/tolerance-calibration"),
        case_id=manifest.case_id, roster_id=manifest.roster_id,
        case_manifest_sha256=phase["case_manifest_sha256"], phase_id=phase["phase_id"],
        numeric_mode=manifest.numeric_mode, manifest_payload=payload(manifest_blob))
    golden = records(phase["golden"])
    selected = phase.get("selected_stored_names")
    if selected is not None:
        names = {row.name for row in golden}
        if not selected or len(set(selected)) != len(selected) or not set(selected) <= names:
            raise ValueError("Julia selected graph role inventory differs")
        golden = tuple(row for row in golden if row.name in selected)
    judgments = compare_native_graph_roles(asset=asset, canonical_records=golden,
        observed_records=records(phase["candidate"]),
        comparison_ids={row.name: phase_comparison_id(row.name, phase=direction) for row in golden},
        scope=scope, route_bindings=(), envelope_catalog=canonical_elementary_envelope_catalog())
    rows = []
    for judgment in judgments:
        row = asdict(judgment.result)
        row.setdefault("status", "pass" if row.get("passed") is True else "fail")
        row["stored_name"] = judgment.stored_name
        rows.append(row)
    statuses = {row["status"] for row in rows}
    status = ("fail" if "fail" in statuses else
              "no_evidence" if "no_evidence" in statuses else "pass")
    return {"status": status, "comparisons": rows, "direction": direction,
        "case_manifest_sha256": scope.case_manifest_sha256, "phase_id": scope.phase_id,
        "asset_sha256": blob["sha256"], "candidate_sha256": phase["candidate"]["sha256"],
        "judge_source_identity": JUDGE_SOURCE_IDENTITY}


""" *
    CALIBRATED_COMPARISON_JUDGE_OUTPUT
