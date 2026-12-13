use super::calibration_closure::{
    JudgmentEnforcement, PhaseOutcomeContext, extract_graph_outcomes, extract_optimizer_outcomes,
    format_failures, parse_calibration_rows, role_failed_with, role_passed,
    slice_calibration_phase, slice_calibration_rows, tally_outcomes, verify_calibration_closure,
};
use super::{
    ProtocolJsonValue, field, require_diagnostic, require_graph_results, require_optimizer_result,
    text,
};
use kamerton_contracts::v1::parse_json;

fn value(source: &str) -> Result<ProtocolJsonValue, String> {
    parse_json(source.as_bytes()).map_err(|error| error.to_string())
}

#[test]
fn should_preserve_explicit_no_evidence_without_numerical_pass() -> Result<(), String> {
    // Given: the canonical judge refuses a missing requirement, rather than producing a PASS.
    let refused = value(
        r#"{"status":"no_evidence","reason_id":"control_absent","unresolved_requirement_ids":["control"]}"#,
    )?;
    // When: only the transport disposition is validated.
    assert!(require_diagnostic(&refused).is_ok());
    // Then: the original NoEvidence remains unchanged and has no numerical passed field.
    assert_eq!(text(field(&refused, "status")?)?, "no_evidence");
    assert!(field(&refused, "passed").is_err());
    Ok(())
}

#[test]
fn should_refuse_failed_empty_and_unknown_transport_judgments() -> Result<(), String> {
    // Given: each malformed result would otherwise hide a numerical failure or missing judgment.
    for source in [
        r#"{"passed":false}"#,
        r#"{"status":"no_evidence","reason_id":"","detail_ids":["control"]}"#,
        r#"{"status":"no_evidence","reason_id":"control_absent","detail_ids":[]}"#,
        r#"{"status":"pass"}"#,
    ] {
        // When: the same transport-result validator receives the malformed response.
        // Then: it refuses rather than concealing failure or inventing a comparison.
        assert!(require_diagnostic(&value(source)?).is_err());
    }
    assert!(require_graph_results(&value("[]")?).is_err());
    assert!(
        require_optimizer_result(&value(
            r#"{"result":{"status":"pass","comparisons":[],"exact_failure_reason_ids":[]}}"#
        )?)
        .is_err()
    );
    Ok(())
}

#[test]
fn should_require_closed_graph_phases_and_unique_role_names() -> Result<(), String> {
    // Given: the graph response has forward and backward phases, not arbitrary result records.
    let good = r#"[{"phase":"forward","roles":[{"stored_name":"prediction","result":{"passed":true}}]},{"phase":"backward","roles":[{"stored_name":"gradient","result":{"status":"no_evidence","reason_id":"control_absent","detail_ids":["control"]}}]}]"#;
    // When: the response passes the closed transport validator.
    assert!(require_graph_results(&value(good)?).is_ok());
    // Then: a repeated role and the wrong phase order are independently refused.
    let repeated = good.replace(
        r#"{"stored_name":"prediction","result":{"passed":true}}"#,
        r#"{"stored_name":"prediction","result":{"passed":true}},{"stored_name":"prediction","result":{"passed":true}}"#,
    );
    assert!(require_graph_results(&value(&repeated)?).is_err());
    assert!(require_graph_results(&value(&good.replace("forward", "backward"))?).is_err());
    Ok(())
}

#[test]
fn should_surface_index_expected_actual_and_limit_on_graph_and_optimizer_failure()
-> Result<(), String> {
    // Given: failing graph and optimizer responses carrying elementwise violation coordinates.
    let violation = r#"{"flat_index":3,"element_index":[1,1],"expected":-2.0,"actual":-2.5,"absolute_error":0.5,"limit":0.05}"#;
    let failed_role = format!(
        r#"{{"comparison_id":"weights.master","passed":false,"reference_norm":2.0,"error_norm":0.5,"effective_limit":0.1,"max_abs_limit":0.05,"first_violating_flat_index":3,"failure_reason_ids":["elementwise_limit"],"elementwise_violation":{violation}}}"#
    );
    let graph = format!(
        r#"[{{"phase":"forward","roles":[{{"stored_name":"weights","result":{failed_role}}}]}},{{"phase":"backward","roles":[{{"stored_name":"grad","result":{{"passed":true}}}}]}}]"#
    );
    let optimizer = format!(
        r#"{{"result":{{"status":"fail","comparisons":[{{"comparison_id":"ok","passed":true}},{failed_role}],"exact_failure_reason_ids":[]}}}}"#
    );
    // When: the transport validators reject both failing responses.
    let graph_error = require_graph_results(&value(&graph)?)
        .err()
        .ok_or_else(|| "expected graph failure".to_string())?;
    let optimizer_error = require_optimizer_result(&value(&optimizer)?)
        .err()
        .ok_or_else(|| "expected optimizer failure".to_string())?;
    // Then: both error messages retain the violating index, expected, actual, and limit.
    for (message, label) in [
        (&graph_error, "weights"),
        (&optimizer_error, "weights.master"),
    ] {
        assert!(message.contains(label), "{message}");
        assert!(message.contains("elementwise_limit"), "{message}");
        assert!(message.contains("index=3([1,1])"), "{message}");
        assert!(message.contains("expected=-2.0"), "{message}");
        assert!(message.contains("actual=-2.5"), "{message}");
        assert!(message.contains("limit=0.05"), "{message}");
    }
    Ok(())
}

#[test]
fn should_label_rms_error_rms_limit_and_max_abs_limit_distinctly_on_normwise_failure()
-> Result<(), String> {
    // Given: a norm-wise failure where rms_error exceeds effective_limit while staying below max_abs_limit.
    let failed_role = r#"{"comparison_id":"weights.master","passed":false,"reference_norm":1.25,"error_norm":0.01,"effective_limit":0.008,"max_abs_limit":0.02,"first_violating_flat_index":2,"failure_reason_ids":["normwise_limit"],"elementwise_violation":null}"#;
    let graph = format!(
        r#"[{{"phase":"forward","roles":[{{"stored_name":"weights","result":{failed_role}}}]}},{{"phase":"backward","roles":[{{"stored_name":"grad","result":{{"passed":true}}}}]}}]"#
    );
    let optimizer = format!(
        r#"{{"result":{{"status":"fail","comparisons":[{failed_role}],"exact_failure_reason_ids":[]}}}}"#
    );
    // When: both transport validators format the norm-wise failure.
    let graph_error = require_graph_results(&value(&graph)?)
        .err()
        .ok_or_else(|| "expected graph normwise failure".to_string())?;
    let optimizer_error = require_optimizer_result(&value(&optimizer)?)
        .err()
        .ok_or_else(|| "expected optimizer normwise failure".to_string())?;
    // Then: rms_error is reported beside rms_limit, with reference_rms and max_abs_limit named separately.
    for (message, label) in [
        (&graph_error, "weights"),
        (&optimizer_error, "weights.master"),
    ] {
        assert!(message.contains(label), "{message}");
        assert!(message.contains("normwise_limit"), "{message}");
        assert!(message.contains("index=2"), "{message}");
        assert!(message.contains("reference_rms=1.25"), "{message}");
        assert!(message.contains("rms_error=0.01"), "{message}");
        assert!(message.contains("rms_limit=0.008"), "{message}");
        assert!(message.contains("max_abs_limit=0.02"), "{message}");
    }
    Ok(())
}

#[test]
fn should_encode_both_optimizer_comparison_scopes_in_transport_requests() -> Result<(), String> {
    // Given: an empty manifest placeholder and four empty optimizer member payloads.
    let manifest = ProtocolJsonValue::Object(Vec::new().into());
    let members = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    // When: whole-asset and per-role optimizer comparison requests are constructed.
    let whole_asset = super::super::transport::optimizer_request(
        &manifest,
        "bf16",
        1,
        &members,
        super::super::transport::OptimizerComparisonScope::WholeAsset,
    );
    let per_role = super::super::transport::optimizer_request(
        &manifest,
        "bf16",
        1,
        &members,
        super::super::transport::OptimizerComparisonScope::PerRole,
    );
    // Then: each scope maps to its exact canonical judge include_roles flag.
    assert_eq!(
        field(&whole_asset, "include_roles")?,
        &ProtocolJsonValue::Boolean(false)
    );
    assert_eq!(
        field(&per_role, "include_roles")?,
        &ProtocolJsonValue::Boolean(true)
    );
    Ok(())
}

#[test]
fn should_refuse_reordered_or_mismatched_master_parameter_roles_in_optimizer_transport()
-> Result<(), String> {
    // Given: the actual require and match_master_role_identities helpers from the transport scripts.
    let python = std::env::var_os("KAMERTON_TEST_CANONICAL_INTERPRETER").map_or_else(
        || std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../.venv/bin/python"),
        std::path::PathBuf::from,
    );
    let harness = r#"
import ast, sys
from types import SimpleNamespace

prelude, compare = sys.argv[1], sys.argv[2]
namespace = {}
for source, fn_name in ((prelude, "require"), (compare, "match_master_role_identities")):
    tree = ast.parse(source)
    selected = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == fn_name]
    if len(selected) != 1:
        raise RuntimeError(f"missing {fn_name} in transport script")
    module = ast.Module(body=selected, type_ignores=[])
    exec(compile(module, f"<{fn_name}>", "exec"), namespace)

matcher = namespace["match_master_role_identities"]
specs = [SimpleNamespace(name="input_projection.weight"), SimpleNamespace(name="output_projection.weight")]
aligned = [
    SimpleNamespace(comparison_id="input_projection.weight.master_parameter"),
    SimpleNamespace(comparison_id="output_projection.weight.master_parameter"),
]
observed = matcher(specs, aligned)
if observed != {
    "input_projection.weight.master_parameter": ("masters", "input_projection.weight"),
    "output_projection.weight.master_parameter": ("masters", "output_projection.weight"),
}:
    raise RuntimeError(f"unexpected aligned master map: {observed!r}")

reordered = [aligned[1], aligned[0]]
try:
    matcher(specs, reordered)
except RuntimeError as error:
    message = str(error)
    if "output_projection.weight.master_parameter" not in message or "input_projection.weight.master_parameter" not in message:
        raise RuntimeError(f"reordered refusal omitted role names: {message!r}") from error
else:
    raise RuntimeError("reordered master_parameters unexpectedly succeeded")

try:
    matcher(specs, aligned[:1])
except RuntimeError as error:
    if "master parameter count differs" not in str(error):
        raise RuntimeError(f"count refusal message unexpected: {error!r}") from error
else:
    raise RuntimeError("mismatched master_parameters count unexpectedly succeeded")
"#;
    // When: Python runs the extracted production matcher with aligned, reordered, and truncated inputs.
    let output = std::process::Command::new(&python)
        .env("PYTHONDONTWRITEBYTECODE", "1")
        .env("PYTHONOPTIMIZE", "1")
        .arg("-c")
        .arg(harness)
        .arg(super::super::authentication::PRELUDE)
        .arg(super::super::optimizer::COMPARE)
        .output()
        .map_err(|error| error.to_string())?;
    // Then: aligned rows succeed while reordered or truncated master rows fail closed with role details.
    if !output.status.success() {
        return Err(format!(
            "master role name check test failed: {}",
            String::from_utf8_lossy(&output.stderr)
        ));
    }
    Ok(())
}

const SAMPLE_CALIBRATION_ROWS: &str = r#"[{"case_id":"c1","roster_id":"1a","numeric_mode":"bf16","family":"graph","phase_id":"phase01","role":"prediction","control_screen_met":true},{"case_id":"c1","roster_id":"1a","numeric_mode":"bf16","family":"graph","phase_id":"phase01","role":"input_gradient","control_screen_met":false},{"case_id":"c2","roster_id":"2a","numeric_mode":"bf16","family":"masters","phase_id":"apply01","role":"input_projection.weight","control_screen_met":true}]"#;

const SAMPLE_GRAPH_CONTEXT: PhaseOutcomeContext<'static> = PhaseOutcomeContext {
    case_id: "c1",
    roster_id: "1a",
    numeric_mode: "bf16",
    phase_id: "phase01",
    manifest_sha256: "m",
};

#[test]
fn should_close_graph_and_optimizer_calibration_slices_when_outcomes_match() -> Result<(), String> {
    // Given: passing synthetic graph and optimizer judge payloads paired with calibrated rows.
    let inventory = parse_calibration_rows(&value(SAMPLE_CALIBRATION_ROWS)?)?;
    let graph_slice = slice_calibration_rows(&inventory, Some("1a"), "bf16", &["graph"]);
    let graph_phase = slice_calibration_phase(&inventory, "1a", "bf16", "phase01", &["graph"]);
    let graph_response = value(
        r#"[{"phase":"forward","manifest_sha256":"m","observed_sha256":"f","roles":[{"stored_name":"prediction","result":{"passed":true}}]},{"phase":"backward","manifest_sha256":"m","observed_sha256":"b","roles":[{"stored_name":"input_gradient","result":{"status":"no_evidence","reason_id":"calibrated_required_control_evidence","detail_ids":["d"]}}]}]"#,
    )?;
    let optimizer_response = value(
        r#"{"phase":"apply01","manifest_sha256":"m","observed_sha256":["a","b","c","d"],"exact_failure_reason_ids":[],"result":{"status":"pass","comparisons":[{"passed":true}],"exact_failure_reason_ids":[]},"roles":[{"family":"masters","role":"input_projection.weight","result":{"passed":true}}]}"#,
    )?;
    let optimizer_context = PhaseOutcomeContext {
        case_id: "c2",
        roster_id: "2a",
        numeric_mode: "bf16",
        phase_id: "apply01",
        manifest_sha256: "m",
    };
    // When: outcomes are extracted, tallied, and verified against each calibration slice.
    let graph_outcomes = extract_graph_outcomes(
        SAMPLE_GRAPH_CONTEXT,
        ["f", "b"],
        &graph_response,
        JudgmentEnforcement::EnforcePassing,
    )?;
    let closure = verify_calibration_closure(&graph_outcomes, &graph_slice)?;
    let tally = tally_outcomes(&graph_outcomes);
    let optimizer_slice = slice_calibration_rows(&inventory, Some("2a"), "bf16", &["masters"]);
    let optimizer_parsed = extract_optimizer_outcomes(
        optimizer_context,
        ["a", "b", "c", "d"],
        &optimizer_response,
        JudgmentEnforcement::EnforcePassing,
    )?;
    let optimizer_closure =
        verify_calibration_closure(&optimizer_parsed.outcomes, &optimizer_slice)?;
    // Then: phase slices match, counts close exactly, and live calibration rows load.
    assert_eq!(graph_slice, graph_phase);
    assert_eq!((closure.passed, closure.no_evidence), (1, 1));
    assert_eq!(
        (tally.total, tally.passed, tally.no_evidence, tally.failed),
        (2, 1, 1, 0)
    );
    assert!(role_passed(&graph_outcomes, "graph", "prediction"));
    assert_eq!(
        (optimizer_closure.passed, optimizer_closure.no_evidence),
        (1, 0)
    );
    assert!(optimizer_parsed.exact_failures.is_empty());
    let python = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../.venv/bin/python");
    let live_rows = super::super::transport::load_calibration_rows(&python)?;
    assert!(!parse_calibration_rows(&live_rows)?.is_empty());
    Ok(())
}

#[test]
fn should_reject_failed_and_truncated_outcomes_when_calibration_closure_runs() -> Result<(), String>
{
    // Given: a calibrated graph slice paired with a failing response and a truncated outcome list.
    let inventory = parse_calibration_rows(&value(SAMPLE_CALIBRATION_ROWS)?)?;
    let graph_slice = slice_calibration_rows(&inventory, Some("1a"), "bf16", &["graph"]);
    let failed_graph_response = value(
        r#"[{"phase":"forward","manifest_sha256":"m","observed_sha256":"f","roles":[{"stored_name":"prediction","result":{"passed":false,"failure_reason_ids":["normwise_limit"]}}]},{"phase":"backward","manifest_sha256":"m","observed_sha256":"b","roles":[{"stored_name":"input_gradient","result":{"status":"no_evidence","reason_id":"calibrated_required_control_evidence","detail_ids":["d"]}}]}]"#,
    )?;
    let passing_graph_response = value(
        r#"[{"phase":"forward","manifest_sha256":"m","observed_sha256":"f","roles":[{"stored_name":"prediction","result":{"passed":true}}]},{"phase":"backward","manifest_sha256":"m","observed_sha256":"b","roles":[{"stored_name":"input_gradient","result":{"status":"no_evidence","reason_id":"calibrated_required_control_evidence","detail_ids":["d"]}}]}]"#,
    )?;
    // When: failing outcomes and truncated outcomes are verified against the calibration slice.
    let failed_outcomes = extract_graph_outcomes(
        SAMPLE_GRAPH_CONTEXT,
        ["f", "b"],
        &failed_graph_response,
        JudgmentEnforcement::RecordAll,
    )?;
    let passing_outcomes = extract_graph_outcomes(
        SAMPLE_GRAPH_CONTEXT,
        ["f", "b"],
        &passing_graph_response,
        JudgmentEnforcement::EnforcePassing,
    )?;
    let failed_closure = verify_calibration_closure(&failed_outcomes, &graph_slice)
        .err()
        .ok_or("failed role unexpectedly closed")?;
    let missing_closure = verify_calibration_closure(&passing_outcomes[..1], &graph_slice)
        .err()
        .ok_or("truncated outcomes unexpectedly closed")?;
    // Then: failure reasons and missing-role counts are surfaced cleanly.
    assert!(role_failed_with(
        &failed_outcomes,
        "graph",
        "prediction",
        "normwise_limit"
    ));
    assert!(format_failures(&failed_outcomes).contains("phase01/graph/prediction"));
    assert!(failed_closure.contains("canonical TOL-001 failure"));
    assert!(failed_closure.contains("prediction"));
    assert!(missing_closure.contains("missing calibrated roles"));
    Ok(())
}
