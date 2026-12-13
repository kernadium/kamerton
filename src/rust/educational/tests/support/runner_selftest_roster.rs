//! Independent roster expectations and unresolved numerical evidence assertions.

use super::request_for_mode;
use kamerton_contracts::v1::{
    canonicalize_protocol_json, expand_selftest_roster, request_schema::parse_request_envelope,
};
use kamerton_cryptography::sha256_hex;
use kamerton_runner_support::{
    retained_array as array, retained_field as field, retained_json as json, retained_text as text,
};
use std::error::Error;

pub(super) fn require_unresolved_numerical(
    row: &kamerton_contracts::v1::ProtocolJsonValue,
    mode: &str,
) -> Result<(), Box<dyn Error>> {
    let fixture = text(field(row, "fixture_id")?)?;
    let graph = fixture.starts_with("graph_case1a_forward_backward__");
    assert!(graph || fixture.starts_with("optimizer_apply_kat__"));
    assert_eq!(text(field(row, "verdict")?)?, "failed");
    let packs = if graph { 2 } else { 16 };
    assert_eq!(array(field(row, "expected_identity")?)?.len(), packs);
    assert_eq!(array(field(row, "observed_identity")?)?.len(), packs);
    let comparison = field(row, "comparison_evidence")?;
    let results = field(comparison, "results")?;
    assert_eq!(array(results)?.len(), if graph { 2 } else { 8 });
    for result in array(results)? {
        assert_eq!(text(field(result, "status")?)?, "no_evidence");
        assert_eq!(
            text(field(result, "reason_id")?)?,
            "unresolved_elementary_function_envelope"
        );
        assert!(!array(field(result, "detail_ids")?)?.is_empty());
    }
    println!(
        "RUST_EDUCATIONAL_SHIPPING_SELFTEST mode={mode} fixture={fixture} results={}",
        String::from_utf8(canonicalize_protocol_json(results)?)?
    );
    Ok(())
}

pub(super) fn expected_declared_roster_sha256() -> Result<String, Box<dyn Error>> {
    // Inputs are current fixture data and independently authored test routes, not a process result
    // or the engine's roster getter. Shared representation expansion is not a numerical oracle.
    let inventory = json(kamerton_contracts::v1::SELFTEST_BUILD_INVENTORY)?;
    let mut executions = Vec::new();
    for mode in ["bf16", "fp32"] {
        let request =
            kamerton_contracts::v1::parse_json(request_for_mode("selftest", "", mode).as_bytes())?;
        executions.push(
            parse_request_envelope(request)?
                .requested_execution()
                .clone(),
        );
    }
    let roster = expand_selftest_roster(&inventory, &executions)?;
    assert_eq!(array(&json(&roster)?)?.len(), 8);
    Ok(sha256_hex(&roster))
}
