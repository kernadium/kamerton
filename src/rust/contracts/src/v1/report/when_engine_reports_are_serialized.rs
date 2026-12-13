//! Behavior tests for closed engine-report DTOs and serialization.

use super::*;
use crate::v1::{
    ENGINE_PROTOCOL_CONTRACT_ID, ProtocolJsonValue, educational_fp32_execution as execution,
};
use std::error::Error;

#[test]
fn should_serialize_exact_closed_envelope_when_report_is_composed() -> Result<(), Box<dyn Error>> {
    // Given: One successful report with noncanonical provenance member order.
    let report = EngineReport::new(EngineReportValues {
        contract_id: ENGINE_PROTOCOL_CONTRACT_ID.into(),
        request_id: "request-1".into(),
        request_sha256: "0".repeat(64).into_boxed_str(),
        verb: "selftest".into(),
        status: SUCCESS_STATUS.into(),
        exit_code: SUCCESS_EXIT_CODE,
        requested_execution: execution(),
        resolved_execution: execution(),
        inputs: Box::new([]),
        outputs: Box::new([]),
        refusal: None,
        error: None,
        capabilities: None,
        provenance: ProtocolJsonValue::Object(
            vec![
                ("z".into(), ProtocolJsonValue::String("€".into())),
                ("a".into(), ProtocolJsonValue::Number("1.0".into())),
            ]
            .into_boxed_slice(),
        ),
    });

    // When: The report serializer emits its exact protocol bytes.
    let serialized = serialize_report(&report)?;
    let json = std::str::from_utf8(&serialized)?;

    // Then: RFC 8785 ordering, null payloads, and canonical provenance are present.
    assert!(json.starts_with("{\"capabilities\":null,\"contract_id\":"));
    assert!(json.contains("\"provenance\":{\"a\":1,\"z\":\"€\"}"));
    assert!(json.contains("\"refusal\":null"));
    assert!(json.ends_with("\"verb\":\"selftest\"}"));
    Ok(())
}

#[test]
fn should_refuse_error_when_reached_route_affinity_is_invalid() {
    // Given: A generic error carrying a reached route and an unfinished error omitting one.
    let unexpected = ProtocolError::new("test_error", "failed", Some("route".into()));
    let missing = ProtocolError::new(OPERATION_NOT_IMPLEMENTED_REASON_CODE, "unfinished", None);

    // When: Each invalid error result is inspected.
    let unexpected_code = unexpected.as_ref().err().map(ReportContractError::code);
    let missing_code = missing.as_ref().err().map(ReportContractError::code);

    // Then: Both invalid payload shapes are rejected.
    assert_eq!(unexpected_code, Some("unexpected_reached_route"));
    assert_eq!(missing_code, Some("missing_reached_route"));
}
