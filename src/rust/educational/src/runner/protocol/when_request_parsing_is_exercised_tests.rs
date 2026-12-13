use kamerton_contracts::v1::ProtocolJsonValue;
use rstest::rstest;

use super::super::{MAXIMUM_REQUEST_BYTE_COUNT, RequestParseFailureClass, parse_request};

const VALID_REQUEST: &str = r#"{"contract_id":"kamerton:engine_protocol:1.0","request_id":"request-1","verb":"forward","output_directory":"outputs","requested_execution":{"engine_id":"rust_educational","backend_id":"cpu_scalar","provider_id":"project_owned_scalar","configuration_id":"rust_educational_cpu_scalar_fp32","target_id":"cpu","device_id":"host_cpu","master_dtype":"fp32","compute_dtype":"fp32","accumulation_dtype":"fp32","storage_dtype":"fp32","materialization_permission":"forbid"},"allow_substitution":false,"configuration":{"note":"\u20ac","threshold":1.0},"inputs":[{"name":"input","contract_id":"kamerton:test_input:1.0","media_type":"application/octet-stream","path":"input.bin","byte_count":"3","sha256":"0000000000000000000000000000000000000000000000000000000000000000"}],"expected_outputs":[{"name":"result","contract_id":"kamerton:test_result:1.0","media_type":"application/json","path":"outputs/result.json"}]}"#;

#[test]
fn should_retain_owned_closed_request_when_valid_json_is_parsed() {
    // Given: a complete request with nested execution, configuration, input, and output records.
    let mut bytes = VALID_REQUEST.as_bytes().to_vec();

    // When: the runner parses the request and the caller then mutates its source bytes.
    let observed = parse_request(&bytes);
    bytes.fill(b' ');

    // Then: the shared DTO retains every parsed value independently of caller storage.
    assert_eq!(
        observed.as_ref().map(|request| (
            request.request_id(),
            request.verb(),
            request.requested_execution().provider_id(),
            request.inputs()[0].byte_count(),
            request.expected_outputs()[0].path(),
        )),
        Ok((
            "request-1",
            "forward",
            "project_owned_scalar",
            "3",
            "outputs/result.json",
        ))
    );
    let note = observed
        .as_ref()
        .ok()
        .and_then(|request| request.configuration().object_members())
        .and_then(|members| members.first())
        .and_then(|(name, value)| match value {
            ProtocolJsonValue::String(value) => Some((name.as_ref(), value.as_ref())),
            _ => None,
        });
    assert_eq!(note, Some(("note", "€")));
}

#[test]
fn should_accept_member_reordering_when_json_schema_is_unchanged() {
    // Given: the valid request with whitespace and reversed top-level member order.
    let bytes = reordered_request().into_bytes();

    // When: the runner parses semantic JSON rather than requiring canonical input spelling.
    let observed = parse_request(&bytes);

    // Then: the closed DTO retains the same request and execution identities.
    assert_eq!(
        observed.as_ref().map(|request| (
            request.contract_id(),
            request.requested_execution().engine_id(),
            request.allow_substitution(),
        )),
        Ok(("kamerton:engine_protocol:1.0", "rust_educational", false,))
    );
}

#[rstest]
#[case::empty(Vec::new())]
#[case::oversized(vec![b' '; MAXIMUM_REQUEST_BYTE_COUNT + 1])]
#[case::byte_order_mark(with_byte_order_mark())]
#[case::invalid_utf8(vec![0xff])]
#[case::trailing_bytes(format!("{VALID_REQUEST}x").into_bytes())]
#[case::trailing_comma(VALID_REQUEST.replace("\"expected_outputs\":[", "\"unexpected\":0,\"expected_outputs\":[").replace("}]}", "}],}").into_bytes())]
#[case::comment(VALID_REQUEST.replace("{\"contract_id\"", "{/*comment*/\"contract_id\"").into_bytes())]
#[case::nonfinite(VALID_REQUEST.replace("1.0", "NaN").into_bytes())]
#[case::binary64_overflow(VALID_REQUEST.replace("\"threshold\":1.0", "\"threshold\":1e9999").into_bytes())]
#[case::duplicate_top_level(VALID_REQUEST.replace("\"request_id\":\"request-1\"", "\"request_id\":\"request-1\",\"request_id\":\"request-2\"").into_bytes())]
#[case::duplicate_decoded_nested(VALID_REQUEST.replace("\"engine_id\":\"rust_educational\"", "\"engine_id\":\"rust_educational\",\"engine_\\u0069d\":\"other\"").into_bytes())]
#[case::excessive_depth(excessively_nested_request())]
fn should_return_format_failure_when_json_bytes_are_not_admitted(#[case] bytes: Vec<u8>) {
    // Given: one adjacent malformed or resource-exceeding request-byte mutation.

    // When: the runner parses the exact presented bytes.
    let observed = parse_request(&bytes);

    // Then: the mutation is classified as an I/O-or-format failure.
    assert_eq!(
        observed.map(|_| ()).map_err(|error| error.failure_class()),
        Err(RequestParseFailureClass::IoOrFormat)
    );
}

#[rstest]
#[case::unknown_top_level(VALID_REQUEST.replace("\"expected_outputs\":[", "\"unknown\":true,\"expected_outputs\":[").into_bytes())]
#[case::unknown_execution(VALID_REQUEST.replace("\"engine_id\":", "\"unknown\":true,\"engine_id\":").into_bytes())]
#[case::unknown_input(VALID_REQUEST.replace("\"byte_count\":\"3\"", "\"unknown\":true,\"byte_count\":\"3\"").into_bytes())]
#[case::unknown_output(VALID_REQUEST.replace("\"name\":\"result\"", "\"unknown\":true,\"name\":\"result\"").into_bytes())]
#[case::missing_required(VALID_REQUEST.replace("\"allow_substitution\":false,", "").into_bytes())]
#[case::wrong_scalar_type(VALID_REQUEST.replace("\"request_id\":\"request-1\"", "\"request_id\":1").into_bytes())]
#[case::wrong_collection_type(VALID_REQUEST.replace("\"inputs\":[{", "\"inputs\":{").replace("}],\"expected_outputs\"", "},\"expected_outputs\"").into_bytes())]
#[case::null_collection_item(VALID_REQUEST.replace("\"inputs\":[{\"name\":\"input\"", "\"inputs\":[null,{\"name\":\"input\"").into_bytes())]
fn should_return_schema_failure_when_closed_shape_is_violated(#[case] bytes: Vec<u8>) {
    // Given: one well-formed JSON mutation of the closed request schema.

    // When: the runner projects the JSON value into shared protocol DTOs.
    let observed = parse_request(&bytes);

    // Then: the mutation is classified as a usage-or-configuration failure.
    assert_eq!(
        observed.map(|_| ()).map_err(|error| error.failure_class()),
        Err(RequestParseFailureClass::UsageOrConfiguration)
    );
}

#[test]
fn should_defer_semantic_validation_when_envelope_shape_is_valid() {
    // Given: a structurally complete request carrying deliberately unsupported semantic strings.
    let bytes = VALID_REQUEST
        .replace("kamerton:engine_protocol:1.0", "unsupported:protocol:9")
        .replace("\"request-1\"", "\"Request!\"")
        .replace("\"forward\"", "\"unknown-verb\"")
        .replace(
            "0000000000000000000000000000000000000000000000000000000000000000",
            "not-a-digest",
        )
        .into_bytes();

    // When: only the parse-request operation authenticates syntax and schema.
    let observed = parse_request(&bytes);

    // Then: later runner admission retains sole ownership of semantic refusal.
    assert_eq!(
        observed.as_ref().map(|request| (
            request.contract_id(),
            request.request_id(),
            request.verb(),
            request.inputs()[0].sha256(),
        )),
        Ok((
            "unsupported:protocol:9",
            "Request!",
            "unknown-verb",
            "not-a-digest",
        ))
    );
}

fn with_byte_order_mark() -> Vec<u8> {
    let mut bytes = vec![0xef, 0xbb, 0xbf];
    bytes.extend_from_slice(VALID_REQUEST.as_bytes());
    bytes
}

fn excessively_nested_request() -> Vec<u8> {
    let nested = format!("{}0{}", "[".repeat(64), "]".repeat(64));
    VALID_REQUEST
        .replace("{\"note\":\"\\u20ac\",\"threshold\":1.0}", &nested)
        .into_bytes()
}

fn reordered_request() -> String {
    r#"{
        "expected_outputs": [],
        "inputs": [],
        "configuration": null,
        "allow_substitution": false,
        "requested_execution": {
            "materialization_permission": "forbid", "storage_dtype": "fp32",
            "accumulation_dtype": "fp32", "compute_dtype": "fp32", "master_dtype": "fp32",
            "device_id": "host_cpu", "target_id": "cpu",
            "configuration_id": "rust_educational_cpu_scalar_fp32",
            "provider_id": "project_owned_scalar", "backend_id": "cpu_scalar",
            "engine_id": "rust_educational"
        },
        "output_directory": "outputs", "verb": "selftest", "request_id": "request-1",
        "contract_id": "kamerton:engine_protocol:1.0"
    }"#
    .to_owned()
}
