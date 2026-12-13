//! Envelope layout, malformed-envelope refusal and one real request through the envelope.

use std::error::Error;

use kamerton_cryptography::sha256_hex;
use rstest::rstest;

use super::memory_envelope::{
    EnvelopeError, MAGIC, MESSAGE_ENTRY, decode_request, decode_result, encode_request,
    execute_envelope,
};

const SEED: &[u8] = br#"{"parameter_seed":"0x0000000000000123"}"#;
/// A graph-only fp32 init request; the seed's byte count and digest are substituted.
const GRAPH_ONLY_INIT: &str = r#"{"allow_substitution":false,"configuration":{"contract_id":"kamerton:configuration:1.0","execution_configuration":{"accumulation_dtype":"fp32","backend_id":"cpu_scalar","compute_dtype":"fp32","configuration_id":"rust_educational_cpu_scalar_fp32","device_id":"host_cpu","engine_id":"rust_educational","master_dtype":"fp32","materialization_permission":"forbid","provider_id":"project_owned_scalar","storage_dtype":"fp32","target_id":"cpu"},"model_configuration":{"block_count":1,"input_width":2,"intermediate_width":3,"model_width":2,"output_bias":true,"output_width":2,"rms_epsilon":9.5367431640625e-7},"optimizer_configuration":null,"workload_configuration":null},"contract_id":"kamerton:engine_protocol:1.0","expected_outputs":[{"contract_id":"kamerton:tensorpack:1.0","media_type":"application/vnd.kamerton.tensorpack.v1","name":"initial_parameters","path":"outputs/initial_parameters.bin"},{"contract_id":"kamerton:initialization:1.0","media_type":"application/json","name":"initialization_record","path":"outputs/initialization_record.bin"}],"inputs":[{"byte_count":"SEED_BYTE_COUNT","contract_id":"kamerton:engine_protocol:1.0","media_type":"application/json","name":"initialization_input","path":"initialization_input.bin","sha256":"SEED_SHA256"}],"output_directory":"outputs","request_id":"envelope-init","requested_execution":{"accumulation_dtype":"fp32","backend_id":"cpu_scalar","compute_dtype":"fp32","configuration_id":"rust_educational_cpu_scalar_fp32","device_id":"host_cpu","engine_id":"rust_educational","master_dtype":"fp32","materialization_permission":"forbid","provider_id":"project_owned_scalar","storage_dtype":"fp32","target_id":"cpu"},"verb":"init"}"#;

#[test]
fn should_return_the_same_entries_when_a_request_envelope_round_trips() -> Result<(), Box<dyn Error>>
{
    // Given: one request JSON and two named inputs, one of them empty.
    let inputs: [(&str, &[u8]); 2] = [("parameters", b"\x00\x01\x02"), ("target", b"")];

    // When: the request envelope is encoded and decoded.
    let bytes = encode_request(b"{}", &inputs)?;
    let decoded = decode_request(&bytes)?;

    // Then: the request and every input return unchanged and in order.
    assert_eq!(decoded.request(), b"{}");
    assert_eq!(decoded.inputs(), inputs);
    Ok(())
}

#[rstest]
#[case::empty("empty")]
#[case::other_identity("other_identity")]
#[case::truncated_entry("truncated_entry")]
#[case::trailing_byte("trailing_byte")]
#[case::first_entry_not_request("first_entry_not_request")]
#[case::name_not_utf8("name_not_utf8")]
fn should_refuse_request_envelope_when_bytes_leave_the_layout(
    #[case] defect: &str,
) -> Result<(), Box<dyn Error>> {
    // Given: one valid request envelope with exactly one adjacent defect.
    let valid = encode_request(b"{}", &[("input", b"abc")])?;
    let bytes = match defect {
        "empty" => Vec::new(),
        "other_identity" => [b"kamerton_wasm_v2".as_slice(), &valid[MAGIC.len()..]].concat(),
        "truncated_entry" => valid[..valid.len() - 1].to_vec(),
        "trailing_byte" => [valid.as_slice(), &[0]].concat(),
        "first_entry_not_request" => encode_request(b"{}", &[])?
            .into_iter()
            .enumerate()
            .map(|(index, byte)| if index == MAGIC.len() + 8 { b'R' } else { byte })
            .collect(),
        "name_not_utf8" => valid
            .iter()
            .enumerate()
            .map(|(index, byte)| {
                if index == MAGIC.len() + 8 {
                    0xff
                } else {
                    *byte
                }
            })
            .collect(),
        other => return Err(format!("unknown defect {other}").into()),
    };

    // When: the request envelope is decoded.
    let observed = decode_request(&bytes);

    // Then: it is refused.
    assert!(observed.is_err(), "{defect}");
    Ok(())
}

#[test]
fn should_answer_with_the_format_exit_code_when_the_request_envelope_is_malformed()
-> Result<(), Box<dyn Error>> {
    // Given: bytes that are not a request envelope.
    let bytes = b"not an envelope";

    // When: the entry executes them.
    let result = execute_envelope(bytes);

    // Then: the result envelope carries exit code 4 and one explanation entry.
    let decoded = decode_result(&result)?;
    assert_eq!(decoded.exit_code(), 4);
    assert_eq!(decoded.entries().len(), 1);
    assert_eq!(decoded.entries()[0].0, MESSAGE_ENTRY);
    Ok(())
}

#[test]
fn should_return_the_declared_outputs_when_the_envelope_carries_a_graph_only_init()
-> Result<(), Box<dyn Error>> {
    // Given: a graph-only init request and its seed in one request envelope.
    let request = GRAPH_ONLY_INIT
        .replace("SEED_BYTE_COUNT", &SEED.len().to_string())
        .replace("SEED_SHA256", &sha256_hex(SEED));
    let bytes = encode_request(request.as_bytes(), &[("initialization_input", SEED)])?;

    // When: the entry executes the envelope.
    let result = execute_envelope(&bytes);

    // Then: it succeeds with both declared outputs, in declaration order and nonempty.
    let decoded = decode_result(&result)?;
    assert_eq!(decoded.exit_code(), 0);
    let names = decoded
        .entries()
        .iter()
        .map(|(name, _)| *name)
        .collect::<Vec<_>>();
    assert_eq!(names, ["initial_parameters", "initialization_record"]);
    assert!(decoded.entries().iter().all(|(_, bytes)| !bytes.is_empty()));
    Ok(())
}

#[test]
fn should_describe_the_layout_defect_when_an_envelope_error_is_reported() {
    // Given: a reader-level refusal.
    let error = decode_request(b"short").err();

    // When: its explanation is read.
    let message = error.map(EnvelopeError::message);

    // Then: it names the truncation rather than an empty or generic text.
    assert_eq!(message, Some("the envelope ends inside an entry"));
}
