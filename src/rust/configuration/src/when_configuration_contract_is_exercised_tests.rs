//! Behavior tests for configuration admission and canonical byte identities.

use rstest::rstest;

use super::serialization::{format_canonical_number, serialize_configuration};
use super::{
    AdmittedConfiguration, ConfigurationError, ConfigurationRecord, ExecutionConfiguration,
    ExecutionConfigurationValues, ModelConfiguration, ModelConfigurationValues, NumericDataType,
    OptimizerConfiguration, OptimizerVariant, configuration_sha256, parse_configuration,
    validate_configuration,
};

use crate::test_support::{GRAPH_ONLY, GRAPH_ONLY_SHA256, TRAINING, TRAINING_SHA256};

#[test]
fn should_match_retained_bytes_when_both_configuration_branches_are_admitted() {
    // Given: both canonical-reference configuration objects and authenticated identities.
    // When: Rust admits each complete closed branch.
    let graph =
        AdmittedConfiguration::admit(GRAPH_ONLY, GRAPH_ONLY.len() as u64, &GRAPH_ONLY_SHA256).map(
            |value| {
                (
                    value.optimizer_configuration().is_none(),
                    value.model_configuration().model_width(),
                    value.model_configuration().output_bias(),
                    value.serialize(),
                )
            },
        );
    let training = AdmittedConfiguration::admit(TRAINING, TRAINING.len() as u64, &TRAINING_SHA256)
        .map(|value| {
            (
                value
                    .optimizer_configuration()
                    .map(OptimizerConfiguration::optimizer_variant),
                value
                    .optimizer_configuration()
                    .map(OptimizerConfiguration::learning_rate)
                    .map(f32::to_bits),
                value
                    .execution_configuration()
                    .configuration_id()
                    .to_owned(),
                value.configuration_sha256().to_owned(),
                value.serialize(),
            )
        });
    // Then: typed values and byte-for-byte round trips match the retained witnesses.
    assert_eq!(graph, Ok((true, 64, true, Ok(GRAPH_ONLY.to_vec()))));
    assert_eq!(
        training,
        Ok((
            Some(OptimizerVariant::AdamW32),
            Some(0x3c23_d70a),
            String::from("scen001_adamw32_mse_biasless_fp32"),
            String::from(TRAINING_SHA256.as_str()),
            Ok(TRAINING.to_vec()),
        ))
    );
}

#[test]
fn should_materialize_values_when_parse_and_validate_are_invoked_independently() {
    // Given: authenticated canonical bytes retained independently from the caller's buffer.
    let mut caller_bytes = TRAINING.to_vec();
    let parsed = parse_configuration(&caller_bytes, caller_bytes.len() as u64, &TRAINING_SHA256);
    caller_bytes[0] = b'[';
    // When: semantic validation independently consumes only the opaque parsed candidate.
    let observed = parsed.and_then(validate_configuration);
    // Then: exact typed values materialize from the privately retained authenticated bytes.
    assert_eq!(
        observed
            .as_ref()
            .map(|record| record.model_configuration().model_width()),
        Ok(64)
    );
}

#[test]
fn should_preserve_authentication_syntax_and_semantic_refusal_boundaries() {
    // Given: one false outer identity, one authenticated noncanonical document, and one
    // authenticated canonical document whose batch size leaves the semantic domain.
    let false_count = TRAINING.len() as u64 + 1;
    let noncanonical = [GRAPH_ONLY, b"\n"].concat();
    let noncanonical_sha256 = configuration_sha256(&noncanonical);
    let semantic = replace(GRAPH_ONLY, "\"batch_size\":4", "\"batch_size\":0");
    let semantic_sha256 = configuration_sha256(&semantic);
    // When: authentication and canonical parsing run independently from validation.
    let authentication = parse_configuration(TRAINING, false_count, &TRAINING_SHA256);
    let syntax = parse_configuration(
        &noncanonical,
        noncanonical.len() as u64,
        &noncanonical_sha256,
    );
    let parsed_semantic = parse_configuration(&semantic, semantic.len() as u64, &semantic_sha256);
    assert!(parsed_semantic.is_ok());
    let semantic = parsed_semantic.and_then(validate_configuration);
    // Then: each boundary retains its exact typed refusal and semantic validation is deferred.
    assert!(matches!(
        authentication,
        Err(ConfigurationError::Authentication(_))
    ));
    assert!(matches!(syntax, Err(ConfigurationError::Syntax(_))));
    assert!(matches!(semantic, Err(ConfigurationError::Semantic(_))));
}

#[rstest]
#[case::wrong_type(replace(GRAPH_ONLY, "\"batch_size\":4", "\"batch_size\":true"))]
#[case::unknown_field(replace(
    GRAPH_ONLY,
    "\"model_width\":64,\"output_bias\":",
    "\"model_width\":64,\"mystery\":null,\"output_bias\":"
))]
#[case::branch_crossing(replace(
    GRAPH_ONLY,
    "\"optimizer_configuration\":null",
    "\"optimizer_configuration\":{\"optimizer_variant\":\"adamw32\"}"
))]
#[case::canonical_utf8(replace(GRAPH_ONLY, "\"device_id\":\"none\"", "\"device_id\":\"nøne\""))]
fn should_defer_closed_schema_and_typed_fields_until_validation(#[case] payload: Vec<u8>) {
    // Given: authenticated canonical JSON with a closed-schema or typed-value violation.
    let digest = configuration_sha256(&payload);
    // When: generic parsing completes before closed typed validation consumes the candidate.
    let parsed = parse_configuration(&payload, payload.len() as u64, &digest);
    assert!(parsed.is_ok());
    let validated = parsed.and_then(validate_configuration);
    // Then: parsing retains the opaque bytes and validation owns the semantic refusal.
    assert!(validated.is_err());
}

#[test]
fn should_reject_unknown_contract_identity_during_parsing() {
    // Given: authenticated canonical JSON naming an unsupported contract identity.
    let payload = replace(
        GRAPH_ONLY,
        "kamerton:configuration:1.0",
        "kamerton:configuration:2.0",
    );
    let digest = configuration_sha256(&payload);
    // When: current-contract dispatch executes at the parse boundary.
    let observed = parse_configuration(&payload, payload.len() as u64, &digest);
    // Then: no opaque candidate escapes an unknown contract identity.
    assert!(matches!(observed, Err(ConfigurationError::Semantic(_))));
}

#[rstest]
#[case::zero(f64::from_bits(0x0000_0000_0000_0000), "0")]
#[case::minus_zero(f64::from_bits(0x8000_0000_0000_0000), "0")]
#[case::minimum_positive(f64::from_bits(0x0000_0000_0000_0001), "5e-324")]
#[case::minimum_negative(f64::from_bits(0x8000_0000_0000_0001), "-5e-324")]
#[case::maximum_positive(f64::from_bits(0x7fef_ffff_ffff_ffff), "1.7976931348623157e+308")]
#[case::maximum_negative(f64::from_bits(0xffef_ffff_ffff_ffff), "-1.7976931348623157e+308")]
#[case::maximum_positive_integer(f64::from_bits(0x4340_0000_0000_0000), "9007199254740992")]
#[case::maximum_negative_integer(f64::from_bits(0xc340_0000_0000_0000), "-9007199254740992")]
#[case::extended_integer(f64::from_bits(0x4430_0000_0000_0000), "295147905179352830000")]
#[case::below_1e23(f64::from_bits(0x44b5_2d02_c7e1_4af5), "9.999999999999997e+22")]
#[case::exact_1e23(f64::from_bits(0x44b5_2d02_c7e1_4af6), "1e+23")]
#[case::above_1e23(f64::from_bits(0x44b5_2d02_c7e1_4af7), "1.0000000000000001e+23")]
#[case::below_upper_decimal_one(f64::from_bits(0x444b_1ae4_d6e2_ef4e), "999999999999999700000")]
#[case::below_upper_decimal_two(f64::from_bits(0x444b_1ae4_d6e2_ef4f), "999999999999999900000")]
#[case::upper_exponent_boundary(f64::from_bits(0x444b_1ae4_d6e2_ef50), "1e+21")]
#[case::below_lower_decimal(f64::from_bits(0x3eb0_c6f7_a0b5_ed8c), "9.999999999999997e-7")]
#[case::lower_decimal_boundary(f64::from_bits(0x3eb0_c6f7_a0b5_ed8d), "0.000001")]
#[case::fraction_rounding_two(f64::from_bits(0x41b3_de43_5555_5553), "333333333.3333332")]
#[case::fraction_rounding_quarter(f64::from_bits(0x41b3_de43_5555_5554), "333333333.33333325")]
#[case::fraction_rounding_three(f64::from_bits(0x41b3_de43_5555_5555), "333333333.3333333")]
#[case::fraction_rounding_four(f64::from_bits(0x41b3_de43_5555_5556), "333333333.3333334")]
#[case::fraction_rounding_tail(f64::from_bits(0x41b3_de43_5555_5557), "333333333.33333343")]
#[case::negative_fraction(f64::from_bits(0xbecb_f647_612f_3696), "-0.0000033333333333333333")]
#[case::round_to_even(f64::from_bits(0x4314_3ff3_c1cb_0959), "1424953923781206.2")]
#[case::ecmascript_midpoint_tie(f64::from_bits(0x42d7_5afe_2351_24e8), "102718312891539.62")]
#[case::below_2_neg25(f64::from_bits(0x3e5f_ffff_ffff_ffff), "2.980232238769531e-8")]
#[case::exact_2_neg25(f64::from_bits(0x3e60_0000_0000_0000), "2.9802322387695312e-8")]
#[case::above_2_neg25(f64::from_bits(0x3e60_0000_0000_0001), "2.980232238769532e-8")]
#[case::below_2_neg958(f64::from_bits(0x040f_ffff_ffff_ffff), "4.104536801298376e-289")]
#[case::exact_2_neg958(f64::from_bits(0x0410_0000_0000_0000), "4.1045368012983762e-289")]
#[case::above_2_neg958(f64::from_bits(0x0410_0000_0000_0001), "4.104536801298377e-289")]
fn should_match_text_when_rfc8785_number_is_formatted(#[case] value: f64, #[case] expected: &str) {
    // Given: one RFC boundary or independently Node-rendered adjacent-binade regression.
    // When: both closed adapters reach the one contracts-owned number writer.
    let observed = format_canonical_number(value);
    let protocol = kamerton_contracts::v1::canonicalize_protocol_json(
        &kamerton_contracts::v1::ProtocolJsonValue::Number(format!("{value:e}").into()),
    );
    // Then: it reproduces the independently supplied RFC 8785 / ECMAScript spelling.
    assert_eq!(observed.as_deref(), Ok(expected));
    assert_eq!(protocol.as_deref(), Ok(expected.as_bytes()));
}

#[rstest]
#[case::nan(f64::from_bits(0x7fff_ffff_ffff_ffff))]
#[case::infinity(f64::from_bits(0x7ff0_0000_0000_0000))]
fn should_reject_number_when_rfc8785_forbids_nonfinite_value(#[case] value: f64) {
    // Given: one nonfinite IEEE-754 row from RFC 8785 Appendix B.
    // When: each closed adapter receives the forbidden number.
    let observed = format_canonical_number(value);
    let protocol = kamerton_contracts::v1::canonicalize_protocol_json(
        &kamerton_contracts::v1::ProtocolJsonValue::Number(value.to_string().into()),
    );
    // Then: the forbidden value cannot acquire a JSON spelling.
    assert!(matches!(observed, Err(ConfigurationError::Semantic(_))));
    assert_eq!(
        protocol,
        Err(kamerton_contracts::v1::ProtocolJsonError::InvalidNumber)
    );
}

#[test]
fn should_emit_and_read_exact_bytes_when_ecmascript_midpoint_tie_is_serialized() {
    // Given: a valid configuration whose epsilon exercises an ECMAScript midpoint tie.
    let model = ModelConfiguration::new(ModelConfigurationValues {
        input_width: 1,
        model_width: 1,
        intermediate_width: 1,
        block_count: 1,
        output_width: 1,
        output_bias: false,
        rms_epsilon: f64::from_bits(0x42d7_5afe_2351_24e8),
    });
    let execution = ExecutionConfiguration::new(execution_values(NumericDataType::Float32));
    // When: serialized bytes are admitted and the typed configuration is serialized again.
    let observed = model.and_then(|model| {
        execution.and_then(|execution| {
            let record = ConfigurationRecord::new(model, None, execution, None);
            serialize_configuration(&record).and_then(|bytes| {
                let digest = configuration_sha256(&bytes);
                AdmittedConfiguration::admit(&bytes, bytes.len() as u64, &digest).and_then(
                    |admitted| {
                        admitted.serialize().map(|second| {
                            (bytes, second, admitted.model_configuration().rms_epsilon())
                        })
                    },
                )
            })
        })
    });
    // Then: the sole canonical decimal spelling and original binary64 value survive exactly.
    assert!(matches!(
        observed,
        Ok((ref bytes, ref second, value))
            if String::from_utf8_lossy(bytes)
                .contains("\"rms_epsilon\":102718312891539.62")
                && bytes == second
                && value.to_bits() == 0x42d7_5afe_2351_24e8
    ));
}

#[rstest]
#[case::byte_count(TRAINING.len() as u64 + 1, &TRAINING_SHA256)]
#[case::uppercase_digest(TRAINING.len() as u64,
    "45767F7025D5DFA16999E5834577A336666C7406E3246CA5E37AAC1FD3D73731")]
#[case::digest_mismatch(TRAINING.len() as u64,
    "05767f7025d5dfa16999e5834577a336666c7406e3246ca5e37aac1fd3d73731")]
fn should_reject_payload_when_outer_identity_is_invalid(
    #[case] expected_byte_count: u64,
    #[case] expected_sha256: &str,
) {
    // Given: one valid payload with one false containing-boundary identity fact.
    // When: authentication runs before parsing.
    let observed = AdmittedConfiguration::admit(TRAINING, expected_byte_count, expected_sha256);
    // Then: no typed configuration escapes the failed identity boundary.
    assert!(matches!(
        observed,
        Err(ConfigurationError::Authentication(_))
    ));
}

#[rstest]
#[case::trailing_newline([GRAPH_ONLY, b"\n"].concat())]
#[case::duplicate_field(replace(
    GRAPH_ONLY,
    "{\"contract_id\":",
    "{\"contract_id\":\"kamerton:configuration:1.0\",\"contract_id\":"
))]
#[case::branch_crossing(replace(
    GRAPH_ONLY,
    "\"optimizer_configuration\":null",
    "\"optimizer_configuration\":{\"optimizer_variant\":\"adamw32\"}"
))]
#[case::noncanonical_number(replace(GRAPH_ONLY, "9.5367431640625e-7", "0.00000095367431640625"))]
#[case::nested_duplicate(replace(
    GRAPH_ONLY,
    "\"model_width\":64,\"output_bias\":",
    "\"model_width\":64,\"nested\":{\"a\":null,\"a\":null},\"output_bias\":"
))]
#[case::unsafe_integer(replace(
    GRAPH_ONLY,
    "\"rms_epsilon\":9.5367431640625e-7",
    "\"rms_epsilon\":9007199254740992"
))]
#[case::noncanonical_unicode_escape(replace(
    GRAPH_ONLY,
    "\"device_id\":\"none\"",
    "\"device_id\":\"\\u006eone\""
))]
#[case::utf8(vec![0xff])]
#[case::byte_order_mark(vec![0xef, 0xbb, 0xbf, b'{', b'}'])]
fn should_reject_payload_when_canonical_json_or_schema_is_invalid(#[case] payload: Vec<u8>) {
    // Given: honestly reauthenticated bytes containing one syntax or closure violation.
    let digest = configuration_sha256(&payload);
    // When: complete admission reaches strict canonical parsing.
    let observed = AdmittedConfiguration::admit(&payload, payload.len() as u64, &digest);
    // Then: no syntactic configuration candidate is admitted.
    assert!(observed.is_err());
}

#[test]
fn should_apply_utf16_order_when_non_bmp_member_precedes_bmp_member() {
    // Given: canonical and reversed member orders that differ under scalar and UTF-16 ordering.
    let canonical =
        "{\"contract_id\":\"kamerton:configuration:1.0\",\"\u{10000}\":null,\"\u{e000}\":null}"
            .as_bytes();
    let reversed =
        "{\"contract_id\":\"kamerton:configuration:1.0\",\"\u{e000}\":null,\"\u{10000}\":null}"
            .as_bytes();
    // When: generic canonical parsing compares decoded names as UTF-16 code units.
    let canonical_observed = parse_configuration(
        canonical,
        canonical.len() as u64,
        &configuration_sha256(canonical),
    );
    let reversed_observed = parse_configuration(
        reversed,
        reversed.len() as u64,
        &configuration_sha256(reversed),
    );
    let writer_observed = kamerton_contracts::v1::parse_json(reversed)
        .map(|value| kamerton_contracts::v1::canonicalize_protocol_json(&value));
    // Then: only the RFC 8785 UTF-16 ordering is accepted, and the shared writer
    // produces those same retained canonical bytes from independently unordered members.
    assert!(matches!(writer_observed, Ok(Ok(ref bytes)) if bytes == canonical));
    assert!(canonical_observed.is_ok());
    assert!(matches!(
        reversed_observed,
        Err(ConfigurationError::Syntax(_))
    ));
}

#[test]
fn should_reject_document_when_json_depth_exceeds_resource_bound() {
    // Given: one authenticated object whose unknown value exceeds the fixed nesting bound.
    let open = "[".repeat(129);
    let close = "]".repeat(129);
    let payload =
        format!("{{\"contract_id\":\"kamerton:configuration:1.0\",\"probe\":{open}null{close}}}")
            .into_bytes();
    let digest = configuration_sha256(&payload);
    // When: generic parsing walks the nested value.
    let observed = parse_configuration(&payload, payload.len() as u64, &digest);
    // Then: the parser refuses before unbounded recursion is possible.
    assert!(matches!(observed, Err(ConfigurationError::Syntax(_))));
}

#[test]
fn should_finish_within_resource_budget_when_utf8_document_is_large() {
    // Given: a canonical half-megabyte string that amplifies suffix-revalidation defects.
    let probe = "ø".repeat(262_144);
    let payload =
        format!("{{\"contract_id\":\"kamerton:configuration:1.0\",\"probe\":\"{probe}\"}}")
            .into_bytes();
    let byte_count = payload.len() as u64;
    let digest = configuration_sha256(&payload);
    let (sender, receiver) = std::sync::mpsc::channel();
    // When: parsing runs on a worker with a deliberately generous linear-time budget.
    let worker = std::thread::spawn(move || {
        let accepted = parse_configuration(&payload, byte_count, &digest).is_ok();
        let _ = sender.send(accepted);
    });
    let observed = receiver.recv_timeout(std::time::Duration::from_secs(5));
    // Then: parsing the valid input must finish within the timeout.
    assert_eq!(observed, Ok(true));
    assert!(worker.join().is_ok());
}

#[test]
fn should_reject_configuration_when_typed_value_leaves_closed_domain() {
    // Given: overflowing model dimensions, an invalid master dtype, and invalid optimizer decay.
    let model_values = ModelConfigurationValues {
        input_width: i32::MAX,
        model_width: i32::MAX,
        intermediate_width: i32::MAX,
        block_count: 100_000_000,
        output_width: i32::MAX,
        output_bias: true,
        rms_epsilon: 1.0e-6,
    };
    let execution_values = execution_values(NumericDataType::Float64);
    // When: each typed constructor validates its complete cross-field law.
    let model = ModelConfiguration::new(model_values);
    let execution = ExecutionConfiguration::new(execution_values);
    let optimizer =
        OptimizerConfiguration::new(OptimizerVariant::AdamW32, 0.5, 0.9, 0.999, 1.0e-8, 2.0);
    // Then: all three invalid candidates are refused before records exist.
    assert!(model.is_err());
    assert!(execution.is_err());
    assert!(optimizer.is_err());
}

#[test]
fn should_preserve_authenticated_value_when_caller_mutates_its_buffers() {
    // Given: one admitted configuration and a caller-owned input copy.
    let mut input = TRAINING.to_vec();
    let admitted = AdmittedConfiguration::admit(&input, input.len() as u64, &TRAINING_SHA256);
    // When: the caller mutates its input and one independently returned serialization.
    input[0] = b'[';
    let observed = admitted.and_then(|value| {
        value.serialize().and_then(|mut first| {
            first[0] = b'[';
            value.serialize()
        })
    });
    // Then: fresh bytes still reproduce the immutable authenticated value.
    assert_eq!(observed.as_deref(), Ok(TRAINING));
}

#[test]
fn should_match_known_digest_when_sha256_boundary_executes() {
    // Given: the published three-byte SHA-256 known-answer input.
    // When: the configuration-owned dependency-free digest route executes.
    let observed = configuration_sha256(b"abc");
    // Then: the digest matches the published lowercase identity exactly.
    assert_eq!(
        observed,
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
}

fn replace(source: &[u8], before: &str, after: &str) -> Vec<u8> {
    String::from_utf8_lossy(source)
        .replacen(before, after, 1)
        .into_bytes()
}

fn execution_values(master_data_type: NumericDataType) -> ExecutionConfigurationValues {
    ExecutionConfigurationValues {
        engine_id: String::from("none"),
        backend_id: String::from("none"),
        provider_id: String::from("none"),
        configuration_id: String::from("case"),

        target_id: String::from("none"),
        device_id: String::from("none"),
        master_data_type,
        compute_data_type: NumericDataType::Float32,
        accumulation_data_type: NumericDataType::Float32,
        storage_data_type: NumericDataType::Float32,
        materialization_permission: String::from("none"),
    }
}
