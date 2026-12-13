//! Configuration admission controls over actual current suite and authored oracle bytes.
//!
//! Golden fixture copies are compared with their current suite roles by these ordinary tests.
//! Oracle bytes match the current ConfigurationCodecTestData payload construction;
//! their exact length/digest identities describe those bytes, not stale source constants.

use super::test_support::golden_configuration::{
    ADAMW32_CROSS_ENTROPY, ADAMW32_MSE, ADVERSARIAL, BENIGN_CROSS_ENTROPY, BENIGN_MSE,
    HYBRID_CROSS_ENTROPY,
};
use rstest::rstest;

use super::{
    AdmittedConfiguration, ConfigurationError, OptimizerConfiguration, OptimizerVariant,
    configuration_sha256,
};

#[rstest]
#[case::adversarial(ADVERSARIAL, "1-adv")]
#[case::adamw32_mse(ADAMW32_MSE, "2a")]
#[case::adamw32_cross_entropy(ADAMW32_CROSS_ENTROPY, "2b")]
#[case::hybrid_cross_entropy(HYBRID_CROSS_ENTROPY, "3")]
#[case::benign_mse(BENIGN_MSE, "1a")]
#[case::benign_cross_entropy(BENIGN_CROSS_ENTROPY, "1b")]
fn should_match_the_current_golden_when_a_configuration_fixture_is_copied(
    #[case] payload: &str,
    #[case] roster: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    // Given: a fixture copy and its semantic current-suite role, not a stored digest pin.
    let repository = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..");
    // When: the ordinary test reads the independently retained current-suite golden bytes.
    let expected = kamerton_runner_support::read_current_golden_artifact(
        &repository,
        roster,
        "fp32",
        "configuration",
    )?;
    // Then: a changed copy cannot silently stand in for the current golden configuration.
    assert_eq!(payload.as_bytes(), expected);
    Ok(())
}

crate::configuration_codec_contract_tests!(AdmittedConfiguration::admit, configuration_sha256);

enum ConfigurationMutation {
    ReplaceInBenign(&'static str, &'static str),
    ReplaceInTraining(&'static str, &'static str),
    TruncatedEscape,
    UnescapedControlCharacter,
    AppendToBenign(&'static str),
    Raw(&'static str),
}

impl ConfigurationMutation {
    fn build(self) -> Result<Vec<u8>, &'static str> {
        match self {
            Self::ReplaceInBenign(target, replacement) => {
                if !BENIGN_MSE.contains(target) {
                    return Err("benign golden configuration does not contain target text");
                }
                Ok(BENIGN_MSE.replacen(target, replacement, 1).into_bytes())
            }
            Self::ReplaceInTraining(target, replacement) => {
                if !ADAMW32_MSE.contains(target) {
                    return Err("training golden configuration does not contain target text");
                }
                Ok(ADAMW32_MSE.replacen(target, replacement, 1).into_bytes())
            }
            Self::TruncatedEscape => {
                let prefix = BENIGN_MSE
                    .strip_suffix("\"}}")
                    .ok_or("benign golden configuration suffix differs")?;
                let mut bytes = prefix.as_bytes().to_vec();
                bytes.push(0x5c);
                Ok(bytes)
            }
            Self::UnescapedControlCharacter => {
                let target = "scen001_benign_mse_output_bias_fp32";
                if !BENIGN_MSE.contains(target) {
                    return Err("benign golden configuration does not contain target text");
                }
                let control = char::from(0x01).to_string();
                Ok(BENIGN_MSE.replacen(target, &control, 1).into_bytes())
            }
            Self::AppendToBenign(suffix) => Ok(format!("{BENIGN_MSE}{suffix}").into_bytes()),
            Self::Raw(document) => Ok(document.as_bytes().to_vec()),
        }
    }
}

fn admit_bytes(bytes: &[u8]) -> Result<AdmittedConfiguration, ConfigurationError> {
    let digest = configuration_sha256(bytes);
    let byte_count = u64::try_from(bytes.len()).unwrap_or(u64::MAX);
    AdmittedConfiguration::admit(bytes, byte_count, &digest)
}

#[rstest]
#[case::unterminated_string(
    ConfigurationMutation::ReplaceInBenign("\"mean_squared_error\"}}", "\"mean_squared_error"),
    ConfigurationError::Syntax("configuration contains an unterminated string")
)]
#[case::truncated_escape(
    ConfigurationMutation::TruncatedEscape,
    ConfigurationError::Syntax("configuration string has a truncated escape")
)]
#[case::noncanonical_unicode_escape(
    ConfigurationMutation::ReplaceInBenign("scen001_benign_mse_output_bias_fp32", r"\u0041"),
    ConfigurationError::Syntax("configuration string escape is not RFC 8785 canonical")
)]
#[case::uppercase_unicode_control_escape(
    ConfigurationMutation::ReplaceInBenign("scen001_benign_mse_output_bias_fp32", r"\u000B"),
    ConfigurationError::Syntax("configuration string escape is not RFC 8785 canonical")
)]
#[case::named_control_unicode_escape(
    ConfigurationMutation::ReplaceInBenign("scen001_benign_mse_output_bias_fp32", r"\u000a"),
    ConfigurationError::Syntax("configuration string escape is not RFC 8785 canonical")
)]
#[case::invalid_escape_letter(
    ConfigurationMutation::ReplaceInBenign("scen001_benign_mse_output_bias_fp32", r"\x"),
    ConfigurationError::Syntax("configuration string escape is not RFC 8785 canonical")
)]
#[case::unescaped_control_character(
    ConfigurationMutation::UnescapedControlCharacter,
    ConfigurationError::Syntax("configuration string contains an unescaped control character")
)]
#[case::trailing_bytes(
    ConfigurationMutation::AppendToBenign(" "),
    ConfigurationError::Syntax("configuration has trailing bytes")
)]
#[case::invalid_value_token(
    ConfigurationMutation::ReplaceInBenign("\"output_bias\":true", "\"output_bias\":?"),
    ConfigurationError::Syntax("configuration contains invalid JSON syntax")
)]
#[case::leading_zero_number(
    ConfigurationMutation::ReplaceInBenign("\"block_count\":2", "\"block_count\":02"),
    ConfigurationError::Syntax("configuration number has a leading zero")
)]
#[case::empty_fraction(
    ConfigurationMutation::ReplaceInBenign("\"block_count\":2", "\"block_count\":2."),
    ConfigurationError::Syntax("configuration number has an empty fraction")
)]
#[case::empty_exponent(
    ConfigurationMutation::ReplaceInBenign("\"block_count\":2", "\"block_count\":2e"),
    ConfigurationError::Syntax("configuration number has an empty exponent")
)]
#[case::noncanonical_number(
    ConfigurationMutation::ReplaceInBenign("\"block_count\":2", "\"block_count\":2.0"),
    ConfigurationError::Syntax("configuration number is not RFC 8785 canonical")
)]
#[case::malformed_boolean(
    ConfigurationMutation::ReplaceInBenign("\"output_bias\":true", "\"output_bias\":1"),
    ConfigurationError::Syntax("configuration boolean has invalid syntax")
)]
#[case::fractional_dimension(
    ConfigurationMutation::ReplaceInBenign("\"block_count\":2", "\"block_count\":2.5"),
    ConfigurationError::Syntax("configuration dimension must be an exact integer")
)]
#[case::unsafe_integer(
    ConfigurationMutation::ReplaceInBenign(
        "\"rms_epsilon\":9.5367431640625e-7",
        "\"rms_epsilon\":9007199254740992"
    ),
    ConfigurationError::Semantic("configuration integer number exceeds the JSON safe range")
)]
#[case::unknown_optimizer_variant(
    ConfigurationMutation::ReplaceInTraining(
        "\"optimizer_variant\":\"adamw32\"",
        "\"optimizer_variant\":\"sgd\""
    ),
    ConfigurationError::Semantic("optimizer_variant is outside the closed registry")
)]
#[case::empty_object(
    ConfigurationMutation::Raw("{}"),
    ConfigurationError::Semantic("configuration contract_id is unsupported")
)]
fn should_refuse_isolated_syntax_or_semantic_defects_when_configuration_document_is_admitted(
    #[case] mutation: ConfigurationMutation,
    #[case] expected_error: ConfigurationError,
) -> Result<(), &'static str> {
    // Given: a valid golden configuration mutated with one isolated syntax or closed-registry defect.
    let payload = mutation.build()?;

    // When: the strict configuration admission parser inspects those exact bytes.
    let observed = admit_bytes(&payload);

    // Then: admission refuses with the exact typed error variant and diagnostic reason.
    assert_eq!(observed.err(), Some(expected_error));
    Ok(())
}

#[rstest]
#[case::nonfinite_learning_rate(
    f64::NAN,
    0.9,
    0.999,
    1e-8,
    0.01,
    "optimizer value must be finite binary64"
)]
#[case::overflow_binary32_learning_rate(
    1.0e40,
    0.9,
    0.999,
    1e-8,
    0.01,
    "optimizer value must materialize as finite binary32"
)]
#[case::negative_zero_weight_decay(
    1e-3,
    0.9,
    0.999,
    1e-8,
    -0.0,
    "optimizer value must not materialize as negative zero"
)]
#[case::out_of_domain_beta_one(
    1e-3,
    1.0,
    0.999,
    1e-8,
    0.01,
    "optimizer value is outside its closed numeric domain"
)]
#[case::decay_fraction_at_least_one(
    0.5,
    0.9,
    0.999,
    1e-8,
    2.0,
    "learning_rate times weight_decay must materialize below one"
)]
fn should_refuse_out_of_domain_optimizer_parameters_when_constructed(
    #[case] learning_rate: f64,
    #[case] beta_one: f64,
    #[case] beta_two: f64,
    #[case] optimizer_epsilon: f64,
    #[case] weight_decay: f64,
    #[case] expected_message: &'static str,
) {
    // Given: an AdamW32 optimizer variant and hyperparameters violating one numeric bound.
    let optimizer_variant = OptimizerVariant::AdamW32;

    // When: OptimizerConfiguration materializes its binary32 values.
    let observed = OptimizerConfiguration::new(
        optimizer_variant,
        learning_rate,
        beta_one,
        beta_two,
        optimizer_epsilon,
        weight_decay,
    );

    // Then: semantic refusal returns the exact domain violation message.
    assert_eq!(
        observed,
        Err(ConfigurationError::Semantic(expected_message))
    );
}
