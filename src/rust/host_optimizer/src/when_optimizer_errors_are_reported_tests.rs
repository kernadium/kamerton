//! Behavior tests for stable optimizer-step and reset refusal messages.

use std::error::Error as _;

use super::{
    OptimizerResetError, OptimizerStateCodecError, OptimizerStateError, OptimizerStepError,
    ParameterSourceError,
};

#[test]
fn should_retain_the_typed_cause_when_optimizer_checkpoint_admission_fails() {
    use crate::configuration::ConfigurationError;
    use kamerton_tensorpack::TensorPackError;
    // Given: the configuration and tensor payload identify independent faults.
    let plan = ConfigurationError::Authentication("model digest");
    let payload = TensorPackError::UnknownElementDataTypeCode { unknown_code: 255 };
    // When: the persistence boundary converts each into its public refusal.
    let plan_error = OptimizerStateCodecError::from(plan);
    let payload_error = OptimizerStateCodecError::from(payload.clone());
    // Then: diagnostics retain the distinction and the underlying typed errors.
    assert_eq!(
        payload_error.to_string(),
        format!("optimizer-state TensorPack refused: {payload}")
    );
    assert_eq!(
        payload_error
            .source()
            .and_then(|cause| cause.downcast_ref()),
        Some(&payload)
    );
    assert_eq!(
        plan_error.to_string(),
        format!("optimizer-state authority refused: optimizer plan refused: {plan}")
    );
    assert_eq!(
        plan_error
            .source()
            .and_then(std::error::Error::source)
            .and_then(|cause| cause.downcast_ref()),
        Some(&plan)
    );
}

#[test]
fn should_distinguish_ledger_resource_failures_from_malformed_checkpoint_data() {
    use kamerton_contracts::v1::{
        NeuronResetGenerationLedgerError as Ledger, OptimizerStateWireLexicalError,
    };
    // Given: resource exhaustion is not a malformed descriptor or ledger.
    let faults = [
        Ledger::InvalidLedger,
        Ledger::ExtentOverflow,
        Ledger::AllocationFailed,
    ];
    // When: the checkpoint boundary translates the parser and ledger refusals.
    let translated = faults.map(OptimizerStateCodecError::from);
    let lexical = OptimizerStateCodecError::from(OptimizerStateWireLexicalError);
    // Then: callers can distinguish all four recovery cases.
    assert_eq!(
        translated,
        [
            OptimizerStateCodecError::InvalidNeuronResetLedger,
            OptimizerStateCodecError::ResourceBudgetOverflow,
            OptimizerStateCodecError::AllocationFailed
        ]
    );
    assert_eq!(lexical, OptimizerStateCodecError::InvalidDescriptor);
}

#[test]
fn should_preserve_stable_message_when_optimizer_state_is_refused() {
    // Given: every leaf fresh-state refusal with a stable public message.
    let cases = [
        (
            OptimizerStateError::InvalidParameterGenerationId,
            "parameter generation identity must be 64 lowercase hexadecimal characters",
        ),
        (
            OptimizerStateError::ParameterPlanMismatch,
            "parameter source does not match the configuration-owned plan",
        ),
        (
            OptimizerStateError::ParameterSourceChanged,
            "parameter source changed during authentication",
        ),
        (
            OptimizerStateError::NonFiniteParameterValue,
            "parameter source contains an invalid binary32 value",
        ),
        (
            OptimizerStateError::ExtentUnrepresentable,
            "optimizer state extent is not representable on this target",
        ),
        (
            OptimizerStateError::AllocationFailed,
            "complete optimizer state allocation failed",
        ),
    ];

    // When: each refusal is rendered through its public Error implementation.
    let observed = cases.map(|(error, _)| (error.to_string(), error.source().is_none()));

    // Then: messages remain exact and leaf refusals do not invent causal errors.
    let expected = cases.map(|(_, message)| (message.to_owned(), true));
    assert_eq!(observed, expected);
    assert_eq!(
        ParameterSourceError::Unavailable.to_string(),
        "parameter source observation is unavailable"
    );
}

#[test]
fn should_preserve_stable_message_when_optimizer_state_codec_authentication_is_refused() {
    // Given: every authentication and envelope refusal with a stable public message.
    let cases = [
        (
            OptimizerStateCodecError::InvalidConfigurationSha256,
            "configuration identity must be lowercase SHA-256",
        ),
        (
            OptimizerStateCodecError::InvalidDescriptorSha256,
            "optimizer-state descriptor identity must be lowercase SHA-256",
        ),
        (
            OptimizerStateCodecError::DescriptorByteCountMismatch {
                declared: 5,
                actual: 4,
            },
            "optimizer-state descriptor byte count is 4; authority declares 5",
        ),
        (
            OptimizerStateCodecError::StateTensorPackByteCountMismatch {
                declared: 7,
                actual: 6,
            },
            "state TensorPack byte count is 6; descriptor declares 7",
        ),
        (
            OptimizerStateCodecError::NeuronResetLedgerByteCountMismatch {
                declared: 9,
                actual: 8,
            },
            "neuron reset ledger byte count is 8; descriptor declares 9",
        ),
        (
            OptimizerStateCodecError::DescriptorAuthenticationFailed,
            "complete optimizer-state descriptor authentication failed",
        ),
        (
            OptimizerStateCodecError::NeuronResetLedgerAuthenticationFailed,
            "complete neuron-reset-generation ledger authentication failed",
        ),
        (
            OptimizerStateCodecError::InvalidDescriptor,
            "optimizer-state descriptor must be exact canonical v1 JSON",
        ),
        (
            OptimizerStateCodecError::InvalidNeuronResetLedger,
            "neuron-reset-generation ledger must be exact canonical v1 JSON",
        ),
    ];

    // When: each refusal is rendered through its public Error implementation.
    let observed = observe_optimizer_state_codec_refusals(&cases);

    // Then: messages remain exact and leaf refusals do not invent causal errors.
    let expected = cases.map(|(_, message)| (message.to_owned(), true));
    assert_eq!(observed, expected);
}

#[test]
fn should_preserve_stable_message_when_optimizer_state_codec_payload_is_refused() {
    // Given: every payload and state refusal with a stable public message.
    let cases = [
        (
            OptimizerStateCodecError::PayloadExtentOutOfBounds,
            "optimizer-state whole-byte payload is empty or exceeds its bounded adapter",
        ),
        (
            OptimizerStateCodecError::NeuronResetLedgerResourceBound,
            "neuron-reset-generation ledger exceeds its configuration-derived byte bound",
        ),
        (
            OptimizerStateCodecError::CompatibilityMismatch("beta_one"),
            "optimizer-state compatibility mismatch: beta_one",
        ),
        (
            OptimizerStateCodecError::OptimizerVariantMismatch,
            "persisted optimizer state variant mismatch",
        ),
        (
            OptimizerStateCodecError::ParameterGenerationMismatch,
            "persisted optimizer state parameter generation mismatch",
        ),
        (
            OptimizerStateCodecError::StateInventoryMismatch,
            "optimizer-state record inventory is incomplete or unexpected",
        ),
        (
            OptimizerStateCodecError::StateRepresentationMismatch,
            "optimizer-state moment representation disagrees with its plan",
        ),
        (
            OptimizerStateCodecError::NonFiniteStateValue,
            "optimizer state contains a nonfinite binary32 value",
        ),
        (
            OptimizerStateCodecError::InvalidStateValue,
            "optimizer state contains a value outside its closed domain",
        ),
        (
            OptimizerStateCodecError::Q8CodebookAuthenticationFailed,
            "complete OPT-STATE-001 q8 codebook payload authentication failed",
        ),
        (
            OptimizerStateCodecError::ResourceBudgetOverflow,
            "optimizer-state resource budget overflowed",
        ),
        (
            OptimizerStateCodecError::AllocationFailed,
            "complete optimizer-state candidate allocation failed",
        ),
    ];

    // When: each refusal is rendered through its public Error implementation.
    let observed = observe_optimizer_state_codec_refusals(&cases);

    // Then: messages remain exact and leaf refusals do not invent causal errors.
    let expected = cases.map(|(_, message)| (message.to_owned(), true));
    assert_eq!(observed, expected);
}

fn observe_optimizer_state_codec_refusals<const N: usize>(
    cases: &[(OptimizerStateCodecError, &'static str); N],
) -> [(String, bool); N] {
    cases
        .each_ref()
        .map(|(error, _)| (error.to_string(), error.source().is_none()))
}

#[test]
fn should_preserve_stable_message_when_optimizer_step_is_refused() {
    // Given: every leaf optimizer-step refusal with a stable public message.
    let cases = [
        (
            OptimizerStepError::GradientInventoryMismatch,
            "gradient inventory mismatch",
        ),
        (
            OptimizerStepError::GradientSourceChanged,
            "gradient source changed",
        ),
        (
            OptimizerStepError::ParameterGenerationMismatch,
            "optimizer-step parameter generations disagree",
        ),
        (
            OptimizerStepError::InvalidFreezeSelection,
            "freeze selection is invalid",
        ),
        (
            OptimizerStepError::UpdateCountExhausted,
            "optimizer update_count is exhausted",
        ),
        (
            OptimizerStepError::NonFinite("gradient"),
            "nonfinite optimizer value: gradient",
        ),
        (
            OptimizerStepError::InvalidNumericDomain("second_moment"),
            "optimizer value is outside its domain: second_moment",
        ),
        (
            OptimizerStepError::ParameterTransaction,
            "staged optimizer parameter transaction refused",
        ),
        (
            OptimizerStepError::ExtentUnrepresentable,
            "optimizer-step extent is not representable on this target",
        ),
        (
            OptimizerStepError::AllocationFailed,
            "optimizer-step allocation failed",
        ),
        (
            OptimizerStepError::WorkerFailure,
            "optimizer-step parallel worker failed",
        ),
    ];

    // When: each refusal is rendered through its public Error implementation.
    // Then: messages remain exact and leaf refusals do not invent causal errors.
    assert_leaf_messages(&cases);
}

fn assert_leaf_messages<Refusal: std::error::Error>(cases: &[(Refusal, &str)]) {
    let observed: Vec<_> = cases
        .iter()
        .map(|(error, _)| (error.to_string(), error.source().is_none()))
        .collect();
    let expected: Vec<_> = cases
        .iter()
        .map(|(_, message)| ((*message).to_owned(), true))
        .collect();
    assert_eq!(observed, expected);
}

#[test]
fn should_preserve_stable_message_when_optimizer_reset_is_refused() {
    // Given: every leaf optimizer-reset refusal with a stable public message.
    let cases = [
        (
            OptimizerResetError::InvalidAuthority("configuration_sha256"),
            "invalid reset authority: configuration_sha256",
        ),
        (
            OptimizerResetError::InvalidSelection,
            "reset selection is invalid",
        ),
        (
            OptimizerResetError::GenerationExhausted,
            "reset generation exceeds the PRNG-001 domain",
        ),
        (
            OptimizerResetError::MaterialProvider,
            "reset material provider refused",
        ),
        (
            OptimizerResetError::InvalidMaterial("incoming_weights"),
            "invalid reset material: incoming_weights",
        ),
        (
            OptimizerResetError::ParameterTransaction,
            "staged parameter reset transaction refused",
        ),
        (
            OptimizerResetError::ParameterGenerationUnchanged,
            "reset did not advance the parameter generation",
        ),
        (
            OptimizerResetError::ExtentUnrepresentable,
            "reset extent is not representable on this target",
        ),
        (
            OptimizerResetError::AllocationFailed,
            "reset candidate allocation failed",
        ),
    ];

    // When: each refusal is rendered through its public Error implementation.
    // Then: messages remain exact and leaf refusals do not invent causal errors.
    assert_leaf_messages(&cases);
}
