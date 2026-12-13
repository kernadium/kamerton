//! Behaviour tests for ordinary request envelope, output inventory, and optimizer/workload laws.

use std::error::Error;

use kamerton_configuration::test_support::golden_configuration::{
    ADAMW32_CROSS_ENTROPY, ADAMW32_MSE, BENIGN_MSE, ORACLE_GRAPH_ONLY,
};
use kamerton_configuration::{AdmittedConfiguration, configuration_sha256};
use kamerton_contracts::v1::{
    ArtifactReference, ENGINE_PROTOCOL_CONTRACT_ID, EngineRequest, EngineRequestValues,
    OutputDeclaration, ProtocolJsonValue, educational_fp32_execution,
};
use rstest::rstest;

use super::{
    RequestDispatchError, admit_exact_outputs, require_optimizer_workload_loss, validate_envelope,
    validate_inputs, validate_outputs,
};

fn valid_request() -> EngineRequestValues {
    EngineRequestValues {
        contract_id: ENGINE_PROTOCOL_CONTRACT_ID.into(),
        request_id: "req-01_a.b".into(),
        verb: "forward".into(),
        output_directory: "out".into(),
        requested_execution: educational_fp32_execution(),
        allow_substitution: false,
        configuration: ProtocolJsonValue::Object(Vec::new().into()),
        inputs: vec![ArtifactReference::new(
            "parameters".into(),
            "kamerton:tensorpack:1.0".into(),
            "application/vnd.kamerton.tensorpack".into(),
            "parameters.bin".into(),
            "64".into(),
            "a".repeat(64).into(),
        )]
        .into(),
        expected_outputs: vec![OutputDeclaration::new(
            "output".into(),
            "kamerton:tensorpack:1.0".into(),
            "application/vnd.kamerton.tensorpack".into(),
            "output.bin".into(),
        )]
        .into(),
    }
}

fn admit_configuration(payload: &str) -> Result<AdmittedConfiguration, Box<dyn Error>> {
    let bytes = payload.as_bytes();
    Ok(AdmittedConfiguration::admit(
        bytes,
        u64::try_from(bytes.len())?,
        &configuration_sha256(bytes),
    )?)
}

enum EnvelopeDefect {
    UnsupportedProtocol,
    NoncanonicalRequestId,
    EmptyOutputDirectory,
    NonObjectConfiguration,
}

enum InputDefect {
    NoncanonicalInputName,
    ZeroByteCountInput,
    DuplicateInputName,
}

enum OutputDefect {
    EmptyOutputPath,
    DuplicateOutputName,
}

enum RequestDispatchCase {
    Envelope(EnvelopeDefect),
    Inputs(InputDefect),
    Outputs(OutputDefect),
}

fn build_envelope_defect(defect: EnvelopeDefect) -> EngineRequest {
    let mut request = valid_request();
    match defect {
        EnvelopeDefect::UnsupportedProtocol => {
            request.contract_id = "kamerton:engine_protocol:0.0".into();
        }
        EnvelopeDefect::NoncanonicalRequestId => {
            request.request_id = "INVALID_UPPER".into();
        }
        EnvelopeDefect::EmptyOutputDirectory => {
            request.output_directory = String::new().into();
        }
        EnvelopeDefect::NonObjectConfiguration => {
            request.configuration = ProtocolJsonValue::Null;
        }
    }
    EngineRequest::new(request)
}

fn build_input_defect(defect: InputDefect) -> EngineRequest {
    let mut request = valid_request();
    match defect {
        InputDefect::NoncanonicalInputName => {
            request.inputs = vec![ArtifactReference::new(
                "BAD NAME".into(),
                "kamerton:tensorpack:1.0".into(),
                "application/vnd.kamerton.tensorpack".into(),
                "parameters.bin".into(),
                "64".into(),
                "a".repeat(64).into(),
            )]
            .into();
        }
        InputDefect::ZeroByteCountInput => {
            request.inputs = vec![ArtifactReference::new(
                "parameters".into(),
                "kamerton:tensorpack:1.0".into(),
                "application/vnd.kamerton.tensorpack".into(),
                "parameters.bin".into(),
                "0".into(),
                "a".repeat(64).into(),
            )]
            .into();
        }
        InputDefect::DuplicateInputName => {
            request.inputs = vec![request.inputs[0].clone(), request.inputs[0].clone()].into();
        }
    }
    EngineRequest::new(request)
}

fn build_output_defect(defect: OutputDefect) -> EngineRequest {
    let mut request = valid_request();
    match defect {
        OutputDefect::EmptyOutputPath => {
            request.expected_outputs = vec![OutputDeclaration::new(
                "output".into(),
                "kamerton:tensorpack:1.0".into(),
                "application/vnd.kamerton.tensorpack".into(),
                String::new().into(),
            )]
            .into();
        }
        OutputDefect::DuplicateOutputName => {
            request.expected_outputs = vec![
                request.expected_outputs[0].clone(),
                request.expected_outputs[0].clone(),
            ]
            .into();
        }
    }
    EngineRequest::new(request)
}

enum WorkloadFixture {
    Golden(&'static str),
    WithoutWorkload(&'static str),
}

impl WorkloadFixture {
    fn admit(self) -> Result<AdmittedConfiguration, Box<dyn Error>> {
        match self {
            Self::Golden(document) => admit_configuration(document),
            Self::WithoutWorkload(document) => {
                let target = "\"workload_configuration\":{\"batch_size\":4,\"loss_identity\":\"mean_squared_error\"}";
                if !document.contains(target) {
                    return Err("fixture does not contain expected workload object".into());
                }
                let stripped = document.replacen(target, "\"workload_configuration\":null", 1);
                admit_configuration(&stripped)
            }
        }
    }
}

#[test]
fn should_accept_canonical_envelope_artifacts_and_check_exact_output_inventory_when_valid() {
    // Given: one canonical ordinary request and matching or mismatched expected output tables.
    let request = EngineRequest::new(valid_request());
    let matching_outputs = [(
        "output",
        (
            "kamerton:tensorpack:1.0",
            "application/vnd.kamerton.tensorpack",
        ),
    )];
    let mismatched_outputs = [(
        "other",
        (
            "kamerton:tensorpack:1.0",
            "application/vnd.kamerton.tensorpack",
        ),
    )];

    // When: envelope, input, output, and exact output inventory checks inspect the request.
    let envelope_result = validate_envelope(&request);
    let inputs_result = validate_inputs(&request);
    let outputs_result = validate_outputs(&request);
    let matching_inventory = admit_exact_outputs(&request, &matching_outputs, "mismatch");
    let mismatched_inventory = admit_exact_outputs(&request, &mismatched_outputs, "mismatch");

    // Then: the canonical request passes all checks while a foreign expected output role refuses.
    assert_eq!(envelope_result, Ok(()));
    assert_eq!(inputs_result, Ok(()));
    assert_eq!(outputs_result, Ok(()));
    assert_eq!(matching_inventory, Ok(()));
    assert_eq!(mismatched_inventory, Err("mismatch"));
}

type RequestValidator = fn(&EngineRequest) -> Result<(), RequestDispatchError>;

#[rstest]
#[case::unsupported_protocol(
    RequestDispatchCase::Envelope(EnvelopeDefect::UnsupportedProtocol),
    RequestDispatchError::UnsupportedProtocol
)]
#[case::noncanonical_request_id(
    RequestDispatchCase::Envelope(EnvelopeDefect::NoncanonicalRequestId),
    RequestDispatchError::NoncanonicalRequestId
)]
#[case::empty_output_directory(
    RequestDispatchCase::Envelope(EnvelopeDefect::EmptyOutputDirectory),
    RequestDispatchError::EmptyOutputDirectory
)]
#[case::non_object_configuration(
    RequestDispatchCase::Envelope(EnvelopeDefect::NonObjectConfiguration),
    RequestDispatchError::ConfigurationMustBeObject
)]
#[case::noncanonical_input_name(
    RequestDispatchCase::Inputs(InputDefect::NoncanonicalInputName),
    RequestDispatchError::NoncanonicalInputName
)]
#[case::zero_byte_count_input(
    RequestDispatchCase::Inputs(InputDefect::ZeroByteCountInput),
    RequestDispatchError::NoncanonicalInputArtifact
)]
#[case::duplicate_input_name(
    RequestDispatchCase::Inputs(InputDefect::DuplicateInputName),
    RequestDispatchError::DuplicateInputName
)]
#[case::empty_output_path(
    RequestDispatchCase::Outputs(OutputDefect::EmptyOutputPath),
    RequestDispatchError::NoncanonicalOutputArtifact
)]
#[case::duplicate_output_name(
    RequestDispatchCase::Outputs(OutputDefect::DuplicateOutputName),
    RequestDispatchError::DuplicateOutputName
)]
fn should_refuse_invalid_request_envelope_inputs_or_outputs_when_checked(
    #[case] dispatch_case: RequestDispatchCase,
    #[case] expected_error: RequestDispatchError,
) {
    // Given: a canonical request mutated with one isolated envelope, input, or output defect.
    let (request, validator): (EngineRequest, RequestValidator) = match dispatch_case {
        RequestDispatchCase::Envelope(defect) => (build_envelope_defect(defect), validate_envelope),
        RequestDispatchCase::Inputs(defect) => (build_input_defect(defect), validate_inputs),
        RequestDispatchCase::Outputs(defect) => (build_output_defect(defect), validate_outputs),
    };

    // When: the corresponding envelope or artifact-inventory validator runs on the request.
    let observed = validator(&request);

    // Then: validation returns the exact typed dispatch error for that defect.
    assert_eq!(observed, Err(expected_error));
}

#[rstest]
#[case::adamw32_mse(WorkloadFixture::Golden(ADAMW32_MSE), Ok(()))]
#[case::adamw32_cross_entropy(WorkloadFixture::Golden(ADAMW32_CROSS_ENTROPY), Ok(()))]
#[case::missing_optimizer(WorkloadFixture::Golden(BENIGN_MSE), Err("missing-optimizer"))]
#[case::missing_workload_loss(
    WorkloadFixture::WithoutWorkload(ADAMW32_MSE),
    Err("missing-workload-loss")
)]
#[case::graph_only_without_optimizer_or_workload(
    WorkloadFixture::Golden(ORACLE_GRAPH_ONLY),
    Err("missing-optimizer")
)]
fn should_require_both_optimizer_and_workload_loss_identities_when_checked(
    #[case] fixture: WorkloadFixture,
    #[case] expected_result: Result<(), &'static str>,
) -> Result<(), Box<dyn Error>> {
    // Given: an admitted configuration covering complete training, missing optimizer, or missing loss.
    let admitted = fixture.admit()?;

    // When: require_optimizer_workload_loss enforces both identities in precedence order.
    let observed =
        require_optimizer_workload_loss(&admitted, "missing-optimizer", "missing-workload-loss");

    // Then: complete training configurations pass while absent sections return their exact reason.
    assert_eq!(observed, expected_result);
    Ok(())
}
