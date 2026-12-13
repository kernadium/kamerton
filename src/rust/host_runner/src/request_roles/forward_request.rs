//! Closed current-configuration and ordinary-forward artifact admission.

use super::RequestDispatchError;
use kamerton_configuration::AdmittedConfiguration;
use kamerton_contracts::v1::{ENGINE_PROTOCOL_CONTRACT_ID, EngineRequest};

mod forward_tensor_extent;
pub(super) use forward_tensor_extent::input_target_extents;
#[cfg(all(test, not(target_family = "wasm")))]
mod when_forward_tensors_are_captured_tests;

/// Complete immutable result of single-input ordinary role admission.
pub struct SingleForwardAdmission {
    /// Exact authenticated current configuration.
    pub configuration: AdmittedConfiguration,
    /// Whether paired target and loss were admitted.
    pub has_loss: bool,
    /// Whether cache publication was declared.
    pub has_cache: bool,
}

/// Engine-neutral ordinary single-forward versus resident-sequence admission.
pub enum ForwardAdmission {
    /// Existing one-input forward, optionally with loss/cache.
    Single(SingleForwardAdmission),
    /// A bounded sequence of actual forward cycles.
    Sequence(AdmittedConfiguration),
}

impl ForwardAdmission {
    /// Refuses a sequence before I/O in an engine implementing only single-input forward.
    pub fn require_single(self) -> Result<SingleForwardAdmission, RequestDispatchError> {
        match self {
            Self::Single(admission) => Ok(admission),
            Self::Sequence(_) => Err(RequestDispatchError::InvalidForwardRequest(
                "resident forward sequences are not implemented by this engine",
            )),
        }
    }
}

/// Supplies admitted forward allowances to shared transport: the weights-only parameter extent and
/// the exact input/target TensorPack extents the admitted model and workload batch imply.
/// Engines call this after their route admission and forward-control preflight, never before.
/// Non-forward and optimizer-configured requests retain the unchanged default capture law; a
/// forward with a configured loss keeps the default parameter law but bounds its input/target.
/// # Errors
/// Refuses invalid forward roles/configuration, checked shape overflow or an excessive declaration.
pub fn capture_policy(
    request: &EngineRequest,
) -> Result<
    kamerton_runner_support::InputCapturePolicy,
    kamerton_runner_support::ArtifactAuthenticationError,
> {
    forward_tensor_extent::capture_policy(request)
}

/// Authenticates declared inputs under the admitted forward capture policy.
///
/// # Errors
/// Maps capture-policy or artifact-authentication failures to an I/O
/// [`crate::operation_error::OperationFailure`].
pub fn authenticate_captured_inputs(
    request_path: &std::path::Path,
    request: &EngineRequest,
    roles: &[&str],
) -> Result<kamerton_runner_support::AuthenticatedInputs, crate::operation_error::OperationFailure>
{
    let policy = capture_policy(request).map_err(|_| {
        crate::operation_error::OperationFailure::io("declared input authentication failed")
    })?;
    kamerton_runner_support::authenticate_inputs_with_policy(request_path, request, roles, &policy)
        .map_err(|_| {
            crate::operation_error::OperationFailure::io("declared input authentication failed")
        })
}

/// Admits the complete ordinary role/configuration inventory without executing any operator.
///
/// # Errors
/// Refuses missing, foreign, or contradictory declared roles/configuration.
pub fn admit(request: &EngineRequest) -> Result<ForwardAdmission, RequestDispatchError> {
    let invalid = RequestDispatchError::InvalidForwardRequest;
    let configuration =
        kamerton_configuration::admit_request_configuration(request).map_err(invalid)?;
    let workload = configuration
        .workload_configuration()
        .ok_or(invalid("nonnull workload required"))?;
    if super::forward_sequence::is_sequence(request) {
        super::forward_sequence::sources(request)?;
        if configuration.optimizer_configuration().is_some() || workload.loss_identity().is_some() {
            return Err(invalid(
                "forward sequence requires a weights-only configuration",
            ));
        }
        return Ok(ForwardAdmission::Sequence(configuration));
    }
    let has_target = request
        .inputs()
        .iter()
        .any(|input| input.name() == "target");
    let has_loss = request
        .expected_outputs()
        .iter()
        .any(|output| output.name() == "loss");
    if has_target != has_loss || workload.loss_identity().is_some() != has_loss {
        return Err(invalid(
            "target, loss output and configured loss must be present together",
        ));
    }
    validate_input_roles(request)?;
    let cache = validate_output_roles(request)?;
    Ok(ForwardAdmission::Single(SingleForwardAdmission {
        configuration,
        has_loss,
        has_cache: cache,
    }))
}

fn validate_input_roles(request: &EngineRequest) -> Result<(), RequestDispatchError> {
    let invalid = RequestDispatchError::InvalidForwardRequest;
    for artifact in request.inputs() {
        let (contract, media) = input_contract(artifact.name())?;
        if artifact.contract_id() != contract || artifact.media_type() != media {
            return Err(invalid("forward input contract or media type differs"));
        }
    }
    let present = |role| {
        request
            .inputs()
            .iter()
            .any(|artifact| artifact.name() == role)
    };
    if !present("parameters") || !present("input") || !parameter_authority_complete(present) {
        return Err(invalid(
            "required forward inputs absent or reset event lacks producer report",
        ));
    }
    Ok(())
}

pub(super) fn parameter_authority_complete(present: impl Fn(&'static str) -> bool) -> bool {
    !present("last_reset_event") || present("parameter_state_report")
}

pub(super) fn input_contract(
    role: &str,
) -> Result<(&'static str, &'static str), RequestDispatchError> {
    match role {
        "parameters" | "input" | "target" => Ok((
            kamerton_tensorpack::CONTRACT_ID,
            kamerton_tensorpack::MEDIA_TYPE,
        )),
        "parameter_state_report" | "last_reset_event" => {
            Ok((ENGINE_PROTOCOL_CONTRACT_ID, "application/json"))
        }
        _ => Err(RequestDispatchError::InvalidForwardRequest(
            "unknown forward input role",
        )),
    }
}

fn validate_output_roles(request: &EngineRequest) -> Result<bool, RequestDispatchError> {
    let invalid = RequestDispatchError::InvalidForwardRequest;
    for artifact in request.expected_outputs() {
        if !matches!(artifact.name(), "output" | "loss" | "activation_cache") {
            return Err(invalid("unknown forward output role"));
        }
        if artifact.contract_id() != kamerton_tensorpack::CONTRACT_ID
            || artifact.media_type() != kamerton_tensorpack::MEDIA_TYPE
        {
            return Err(invalid("forward output contract or media type differs"));
        }
    }
    let present = |role| {
        request
            .expected_outputs()
            .iter()
            .any(|artifact| artifact.name() == role)
    };
    if !present("output") {
        return Err(invalid("output artifact must be declared"));
    }
    Ok(present("activation_cache"))
}

#[cfg(all(test, not(target_family = "wasm")))]
pub(super) mod when_forward_parameters_are_captured {
    use super::*;
    use kamerton_configuration::{
        ConfigurationRecord, ModelConfiguration, ParameterShapePlan, WorkloadConfiguration,
        serialize_configuration,
    };
    use kamerton_contracts::v1::{
        ArtifactReference, ElementDataType, EngineRequestValues, OutputDeclaration, parse_json,
    };
    use kamerton_cryptography::sha256_hex;
    use kamerton_host_parameters::{ParameterRegistry, ParameterRegistryEntry};
    use kamerton_runner_support::{
        authenticate_inputs, authenticate_inputs_with_policy, authenticate_memory_inputs,
        authenticate_memory_inputs_with_policy,
    };
    use std::{error::Error, fs, path::PathBuf};

    const ORIGINAL_CAPTURE_LIMIT: usize = 16 * 1024 * 1024;

    pub(super) fn network_one() -> Result<ModelConfiguration, Box<dyn Error>> {
        Ok(kamerton_configuration::test_support::model_configuration(
            32, 512, 1376, 4, 1, false,
        )?)
    }

    pub(super) fn reference(name: &str, bytes: &[u8]) -> ArtifactReference {
        let json = matches!(
            name,
            "parameter_state_report" | super::super::forward_sequence::CONTROL_ROLE
        );
        ArtifactReference::new(
            name.into(),
            if json {
                ENGINE_PROTOCOL_CONTRACT_ID
            } else {
                kamerton_tensorpack::CONTRACT_ID
            }
            .into(),
            if json {
                "application/json"
            } else {
                kamerton_tensorpack::MEDIA_TYPE
            }
            .into(),
            name.into(),
            bytes.len().to_string().into(),
            sha256_hex(bytes).into(),
        )
    }

    fn values(
        model: ModelConfiguration,
        parameters: &[u8],
        input: &[u8],
    ) -> Result<EngineRequestValues, Box<dyn Error>> {
        forward_values(
            model,
            WorkloadConfiguration::new(1, None)?,
            &[("parameters", parameters), ("input", input)],
            &["output"],
        )
    }

    /// Explicit backend-free transport fixture, not an engine/qualification claim.
    pub(super) fn forward_values(
        model: ModelConfiguration,
        workload: WorkloadConfiguration,
        inputs: &[(&str, &[u8])],
        outputs: &[&str],
    ) -> Result<EngineRequestValues, Box<dyn Error>> {
        let source = kamerton_configuration::test_support::GRAPH_ONLY;
        let admitted =
            AdmittedConfiguration::admit(source, source.len() as u64, &sha256_hex(source))?;
        let execution = admitted.execution_configuration().clone();
        let configuration =
            ConfigurationRecord::new(model, None, execution.clone(), Some(workload));
        Ok(EngineRequestValues {
            contract_id: ENGINE_PROTOCOL_CONTRACT_ID.into(),
            request_id: "capture_parameters".into(),
            verb: "forward".into(),
            output_directory: "outputs".into(),
            requested_execution: execution.to_protocol_execution(),
            allow_substitution: false,
            configuration: parse_json(&serialize_configuration(&configuration)?)?,
            inputs: inputs
                .iter()
                .map(|(name, bytes)| reference(name, bytes))
                .collect(),
            expected_outputs: outputs
                .iter()
                .map(|name| {
                    OutputDeclaration::new(
                        (*name).into(),
                        kamerton_tensorpack::CONTRACT_ID.into(),
                        kamerton_tensorpack::MEDIA_TYPE.into(),
                        format!("outputs/{name}").into(),
                    )
                })
                .collect(),
        })
    }

    pub(super) fn directory() -> Result<PathBuf, Box<dyn Error>> {
        Ok(kamerton_contracts::v1::create_unique_temp_dir(
            "kamerton-forward-parameter-capture",
        )?)
    }

    #[test]
    fn should_capture_network_one_masters_identically_when_file_and_memory_ingress_are_admitted()
    -> Result<(), Box<dyn Error>> {
        // Given: a complete valid canonical N1 FP32 master pack, with no model execution.
        let model = network_one()?;
        let plan = ParameterShapePlan::new(&model);
        let mut entries = Vec::new();
        for index in 0..plan.parameter_count() {
            let descriptor = plan.descriptor(index)?;
            let count = usize::try_from(descriptor.shape().element_count())?;
            entries.push(ParameterRegistryEntry::new(descriptor, vec![0.0; count])?);
        }
        let weights = kamerton_host_parameters::dump_parameter_state(
            &model,
            &ParameterRegistry::new(entries),
        )?;
        assert_eq!(weights.bytes().len(), 33_896_832);
        assert!(weights.bytes().len() > ORIGINAL_CAPTURE_LIMIT);
        let input =
            kamerton_tensorpack::encode_tensorpack(vec![kamerton_tensorpack::TensorRecord::new(
                kamerton_tensorpack::TensorName::parse("input")?,
                ElementDataType::Binary32,
                vec![1, 32],
                vec![0; 128],
            )?])?;
        let request = EngineRequest::new(values(model, weights.bytes(), &input)?);
        let policy = capture_policy(&request).map_err(|_| "valid model capture policy refused")?;
        let root = directory()?;
        fs::write(root.join("parameters"), weights.bytes())?;
        fs::write(root.join("input"), &input)?;
        let supplied = [("parameters", weights.bytes()), ("input", input.as_slice())];
        // When: only the explicit shape policy enables the larger owned binary capture.
        let roles = ["parameters", "input"];
        assert!(authenticate_inputs(&root.join("request.json"), &request, &roles).is_err());
        assert!(authenticate_memory_inputs(&request, &supplied, &roles).is_err());
        let file =
            authenticate_inputs_with_policy(&root.join("request.json"), &request, &roles, &policy)
                .map_err(|_| "valid file master capture refused")?;
        let memory = authenticate_memory_inputs_with_policy(&request, &supplied, &roles, &policy)
            .map_err(|_| "valid memory master capture refused")?;
        // Then: both contain identical bytes and the real full TensorPack owner validates all19records.
        for captured in [&file, &memory] {
            let bytes = captured
                .bytes("parameters")
                .ok_or("captured parameters absent")?;
            assert_eq!(bytes, weights.bytes());
            let registry = kamerton_host_parameters::capture_parameter_state(
                &model,
                bytes,
                bytes.len() as u64,
                request.inputs()[0].sha256(),
            )?;
            assert_eq!(registry.len(), 19);
            assert_eq!(captured.bytes("input"), Some(input.as_slice()));
        }
        fs::remove_dir_all(root)?;
        Ok(())
    }

    #[rstest::rstest]
    #[case::forged_shape("shape")]
    #[case::excess_declared_count("extent")]
    #[case::foreign_role("role")]
    #[case::foreign_media("media")]
    #[case::foreign_contract("contract")]
    fn should_refuse_parameter_allowance_when_shape_or_role_declarations_are_forged(
        #[case] fault: &str,
    ) -> Result<(), Box<dyn Error>> {
        // Given: declared large bytes and one adjacent model/reference defect, before any file exists.
        let payload = vec![0; ORIGINAL_CAPTURE_LIMIT + 1];
        let model = if fault == "shape" {
            kamerton_configuration::test_support::model_configuration(1, 1, 1, 1, 1, false)?
        } else {
            network_one()?
        };
        let mut request = values(model, &payload, b"input")?;
        let original = &request.inputs[0];
        request.inputs[0] = ArtifactReference::new(
            if fault == "role" {
                "target"
            } else {
                "parameters"
            }
            .into(),
            if fault == "contract" {
                ENGINE_PROTOCOL_CONTRACT_ID
            } else {
                original.contract_id()
            }
            .into(),
            if fault == "media" {
                "application/json"
            } else {
                original.media_type()
            }
            .into(),
            original.path().into(),
            if fault == "extent" {
                (kamerton_host_parameters::parameter_resource_budget(&ParameterShapePlan::new(
                    &model,
                ))?
                .maximum_file_byte_count()
                    + 1)
                .to_string()
            } else {
                original.byte_count().to_owned()
            }
            .into(),
            original.sha256().into(),
        );
        // When/then: filename, compute dtype and claimed extent cannot invent a model allowance.
        assert!(capture_policy(&EngineRequest::new(request)).is_err());
        Ok(())
    }

    fn apply_fault_to_request(
        mut request: EngineRequestValues,
        fault: &str,
        parameters: &[u8],
        input: &[u8],
        large: &[u8],
    ) -> Result<EngineRequestValues, Box<dyn Error>> {
        if fault == "digest" || fault == "count" {
            request.inputs[0] = ArtifactReference::new(
                "parameters".into(),
                kamerton_tensorpack::CONTRACT_ID.into(),
                kamerton_tensorpack::MEDIA_TYPE.into(),
                "parameters".into(),
                (parameters.len() + usize::from(fault == "count"))
                    .to_string()
                    .into(),
                if fault == "digest" {
                    "0".repeat(64)
                } else {
                    sha256_hex(parameters)
                }
                .into(),
            );
        } else if fault == "train" {
            request.verb = "train".into();
        } else if fault == "stale" {
            request.configuration = values(
                kamerton_configuration::test_support::model_configuration(1, 1, 1, 1, 1, false)?,
                parameters,
                input,
            )?
            .configuration;
        } else if fault == "json" {
            request.inputs = vec![
                reference("parameters", parameters),
                reference("input", input),
                reference("parameter_state_report", large),
            ]
            .into_boxed_slice();
        }
        Ok(request)
    }

    #[rstest::rstest]
    #[case::digest("digest")]
    #[case::observed_extent("count")]
    #[case::unrelated_tensor("input")]
    #[case::json_report("json")]
    #[case::training_default("train")]
    #[case::stale_configuration("stale")]
    fn should_keep_file_and_memory_refusals_when_identity_or_unrelated_capture_exceeds_its_law(
        #[case] fault: &str,
    ) -> Result<(), Box<dyn Error>> {
        // Given: synthetic transport bytes, never valid numerical evidence, and the actual N1 policy.
        let large = vec![0; ORIGINAL_CAPTURE_LIMIT + 1];
        let parameters = if fault == "input" || fault == "json" {
            b"p".as_slice()
        } else {
            &large
        };
        let input = if fault == "input" {
            large.as_slice()
        } else {
            b"input".as_slice()
        };
        // The policy is admitted with a small input; an oversized input already fails its own
        // shape bound at policy admission (when_forward_tensors_are_captured_tests).
        let admitted_input = if fault == "input" {
            b"input".as_slice()
        } else {
            input
        };
        let original = EngineRequest::new(values(network_one()?, parameters, admitted_input)?);
        let policy = capture_policy(&original).map_err(|_| "valid fixture policy refused")?;
        let request_values = values(network_one()?, parameters, input)?;
        let request = EngineRequest::new(apply_fault_to_request(
            request_values,
            fault,
            parameters,
            input,
            &large,
        )?);
        let selected = if fault == "train" {
            capture_policy(&request).map_err(|_| "default training policy refused")?
        } else {
            policy
        };
        let root = directory()?;
        fs::write(root.join("parameters"), parameters)?;
        fs::write(root.join("input"), input)?;
        let mut supplied = vec![("parameters", parameters), ("input", input)];
        let mut roles = vec!["parameters", "input"];
        if fault == "json" {
            fs::write(root.join("parameter_state_report"), &large)?;
            supplied.push(("parameter_state_report", &large));
            roles.push("parameter_state_report");
        }
        // When: both ingress authenticators evaluate inputs against the capture policy.
        let file_auth = authenticate_inputs_with_policy(
            &root.join("request.json"),
            &request,
            &roles,
            &selected,
        );
        let memory_auth =
            authenticate_memory_inputs_with_policy(&request, &supplied, &roles, &selected);
        // Then: both entry points refuse, with no generic binary/JSON or training cap lift.
        assert!(file_auth.is_err());
        assert!(memory_auth.is_err());
        fs::remove_dir_all(root)?;
        Ok(())
    }
}
