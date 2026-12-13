//! Test-only builders and adjacent semantic mutations for request dispatch.

use kamerton_contracts::v1::{
    ArtifactReference, ENGINE_PROTOCOL_CONTRACT_ID, EngineRequest, EngineRequestValues,
    ExecutionConfiguration, ExecutionConfigurationValues, OutputDeclaration, ProtocolJsonValue,
};

use crate::kernels::EducationalExecutionProfile;

use super::super::ExecutionIdentityField;
use super::super::training::{train_request, training_request};

#[derive(Clone, Copy)]
pub(in crate::runner) enum SemanticMutation {
    ForeignProtocol,
    RequestId(&'static str),
    OversizedRequestId,
    OutputDirectory(&'static str),
    NonobjectConfiguration,
    AllowSubstitution,
}

impl SemanticMutation {
    pub(in crate::runner) fn apply(self, values: &mut EngineRequestValues) {
        match self {
            Self::ForeignProtocol => values.contract_id = "foreign:protocol:9".into(),
            Self::RequestId(value) => values.request_id = value.into(),
            Self::OversizedRequestId => values.request_id = "a".repeat(129).into_boxed_str(),
            Self::OutputDirectory(value) => values.output_directory = value.into(),
            Self::NonobjectConfiguration => values.configuration = ProtocolJsonValue::Null,
            Self::AllowSubstitution => values.allow_substitution = true,
        }
    }
}

#[derive(Clone, Copy)]
pub(in crate::runner) enum CapabilitiesMutation {
    NonemptyConfiguration,
    Input,
    MissingOutput,
    ExtraOutput,
    WrongName,
    WrongContract,
    WrongMediaType,
}

impl CapabilitiesMutation {
    pub(in crate::runner) fn apply(self, values: &mut EngineRequestValues) {
        match self {
            Self::NonemptyConfiguration => values.configuration = object_with_member(),
            Self::Input => values.inputs = vec![input("input")].into_boxed_slice(),
            Self::MissingOutput => values.expected_outputs = Box::new([]),
            Self::ExtraOutput => {
                values.expected_outputs =
                    vec![capability_output(), capability_output()].into_boxed_slice();
            }
            Self::WrongName => set_capability_output(
                values,
                "wrong",
                ENGINE_PROTOCOL_CONTRACT_ID,
                "application/json",
            ),
            Self::WrongContract => set_capability_output(
                values,
                "capability_evidence",
                "kamerton:foreign:1.0",
                "application/json",
            ),
            Self::WrongMediaType => set_capability_output(
                values,
                "capability_evidence",
                ENGINE_PROTOCOL_CONTRACT_ID,
                "application/octet-stream",
            ),
        }
    }
}

#[derive(Clone, Copy)]
pub(in crate::runner) enum SelftestMutation {
    Configuration,
    Input,
    Output,
}

impl SelftestMutation {
    pub(in crate::runner) fn apply(self, values: &mut EngineRequestValues) {
        match self {
            Self::Configuration => values.configuration = object_with_member(),
            Self::Input => values.inputs = vec![input("input")].into_boxed_slice(),
            Self::Output => {
                values.expected_outputs =
                    vec![output("result", "kamerton:result:1.0", "application/json")]
                        .into_boxed_slice();
            }
        }
    }
}

pub(in crate::runner) fn valid_request(
    verb: &str,
    profile: EducationalExecutionProfile,
) -> EngineRequest {
    EngineRequest::new(valid_request_values(verb, profile))
}

pub(in crate::runner) fn valid_request_values(
    verb: &str,
    profile: EducationalExecutionProfile,
) -> EngineRequestValues {
    if verb == "reset-neurons" {
        super::super::reset::reset_request_test_support::values(profile)
    } else if verb == "apply-optimizer" {
        super::super::optimizer::apply_request::test_values(profile)
    } else {
        base_request_values(verb, profile)
    }
}

pub(in crate::runner) fn base_request_values(
    verb: &str,
    profile: EducationalExecutionProfile,
) -> EngineRequestValues {
    let (configuration, inputs, expected_outputs) = match verb {
        "capabilities" => (empty_object(), Vec::new(), vec![capability_output()]),
        "init" => (
            initialization_configuration(profile),
            initialization_inputs(),
            initialization_outputs(),
        ),
        "forward" => (
            graph_configuration(profile, false),
            vec![forward_input("parameters"), forward_input("input")],
            vec![output(
                "output",
                kamerton_tensorpack::CONTRACT_ID,
                kamerton_tensorpack::MEDIA_TYPE,
            )],
        ),
        "train-step" => (
            graph_configuration(profile, true),
            training_inputs(),
            training_request::REQUIRED_OUTPUTS
                .iter()
                .map(|name| {
                    let (contract, media) = training_request::output_role(name)
                        .unwrap_or_else(|| unreachable!("fixed output role"));
                    output(name, contract, media)
                })
                .collect(),
        ),
        "backward" => (
            graph_configuration(profile, true),
            ["parameters", "input", "target"]
                .map(forward_input)
                .to_vec(),
            ["backward_output", "gradient_snapshot"]
                .iter()
                .map(|name| {
                    output(
                        name,
                        kamerton_tensorpack::CONTRACT_ID,
                        kamerton_tensorpack::MEDIA_TYPE,
                    )
                })
                .collect(),
        ),
        "train" => {
            let mut inputs = training_inputs();
            inputs.retain(|input| !matches!(input.name(), "input" | "target"));
            let (input_bytes, target_bytes) = train_step_extents(profile);
            inputs.extend([
                sized_tensorpack_input("step_00000000_input", input_bytes),
                sized_tensorpack_input("step_00000000_target", target_bytes),
            ]);
            let outputs = train_request::FINAL_OUTPUTS
                .iter()
                .map(|name| {
                    let (contract, media) = training_request::output_role(name)
                        .unwrap_or_else(|| unreachable!("fixed train output role"));
                    output(name, contract, media)
                })
                .collect();
            (graph_configuration(profile, true), inputs, outputs)
        }
        _ => (empty_object(), Vec::new(), Vec::new()),
    };
    EngineRequestValues {
        contract_id: ENGINE_PROTOCOL_CONTRACT_ID.into(),
        request_id: "request-1".into(),
        verb: verb.into(),
        output_directory: "outputs".into(),
        requested_execution: exact_execution(profile),
        allow_substitution: false,
        configuration,
        inputs: inputs.into_boxed_slice(),
        expected_outputs: expected_outputs.into_boxed_slice(),
    }
}

fn graph_configuration(profile: EducationalExecutionProfile, loss: bool) -> ProtocolJsonValue {
    let bf16 = profile == EducationalExecutionProfile::BFloat16Conformance;
    let configured = super::super::optimizer::native_optimizer_test_support::configuration(
        crate::configuration::OptimizerVariant::AdamW32,
        bf16,
        0.01,
    );
    let configured = match configured {
        Ok(configuration) => configuration,
        Err(error) => unreachable!("fixed forward configuration refused: {error}"),
    };
    let bytes = match configured.serialize() {
        Ok(bytes) => bytes,
        Err(error) => unreachable!("fixed forward configuration projection refused: {error}"),
    };
    let text = String::from_utf8_lossy(&bytes);
    let text = if loss {
        text.into_owned()
    } else {
        text.replace(
            "\"loss_identity\":\"mean_squared_error\"",
            "\"loss_identity\":null",
        )
    };
    match super::super::json_parser::parse_json(text.as_bytes()) {
        Ok(configuration) => configuration,
        Err(error) => unreachable!("fixed forward configuration parse refused: {error}"),
    }
}

pub(in crate::runner) fn placeholder_input(
    role: &str,
    contract: &str,
    media: &str,
) -> ArtifactReference {
    ArtifactReference::new(
        role.into(),
        contract.into(),
        media.into(),
        format!("{role}.bin").into(),
        "1".into(),
        "0".repeat(64).into(),
    )
}

fn training_inputs() -> Vec<ArtifactReference> {
    training_request::REQUIRED_INPUTS
        .iter()
        .map(|role| {
            let (contract, media, _) = training_request::input_role(role)
                .unwrap_or_else(|| unreachable!("fixed input role"));
            placeholder_input(role, contract, media)
        })
        .collect()
}

fn forward_input(role: &str) -> ArtifactReference {
    sized_tensorpack_input(role, 1)
}

fn sized_tensorpack_input(role: &str, byte_count: usize) -> ArtifactReference {
    ArtifactReference::new(
        role.into(),
        kamerton_tensorpack::CONTRACT_ID.into(),
        kamerton_tensorpack::MEDIA_TYPE.into(),
        format!("{role}.tensorpack").into(),
        byte_count.to_string().into(),
        "0".repeat(64).into(),
    )
}

fn train_step_extents(profile: EducationalExecutionProfile) -> (usize, usize) {
    let bf16 = profile == EducationalExecutionProfile::BFloat16Conformance;
    let configured = match super::super::optimizer::native_optimizer_test_support::configuration(
        crate::configuration::OptimizerVariant::AdamW32,
        bf16,
        0.01,
    ) {
        Ok(configuration) => configuration,
        Err(error) => unreachable!("fixed train configuration refused: {error}"),
    };
    let model = configured.model_configuration();
    let batch = usize::try_from(
        configured
            .workload_configuration()
            .unwrap_or_else(|| unreachable!("fixed train workload absent"))
            .batch_size(),
    )
    .unwrap_or_else(|_| unreachable!("batch size negative"));
    let input_width =
        usize::try_from(model.input_width()).unwrap_or_else(|_| unreachable!("input width"));
    let output_width =
        usize::try_from(model.output_width()).unwrap_or_else(|_| unreachable!("output width"));
    let extent = |name: &str, dims: &[usize]| -> usize {
        let header = kamerton_tensorpack::FILE_HEADER_BYTE_COUNT
            + kamerton_tensorpack::TENSOR_RECORD_HEADER_BYTE_COUNT
            + dims.len() * size_of::<u64>()
            + name.len();
        let align = usize::try_from(kamerton_tensorpack::PAYLOAD_ALIGNMENT_BYTE_COUNT)
            .unwrap_or_else(|_| unreachable!("alignment"));
        header.next_multiple_of(align) + dims.iter().product::<usize>() * size_of::<f32>()
    };
    (
        extent("input", &[batch, input_width]),
        extent("target", &[batch, output_width]),
    )
}

fn initialization_configuration(profile: EducationalExecutionProfile) -> ProtocolJsonValue {
    let ProtocolJsonValue::Object(mut members) = graph_configuration(profile, true) else {
        unreachable!("fixed configuration is an object")
    };
    for (name, value) in &mut members {
        if name.as_ref() == "workload_configuration" {
            *value = ProtocolJsonValue::Null;
        }
    }
    ProtocolJsonValue::Object(members)
}

fn initialization_inputs() -> Vec<ArtifactReference> {
    vec![ArtifactReference::new(
        "initialization_input".into(),
        ENGINE_PROTOCOL_CONTRACT_ID.into(),
        "application/json".into(),
        "initialization-input.json".into(),
        "1".into(),
        "0".repeat(64).into(),
    )]
}

fn initialization_outputs() -> Vec<OutputDeclaration> {
    vec![
        output(
            "initialization_record",
            crate::configuration::INITIALIZATION_CONTRACT_ID,
            "application/json",
        ),
        output(
            "initial_parameters",
            kamerton_tensorpack::CONTRACT_ID,
            kamerton_tensorpack::MEDIA_TYPE,
        ),
        output(
            "initial_optimizer_state_tensorpack",
            kamerton_tensorpack::CONTRACT_ID,
            kamerton_tensorpack::MEDIA_TYPE,
        ),
        output(
            "initial_neuron_reset_ledger",
            "kamerton:optimizer_state:1.0",
            "application/json",
        ),
        output(
            "initial_optimizer_state",
            "kamerton:optimizer_state:1.0",
            "application/json",
        ),
    ]
}

pub(in crate::runner) fn request_with(
    verb: &str,
    requested_execution: ExecutionConfiguration,
    configuration: ProtocolJsonValue,
    inputs: Vec<ArtifactReference>,
    expected_outputs: Vec<OutputDeclaration>,
) -> EngineRequest {
    let mut values = valid_request_values(verb, EducationalExecutionProfile::Binary32Diagnostic);
    values.requested_execution = requested_execution;
    values.configuration = configuration;
    values.inputs = inputs.into_boxed_slice();
    values.expected_outputs = expected_outputs.into_boxed_slice();
    EngineRequest::new(values)
}

pub(in crate::runner) fn exact_execution(
    profile: EducationalExecutionProfile,
) -> ExecutionConfiguration {
    ExecutionConfiguration::new(execution_values(profile))
}

pub(in crate::runner) fn mutated_execution(
    field: ExecutionIdentityField,
) -> ExecutionConfiguration {
    let mut values = execution_values(EducationalExecutionProfile::Binary32Diagnostic);
    let changed: Box<str> = "unsupported".into();
    match field {
        ExecutionIdentityField::EngineId => values.engine_id = changed,
        ExecutionIdentityField::BackendId => values.backend_id = changed,
        ExecutionIdentityField::ProviderId => values.provider_id = changed,
        ExecutionIdentityField::ConfigurationId => values.configuration_id = changed,
        ExecutionIdentityField::TargetId => values.target_id = changed,
        _ => mutate_execution_detail(&mut values, field, changed),
    }
    ExecutionConfiguration::new(values)
}

fn mutate_execution_detail(
    values: &mut ExecutionConfigurationValues,
    field: ExecutionIdentityField,
    changed: Box<str>,
) {
    match field {
        ExecutionIdentityField::DeviceId => values.device_id = changed,
        ExecutionIdentityField::MasterDataType => values.master_dtype = changed,
        ExecutionIdentityField::ComputeDataType => values.compute_dtype = changed,
        ExecutionIdentityField::AccumulationDataType => values.accumulation_dtype = changed,
        ExecutionIdentityField::StorageDataType => values.storage_dtype = changed,
        ExecutionIdentityField::MaterializationPermission => {
            values.materialization_permission = changed;
        }
        _ => unreachable!("execution field was handled by the primary mutation partition"),
    }
}

pub(in crate::runner) fn input(name: &str) -> ArtifactReference {
    ArtifactReference::new(
        name.into(),
        "kamerton:test_input:1.0".into(),
        "application/octet-stream".into(),
        "input.bin".into(),
        "1".into(),
        "0000000000000000000000000000000000000000000000000000000000000000".into(),
    )
}

pub(in crate::runner) fn empty_object() -> ProtocolJsonValue {
    ProtocolJsonValue::Object(Box::new([]))
}

fn execution_values(profile: EducationalExecutionProfile) -> ExecutionConfigurationValues {
    let (configuration_id, compute_dtype, storage_dtype) = match profile {
        EducationalExecutionProfile::Binary32Diagnostic => {
            ("rust_educational_cpu_scalar_fp32", "fp32", "fp32")
        }
        EducationalExecutionProfile::BFloat16Conformance => {
            ("rust_educational_cpu_scalar_bf16", "bf16", "bf16")
        }
    };
    ExecutionConfigurationValues {
        engine_id: "rust_educational".into(),
        backend_id: "cpu_scalar".into(),
        provider_id: "project_owned_scalar".into(),
        configuration_id: configuration_id.into(),

        target_id: "cpu".into(),
        device_id: "host_cpu".into(),
        master_dtype: "fp32".into(),
        compute_dtype: compute_dtype.into(),
        accumulation_dtype: "fp32".into(),
        storage_dtype: storage_dtype.into(),
        materialization_permission: "forbid".into(),
    }
}

fn capability_output() -> OutputDeclaration {
    output(
        "capability_evidence",
        ENGINE_PROTOCOL_CONTRACT_ID,
        "application/json",
    )
}

fn set_capability_output(
    values: &mut EngineRequestValues,
    name: &str,
    contract_id: &str,
    media_type: &str,
) {
    values.expected_outputs = vec![output(name, contract_id, media_type)].into_boxed_slice();
}

fn output(name: &str, contract_id: &str, media_type: &str) -> OutputDeclaration {
    OutputDeclaration::new(
        name.into(),
        contract_id.into(),
        media_type.into(),
        "outputs/result.json".into(),
    )
}

fn object_with_member() -> ProtocolJsonValue {
    ProtocolJsonValue::Object(
        vec![("value".into(), ProtocolJsonValue::Boolean(true))].into_boxed_slice(),
    )
}
