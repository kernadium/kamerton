//! Executable train admission and the one retained owner ordinary and framed requests share.

use kamerton_configuration::{AdmittedConfiguration, InitializationRecord};
use kamerton_contracts::v1::EngineRequest;
use kamerton_host_runner::{
    ordinary_session::PreparedSession, request_roles::train_sequence::TrainWork,
};

use super::apply_inputs::{self, Input};
use super::capability_admission::{self, CapabilityRequirement};
use super::graph_tensors::{self, RequiredStepBatch};
use super::optimizer_transaction::SourceState;
use super::resident_train::{PreparedTrain, TrainCaptureContext};
use super::runtime_adapter;
use super::train_request::{self, TrainPair};
use super::{
    artifact_authentication::AuthenticatedInputs,
    operation_failure::OperationFailure,
    verb_publication::{PreparedOutcome, StateVerb},
};

/// Every train input after authentication and admission; decoded payloads move into the owner.
pub(super) struct TrainInputs<'input> {
    pub(super) parameters: Input<'input>,
    pub(super) state: SourceState<'input>,
    pub(super) freeze: Input<'input>,
    pub(super) initialization: InitializationRecord,
    pub(super) frozen_ordinals: Vec<u64>,
    pub(super) steps: Vec<(TrainPair<'input>, RequiredStepBatch<'input>)>,
}

/// Ordinary train uses the identical retained owner, with one complete contiguous RUN.
pub(super) fn prepare(verb: &mut StateVerb<'_>) -> PreparedOutcome {
    let mut prepared = prepare_resident(
        verb.context.request,
        verb.context.authenticated,
        verb.context.runtime_route,
        &mut verb.admitted_source_configuration,
    )?;
    prepared.run(prepared.work_limit())?;
    prepared.finish()
}

/// Admits the same route/inputs before constructing a real native training owner.
pub(super) fn prepare_resident(
    request: &EngineRequest,
    authenticated: &AuthenticatedInputs,
    runtime_route: crate::engine::CubeClRuntimeRoute,
    admitted_source: &mut Option<String>,
) -> Result<PreparedTrain, OperationFailure> {
    let admission = train_request::admit(request).map_err(OperationFailure::usage)?;
    let work = TrainWork::exact(admission.steps.len());
    prepare_admitted(
        request,
        authenticated,
        runtime_route,
        admission,
        work,
        admitted_source,
    )
}

/// Admits either a non-cyclic or cyclic `--ordinary-session` training owner.
pub(super) fn prepare_resident_session(
    request: &EngineRequest,
    authenticated: &AuthenticatedInputs,
    runtime_route: crate::engine::CubeClRuntimeRoute,
    admitted_source: &mut Option<String>,
) -> Result<PreparedTrain, OperationFailure> {
    let admission = train_request::admit_session(request).map_err(OperationFailure::usage)?;
    let work = TrainWork::for_session(request, authenticated, admission.steps.len())
        .map_err(OperationFailure::from_host)?;
    prepare_admitted(
        request,
        authenticated,
        runtime_route,
        admission,
        work,
        admitted_source,
    )
}

fn prepare_admitted(
    request: &EngineRequest,
    authenticated: &AuthenticatedInputs,
    runtime_route: crate::engine::CubeClRuntimeRoute,
    admission: train_request::TrainAdmission<'_>,
    work: TrainWork,
    admitted_source: &mut Option<String>,
) -> Result<PreparedTrain, OperationFailure> {
    runtime_adapter::require_compiled_route(runtime_route)?;
    let execution = request.requested_execution();
    for dtype in [execution.storage_dtype(), execution.master_dtype()] {
        capability_admission::admit(runtime_route, CapabilityRequirement::Storage(dtype))?;
    }
    let configuration = admission.configuration;
    let inputs = admit_inputs(request, authenticated, &configuration, admission.steps)?;
    let prepared = runtime_adapter::run_on_route(runtime_route, "the operation", |device| {
        PreparedTrain::capture(
            device,
            TrainCaptureContext {
                route: runtime_route,
                request,
                authenticated,
            },
            configuration,
            inputs,
            work,
            admitted_source,
        )
    });
    prepared.map_err(|mut failure| {
        failure.source_configuration = admitted_source.clone();
        failure
    })
}

pub(super) fn admit_inputs<'input>(
    request: &'input EngineRequest,
    authenticated: &'input AuthenticatedInputs,
    configuration: &AdmittedConfiguration,
    pairs: Vec<TrainPair<'input>>,
) -> Result<TrainInputs<'input>, OperationFailure> {
    let training = apply_inputs::admit_training_state(request, authenticated, configuration)?;
    let steps = pairs
        .into_iter()
        .map(|pair| {
            let roles = (pair.input.name(), pair.target.name());
            graph_tensors::train_step_batch(request, authenticated, configuration, roles)
                .map(|batch| (pair, batch))
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(TrainInputs {
        parameters: training.parameters,
        state: training.state,
        initialization: training.initialization,
        frozen_ordinals: training.frozen_ordinals,
        freeze: training.freeze,
        steps,
    })
}

#[cfg(test)]
mod when_train_input_precedence_is_enforced_tests {
    use super::*;
    use crate::runner::process::operation_failure::OperationFailureClass;
    use crate::runner::process::parse_request;
    use crate::runner::process::request_test_support::{
        EXECUTION, OPTIMIZER, PROTOCOL, SINGLE_BLOCK_MODEL, STATE, TENSORPACK, WORKLOAD,
        single_block_step_extent,
    };
    use kamerton_configuration::{AuthenticatedInitializationInput, InitializationRecord};
    use kamerton_contracts::v1::{
        ArtifactReference, ProtocolJsonValue, canonicalize_protocol_json,
    };
    use kamerton_cryptography::sha256_hex;
    use kamerton_runner_support::authenticate_memory_inputs;

    fn train_request_bytes(
        init_bytes: &[u8],
        freeze_bytes: &[u8],
        step_input_bytes: &[u8],
    ) -> Vec<u8> {
        let entry = |name: &str, (contract, media): (&str, &str), bytes: &[u8]| {
            format!(
                r#"{{"byte_count":"{}","contract_id":"{contract}","media_type":"{media}","name":"{name}","path":"{name}.bin","sha256":"{}"}}"#,
                bytes.len(),
                sha256_hex(bytes)
            )
        };
        let step_target_bytes = vec![0_u8; single_block_step_extent(false)];
        let init_contract = ("kamerton:initialization:1.0", "application/json");
        let inputs = [
            entry("freeze_selection", PROTOCOL, freeze_bytes),
            entry("initialization_record", init_contract, init_bytes),
            entry("neuron_reset_ledger", STATE, b"{}"),
            entry("optimizer_state", STATE, b"{}"),
            entry("optimizer_state_tensorpack", TENSORPACK, b"s"),
            entry("parameters", TENSORPACK, b"p"),
            entry("step_00000000_input", TENSORPACK, step_input_bytes),
            entry("step_00000000_target", TENSORPACK, &step_target_bytes),
        ]
        .join(",");
        let outputs = [
            ("next_neuron_reset_ledger", STATE),
            ("next_optimizer_state", STATE),
            ("next_optimizer_state_tensorpack", TENSORPACK),
            ("next_parameters", TENSORPACK),
        ]
        .into_iter()
        .map(|(role, (contract, media))| {
            format!(
                r#"{{"contract_id":"{contract}","media_type":"{media}","name":"{role}","path":"outputs/{role}.bin"}}"#
            )
        })
        .collect::<Vec<_>>()
        .join(",");
        format!(
            r#"{{"allow_substitution":false,"configuration":{{"contract_id":"kamerton:configuration:1.0","execution_configuration":{EXECUTION},"model_configuration":{SINGLE_BLOCK_MODEL},"optimizer_configuration":{OPTIMIZER},"workload_configuration":{WORKLOAD}}},"contract_id":"kamerton:engine_protocol:1.0","expected_outputs":[{outputs}],"inputs":[{inputs}],"output_directory":"outputs","request_id":"train-prec","requested_execution":{EXECUTION},"verb":"train"}}"#
        )
        .into_bytes()
    }

    fn valid_init_record_bytes(
        configuration: &AdmittedConfiguration,
    ) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
        let seed_bytes = br#"{"parameter_seed":"0x0000000000000123"}"#;
        let input = AuthenticatedInitializationInput::admit(
            seed_bytes,
            seed_bytes.len() as u64,
            &sha256_hex(seed_bytes),
        )?;
        let make_ref = |role: &str| {
            ArtifactReference::new(
                role.into(),
                "kamerton:tensorpack:1.0".into(),
                "application/vnd.kamerton.tensorpack.v1".into(),
                format!("{role}.bin").into(),
                "1".into(),
                "0".repeat(64).into(),
            )
        };
        let record = InitializationRecord::create(
            configuration.model_configuration(),
            &input,
            make_ref("initial_parameters"),
            &"1".repeat(64),
            Some(make_ref("initial_optimizer_state_tensorpack")),
        )?;
        Ok(record.serialize()?)
    }

    fn run_admit(
        init_bytes: &[u8],
        freeze_bytes: &[u8],
        step_input_bytes: &[u8],
    ) -> Result<OperationFailure, Box<dyn std::error::Error>> {
        let request = parse_request(&train_request_bytes(
            init_bytes,
            freeze_bytes,
            step_input_bytes,
        ))?;
        let admission = train_request::admit(&request)?;
        let step_target_bytes = vec![0_u8; single_block_step_extent(false)];
        let entries: [(&str, &[u8]); 8] = [
            ("freeze_selection", freeze_bytes),
            ("initialization_record", init_bytes),
            ("optimizer_state", b"{}"),
            ("optimizer_state_tensorpack", b"s"),
            ("parameters", b"p"),
            ("neuron_reset_ledger", b"{}"),
            ("step_00000000_input", step_input_bytes),
            ("step_00000000_target", &step_target_bytes),
        ];
        let roles = [
            "freeze_selection",
            "initialization_record",
            "optimizer_state",
            "optimizer_state_tensorpack",
            "parameters",
            "neuron_reset_ledger",
            "step_00000000_input",
            "step_00000000_target",
        ];
        let authenticated = authenticate_memory_inputs(&request, &entries, &roles)
            .map_err(|error| format!("{error:?}"))?;
        let Err(failure) = admit_inputs(
            &request,
            &authenticated,
            &admission.configuration,
            admission.steps,
        ) else {
            return Err("expected admit_inputs refusal".into());
        };
        Ok(failure)
    }

    #[test]
    fn should_refuse_initialization_and_freeze_before_decoding_step_batches()
    -> Result<(), Box<dyn std::error::Error>> {
        // Given: valid initialization_record and freeze_selection bytes alongside malformed ones.
        let corrupt_step = vec![b'x'; single_block_step_extent(true)];
        let base = parse_request(&train_request_bytes(b"{}", b"{}", &corrupt_step))?;
        let admission = train_request::admit(&base)?;
        let valid_init = valid_init_record_bytes(&admission.configuration)?;
        let valid_freeze = canonicalize_protocol_json(&ProtocolJsonValue::Object(
            vec![(
                "frozen_cohort_ordinals".into(),
                ProtocolJsonValue::Array(Vec::new().into()),
            )]
            .into(),
        ))?;

        // When: initialization_record, freeze_selection, and step_00000000_input fail in turn.
        let bad_init = run_admit(b"{bad", b"{bad", &corrupt_step)?;
        let bad_freeze = run_admit(&valid_init, b"{bad", &corrupt_step)?;
        let bad_step = run_admit(&valid_init, &valid_freeze, &corrupt_step)?;

        // Then: initialization_record wins first, freeze_selection second, and step decoding third.
        assert_eq!(bad_init.class, OperationFailureClass::Io);
        assert_eq!(
            bad_init.message,
            "configuration syntax is invalid: configuration fields or syntax are not canonical"
        );
        assert_eq!(bad_freeze.class, OperationFailureClass::Usage);
        assert_eq!(
            bad_freeze.message,
            "freeze selection is not canonical protocol JSON"
        );
        assert_eq!(bad_step.class, OperationFailureClass::Io);
        assert_eq!(
            bad_step.message,
            "TensorPack format is invalid: magic, version, alignment, or file flags"
        );
        Ok(())
    }
}
