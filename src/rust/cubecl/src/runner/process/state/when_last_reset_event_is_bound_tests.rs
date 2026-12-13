//! Host-side CubeCL last_reset_event binding and bounded request-envelope parsing contracts.

use std::error::Error;

use cubecl::cpu::CpuDevice;
use kamerton_configuration::OptimizerVariant;
use kamerton_runner_support::authenticate_memory_inputs;

use super::last_reset_event::{require_bound, supplied};
use super::operation_failure::OperationFailureClass;
use super::request_test_support::{
    PROTOCOL, STATE, artifact_ref, envelope_request, hip_configuration,
};
use super::snapshot_lineage_test_support::class_of;
use super::{RequestParseFailureClass, parse_request};
use crate::engine::test_support::{initialization_input, initialization_record, next_generation};
use crate::optimizer::{
    OptimizerNeuronResetGenerationLedger, OptimizerResetCoordinate, create_state,
};
use crate::runner::when_training_state_is_composed_tests::training_state;
use crate::runner::{CubeClResetMaterialProvider, CubeClTrainingState};
use crate::{CubeClOptimizerAllocationPort, initialize};

fn fresh_empty_ledger_state() -> Result<CubeClTrainingState, Box<dyn Error>> {
    let init_cfg = hip_configuration(true, false)?;
    let cfg = hip_configuration(true, true)?;
    let engine = initialize(
        &cubecl::Device::Cpu(CpuDevice),
        &init_cfg,
        &initialization_input(0x11)?,
    )?;
    let opt = cfg.optimizer_configuration().ok_or("opt")?;
    let port = CubeClOptimizerAllocationPort::new(&engine);
    let opt_state = create_state(
        opt,
        cfg.model_configuration(),
        engine.parameter_registry(),
        &port,
    )?;
    let rec = initialization_record(&cfg, engine.parameter_generation_id().as_str())?;
    let root = kamerton_cryptography::sha256_hex(&rec.serialize()?);
    let ledger = OptimizerNeuronResetGenerationLedger::root(&root)?;
    Ok(CubeClTrainingState::new(
        cfg, rec, engine, opt_state, ledger,
    )?)
}

#[test]
fn should_require_and_bind_last_reset_event_exactly_when_ledger_has_entries()
-> Result<(), Box<dyn Error>> {
    // Given: one empty-ledger state and one post-reset training state with its canonical event.
    let fresh = fresh_empty_ledger_state()?;
    let empty_ledger = artifact_ref("neuron_reset_ledger", STATE, b"empty");
    let mut state = training_state(
        &cubecl::Device::Cpu(CpuDevice),
        2,
        3,
        OptimizerVariant::AdamW32,
    )?;
    let generation = state.engine().parameter_generation_id().as_str().to_owned();
    let candidate = state.prepare_optimizer_reset(
        &[OptimizerResetCoordinate::new(0, 1)],
        (&"a".repeat(64), None),
        &CubeClResetMaterialProvider::new(
            state.configuration(),
            state.initialization_record(),
            &generation,
        ),
        &next_generation("process-last-reset-bind")?,
    )?;
    state.adopt_optimizer_reset(candidate)?;
    let pub_reset = state.last_reset_publication().ok_or("publication")?;
    let event_bytes = pub_reset.event_payload().to_vec();
    let ledger_ref = artifact_ref(
        "neuron_reset_ledger",
        STATE,
        pub_reset.generation_ledger_payload(),
    );
    let wrong_ledger = artifact_ref("neuron_reset_ledger", STATE, b"other");
    let cfg = hip_configuration(true, true)?;
    let req_with = envelope_request(
        "apply-optimizer",
        &cfg,
        vec![artifact_ref("last_reset_event", PROTOCOL, &event_bytes)],
        &[],
    )?;
    let req_without = envelope_request("apply-optimizer", &cfg, vec![], &[])?;
    let auth_ok = authenticate_memory_inputs(
        &req_with,
        &[("last_reset_event", &event_bytes)],
        &["last_reset_event"],
    )
    .map_err(|e| format!("{e:?}"))?;
    let auth_missing =
        authenticate_memory_inputs(&req_with, &[("last_reset_event", &event_bytes)], &[])
            .map_err(|e| format!("{e:?}"))?;
    let auth_empty =
        authenticate_memory_inputs(&req_without, &[], &[]).map_err(|e| format!("{e:?}"))?;
    // When: evaluate supplied extraction and require_bound across empty, post-reset, and broken inputs.
    let empty_ok = require_bound(None, &fresh, &empty_ledger);
    let empty_extra = require_bound(Some(b"{}"), &fresh, &empty_ledger);
    let after_missing = require_bound(None, &state, &ledger_ref);
    let after_valid = require_bound(Some(&event_bytes), &state, &ledger_ref);
    let after_malformed = require_bound(Some(b"{"), &state, &ledger_ref);
    let after_wrong_ledger = require_bound(Some(&event_bytes), &state, &wrong_ledger);
    // Then: presence matches ledger emptiness, exact event binds, malformed is Io, mismatch is Usage.
    assert!(empty_ok.is_ok() && after_valid.is_ok());
    assert_eq!(class_of(empty_extra), Some(OperationFailureClass::Usage));
    assert_eq!(class_of(after_missing), Some(OperationFailureClass::Usage));
    assert_eq!(class_of(after_malformed), Some(OperationFailureClass::Io));
    assert_eq!(
        class_of(after_wrong_ledger),
        Some(OperationFailureClass::Usage)
    );
    assert_eq!(supplied(&req_without, &auth_empty).ok(), Some(None));
    assert_eq!(
        supplied(&req_with, &auth_ok).ok(),
        Some(Some(event_bytes.as_slice()))
    );
    assert_eq!(
        class_of(supplied(&req_with, &auth_missing)),
        Some(OperationFailureClass::Io)
    );
    Ok(())
}

#[test]
fn should_refuse_empty_oversized_malformed_and_incomplete_request_documents() {
    // Given: empty bytes, oversized (>16 MiB) bytes, malformed JSON, and an incomplete JSON object.
    let oversized = vec![b' '; 16 * 1024 * 1024 + 1];
    // When: parse each invalid document through the bounded process request parser.
    let empty = parse_request(b"").err().map(|e| e.failure_class());
    let too_big = parse_request(&oversized).err().map(|e| e.failure_class());
    let malformed = parse_request(b"{").err().map(|e| e.failure_class());
    let incomplete = parse_request(b"{}").err().map(|e| e.failure_class());
    // Then: transport/JSON errors classify as IoOrFormat and missing schema fields as UsageOrConfiguration.
    assert_eq!(empty, Some(RequestParseFailureClass::IoOrFormat));
    assert_eq!(too_big, Some(RequestParseFailureClass::IoOrFormat));
    assert_eq!(malformed, Some(RequestParseFailureClass::IoOrFormat));
    assert_eq!(
        incomplete,
        Some(RequestParseFailureClass::UsageOrConfiguration)
    );
}
