//! Capability-only cycles on every compiled, present route; never substitutes another device.

use crate::engine::{BurnResidentPredictionOwner, initialize_selected_unregistered};
use kamerton_configuration::{AdmittedConfiguration, AuthenticatedInitializationInput};
use kamerton_contracts::v1::{
    ExecutionConfiguration, TensorShape, TrainingStateResidencyInventory,
    TrainingStateResidencyRow, TrainingStateResidencyStatus, canonicalize_protocol_json,
    parse_json,
    snapshot_json::{object, string},
};
use kamerton_cryptography::sha256_hex;
use kamerton_host_runner::request_roles::forward_sequence;
use std::error::Error;

#[cfg(all(test, feature = "cpu"))]
thread_local! {
    static EXECUTION_WITNESSES: std::cell::RefCell<Vec<Box<dyn Fn() -> u64>>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

pub(super) fn observe() -> Result<TrainingStateResidencyInventory, Box<dyn Error>> {
    let routes = super::execution::offerings();
    let mut rows = Vec::new();
    for route in &routes {
        let status = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| probe(route)))
            .map_err(|_| std::io::Error::other("Burn resident capability probe panicked"))??;
        rows.push(TrainingStateResidencyRow::new(route.clone(), status));
    }
    Ok(TrainingStateResidencyInventory::new(&routes, rows)?)
}

fn probe(route: &ExecutionConfiguration) -> Result<TrainingStateResidencyStatus, Box<dyn Error>> {
    match route.backend_id() {
        #[cfg(feature = "cpu")]
        "burn_flex" => {}
        #[cfg(feature = "rocm")]
        "burn_rocm" => {
            use burn_cubecl::cubecl::device::DeviceUnavailable;
            match burn_cubecl::CubeDevice::rocm(0) {
                Ok(_) => {}
                Err(DeviceUnavailable::NotLinked(_) | DeviceUnavailable::NoSuchDevice { .. }) => {
                    return Ok(TrainingStateResidencyStatus::NotStarted);
                }
            }
        }
        _ => {
            return Err(
                std::io::Error::other("resident inventory names an uncompiled backend").into(),
            );
        }
    }
    // Device absence is the only normal skip. Setup, execution and witness defects propagate.
    execute(route)?;
    Ok(TrainingStateResidencyStatus::Implemented)
}

fn execute(route: &ExecutionConfiguration) -> Result<(), Box<dyn Error>> {
    // Derived support-only fixture: the existing 2-wide, 2-block GPU graph shape,
    // two distinct inputs and two complete cycles. No 1x1 CubeK setup assumption.
    // This is execution/residency evidence, not numerical qualification or a timing sample.
    let configuration = configuration(route)?;
    let bytes = b"{\"parameter_seed\":\"0x0000000000000007\"}";
    let initialization =
        AuthenticatedInitializationInput::admit(bytes, bytes.len() as u64, &sha256_hex(bytes))?;
    let engine = initialize_selected_unregistered(&configuration, &initialization)?;
    let mut owner = owner(engine)?;
    let shape = TensorShape::new(&[2, 2])?;
    let _output = forward_sequence::run_cycles(
        &mut owner,
        &[[0.25, -0.5, 0.75, 1.0], [-0.5, 0.75, 1.0, -0.25]],
        4,
        |owner, value| {
            owner
                .predict(&shape, value, "resident-capability-cycle")
                .map_err(super::outcome::operation_error)
        },
        BurnResidentPredictionOwner::completed_forward_count,
    )?;
    Ok(())
}

fn owner(
    engine: crate::engine::InitializedBurnEngine,
) -> Result<BurnResidentPredictionOwner, crate::engine::BurnResidentPredictionError> {
    let owner = BurnResidentPredictionOwner::new(engine)?;
    #[cfg(all(test, feature = "cpu"))]
    EXECUTION_WITNESSES.with(|witnesses| {
        witnesses
            .borrow_mut()
            .push(owner.actual_projection_counter());
    });
    Ok(owner)
}

pub(super) fn configuration(
    route: &ExecutionConfiguration,
) -> Result<AdmittedConfiguration, Box<dyn Error>> {
    let model = parse_json(br#"{"block_count":2,"input_width":2,"intermediate_width":2,"model_width":2,"output_bias":false,"output_width":2,"rms_epsilon":0.25}"#)?;
    let workload = parse_json(br#"{"batch_size":2,"loss_identity":null}"#)?;
    let bytes = canonicalize_protocol_json(&object(vec![
        ("contract_id", string(kamerton_configuration::CONTRACT_ID)),
        ("execution_configuration", route.to_protocol_json()),
        ("model_configuration", model),
        (
            "optimizer_configuration",
            kamerton_contracts::v1::ProtocolJsonValue::Null,
        ),
        ("workload_configuration", workload),
    ]))?;
    Ok(AdmittedConfiguration::admit(
        &bytes,
        bytes.len() as u64,
        &sha256_hex(&bytes),
    )?)
}

#[cfg(all(test, feature = "cpu"))]
#[path = "resident_observation/when_resident_support_is_observed_tests.rs"]
mod when_resident_support_is_observed_tests;
