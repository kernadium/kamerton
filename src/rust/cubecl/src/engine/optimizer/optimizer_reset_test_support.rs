//! Independent host fixtures for the rust_cubecl resident optimizer-reset boundary.

use std::cell::Cell;
use std::error::Error;

use kamerton_configuration::{
    AdmittedConfiguration, GraphParameterRole, OptimizerVariant, ParameterShapePlan,
};
use kamerton_cryptography::sha256_hex;
use kamerton_host_optimizer::reset::resident_test_support::{
    ResetSliceFault, build_reset_material_result, build_reset_material_slice,
};
use kamerton_tensorpack::{
    TensorName, TensorPackResourceBudget, TensorRecord, decode_tensorpack, encode_tensorpack,
};

use crate::optimizer::load_test_support::{
    OptimizerStateLoadFixture, load_fixture, training_configuration,
};
use crate::optimizer::{
    OptimizerResetAuthorityValues, OptimizerResetCoordinate, OptimizerResetError,
    OptimizerResetMaterialProvider, OptimizerResetMaterialProviderError,
    OptimizerResetMaterialRequest, OptimizerResetMaterialResult, OptimizerResetRequest,
    OptimizerResetSelection, OptimizerResetSliceMaterial,
};

pub(crate) const INITIALIZATION_SHA256: &str =
    "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
pub(crate) const ACTION_SHA256: &str =
    "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
pub(crate) const POLICY_SHA256: &str =
    "dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd";
const PARAMETER_SEED: &str = "0x0000000000000000";

#[derive(Clone, Copy)]
pub(crate) enum ProviderFault {
    None,
    WrongDigest,
}

pub(crate) struct DeterministicMaterialProvider {
    plan: ParameterShapePlan,
    fault: ProviderFault,
    calls: Cell<usize>,
}

impl DeterministicMaterialProvider {
    pub(crate) const fn new(plan: ParameterShapePlan, fault: ProviderFault) -> Self {
        Self {
            plan,
            fault,
            calls: Cell::new(0),
        }
    }

    pub(crate) fn calls(&self) -> usize {
        self.calls.get()
    }
}

impl OptimizerResetMaterialProvider for DeterministicMaterialProvider {
    fn materialize(
        &self,
        request: &OptimizerResetMaterialRequest,
    ) -> Result<OptimizerResetMaterialResult, OptimizerResetMaterialProviderError> {
        self.calls.set(self.calls.get() + 1);
        let mut slices = Vec::new();
        for selection in request.selections() {
            slices.push(material_slice(&self.plan, selection, self.fault)?);
        }
        Ok(build_reset_material_result(request, slices))
    }
}

pub(crate) fn initialized_load_fixture(
    device: &cubecl::Device,
    width: i32,
    intermediate_width: i32,
    variant: OptimizerVariant,
) -> Result<
    (
        AdmittedConfiguration,
        super::InitializedCubeClEngine,
        OptimizerStateLoadFixture,
    ),
    Box<dyn Error>,
> {
    let configuration = training_configuration(width, intermediate_width, variant)?;
    let engine = super::initialize(
        device,
        &crate::engine::test_support::initialization_configuration(&configuration)?,
        &crate::engine::test_support::initialization_input(0)?,
    )?;
    let fixture = load_fixture(&configuration, engine.parameter_generation_id().as_str())?;
    Ok((configuration, engine, fixture))
}

pub(crate) fn reset_configuration(
    width: i32,
    intermediate_width: i32,
    variant: OptimizerVariant,
) -> Result<AdmittedConfiguration, Box<dyn Error>> {
    training_configuration(width, intermediate_width, variant)
}

pub(crate) fn nonfresh_fixture(
    configuration: &AdmittedConfiguration,
    parameter_generation_id: &str,
) -> Result<OptimizerStateLoadFixture, Box<dyn Error>> {
    let mut fixture = load_fixture(configuration, parameter_generation_id)?;
    fixture.make_nonzero()?;
    fixture.replace_state(seed_state_records(&fixture.state_bytes)?)?;
    let record =
        super::test_support::initialization_record(configuration, parameter_generation_id)?;
    let ledger = String::from_utf8(fixture.ledger_bytes.clone())?
        .replace(INITIALIZATION_SHA256, &record.sha256()?);
    fixture.replace_ledger(ledger.into_bytes())?;
    Ok(fixture)
}

pub(crate) fn reset_request<'input>(
    configuration: &'input AdmittedConfiguration,
    initialization: (
        &'input kamerton_configuration::InitializationRecord,
        &'input str,
    ),
    current_parameter_generation_id: &'input str,
    selected_coordinates: &'input [OptimizerResetCoordinate],
    ledger_payload: &'input [u8],
    ledger_sha256: &'input str,
) -> Result<OptimizerResetRequest<'input>, OptimizerResetError> {
    Ok(OptimizerResetRequest::new(
        initialization.0,
        selected_coordinates,
        ledger_payload,
        OptimizerResetAuthorityValues {
            configuration_identity: "kamerton:configuration:1.0",
            configuration_sha256: configuration.configuration_sha256(),
            current_parameter_generation_id,
            parameter_seed_identity: PARAMETER_SEED,
            generation_ledger_sha256: ledger_sha256,
            initialization_event_identity_sha256: initialization.1,
            action_identity_sha256: ACTION_SHA256,
            policy_identity_sha256: Some(POLICY_SHA256),
            neuron_reset_prng_id: crate::optimizer::neuron_reset_prng_identity()
                .map_err(OptimizerResetError::InvalidAuthority)?,
        },
    ))
}

pub(super) fn material_value(
    role: GraphParameterRole,
    selection: &OptimizerResetSelection,
    axis_index: u64,
) -> Result<f32, Box<dyn Error>> {
    let base = match role {
        GraphParameterRole::BlockUpProjectionWeight => 100.0_f32,
        GraphParameterRole::BlockGateProjectionWeight => -200.0_f32,
        GraphParameterRole::BlockDownProjectionWeight => 300.0_f32,
        _ => return Err("non-reset parameter role".into()),
    };
    Ok(base
        + selection.coordinate().intermediate_index() as f32 * 10.0
        + selection.neuron_reset_generation() as f32
        + axis_index as f32 * 0.25)
}

pub(super) fn decode_records(bytes: &[u8]) -> Result<Vec<TensorRecord>, Box<dyn Error>> {
    Ok(decode_tensorpack(
        bytes,
        &sha256_hex(bytes),
        TensorPackResourceBudget::new(u64::MAX, u32::MAX, u64::MAX),
    )?)
}

fn material_slice(
    plan: &ParameterShapePlan,
    selection: &OptimizerResetSelection,
    fault: ProviderFault,
) -> Result<OptimizerResetSliceMaterial, OptimizerResetMaterialProviderError> {
    let shared_fault = match fault {
        ProviderFault::None => ResetSliceFault::None,
        ProviderFault::WrongDigest => ResetSliceFault::WrongUpDigest,
    };
    build_reset_material_slice(plan, selection, shared_fault, |role, sel, axis| {
        material_value(role, sel, axis).ok()
    })
    .ok_or(OptimizerResetMaterialProviderError)
}

fn seed_state_records(bytes: &[u8]) -> Result<Vec<u8>, Box<dyn Error>> {
    let mut records = Vec::new();
    for record in decode_records(bytes)? {
        let payload = seeded_payload(record.name().as_str(), record.payload())?;
        records.push(TensorRecord::new(
            TensorName::parse(record.name().as_str())?,
            record.data_type(),
            record.dimensions().to_vec(),
            payload,
        )?);
    }
    Ok(encode_tensorpack(records)?)
}

fn seeded_payload(name: &str, current: &[u8]) -> Result<Vec<u8>, Box<dyn Error>> {
    if name.ends_with(".moment_code") {
        return Ok(seeded_codes(name, current.len()));
    }
    if name.ends_with(".moment_scale") {
        return binary32_payload(current.len() / 4, |index| {
            0.25_f32 + index as f32 * 0.015625_f32
        });
    }
    if name.ends_with(".first_moment") {
        return binary32_payload(current.len() / 4, |index| {
            0.25_f32 + (index % 7) as f32 * 0.03125_f32
        });
    }
    if name.ends_with(".second_moment") {
        return binary32_payload(current.len() / 4, |index| {
            0.5_f32 + (index % 5) as f32 * 0.0625_f32
        });
    }
    if name == "optimizer_state.first_beta_product" {
        return binary32_payload(current.len() / 4, |_| 0.5);
    }
    if name == "optimizer_state.second_beta_product" {
        return binary32_payload(current.len() / 4, |_| 0.25);
    }
    if name == "optimizer_state.update_count" {
        return Ok(73_u64.to_le_bytes().to_vec());
    }
    Ok(current.to_vec())
}

fn seeded_codes(name: &str, count: usize) -> Vec<u8> {
    let signed = name.contains(".first_moment.");
    (0..count)
        .map(|index| match index % 256 {
            0 if signed => 0,
            0 => 255,
            1 => 255,
            offset if signed => u8::try_from(offset).unwrap_or(128),
            offset => u8::try_from(255 - offset).unwrap_or(0),
        })
        .collect()
}

fn binary32_payload(count: usize, value: impl Fn(usize) -> f32) -> Result<Vec<u8>, Box<dyn Error>> {
    let mut payload = Vec::new();
    payload.try_reserve_exact(count.checked_mul(4).ok_or("extent")?)?;
    for index in 0..count {
        payload.extend_from_slice(&value(index).to_bits().to_le_bytes());
    }
    Ok(payload)
}
