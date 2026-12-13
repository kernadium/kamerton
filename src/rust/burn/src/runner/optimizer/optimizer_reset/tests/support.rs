//! Independent material provider and TensorPack helpers for rust_burn reset tests.

use std::{cell::Cell, error::Error};

use kamerton_configuration::{GraphParameterRole, ParameterShapePlan};
use kamerton_cryptography::sha256_hex;
use kamerton_host_optimizer::reset::resident_test_support::{
    ResetSliceFault, build_reset_material_result, build_reset_material_slice,
};
use kamerton_tensorpack::{TensorPackResourceBudget, TensorRecord, decode_tensorpack};

use crate::optimizer::{
    OptimizerResetMaterialProvider, OptimizerResetMaterialProviderError,
    OptimizerResetMaterialRequest, OptimizerResetMaterialResult, OptimizerResetSelection,
    OptimizerResetSliceMaterial,
};

pub(super) const ACTION_SHA256: &str =
    "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
pub(super) const POLICY_SHA256: &str =
    "dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd";

#[derive(Clone, Copy)]
pub(super) enum ProviderFault {
    None,
    WrongDigest,
    Nonfinite(f32),
}

pub(super) struct DeterministicMaterialProvider {
    plan: ParameterShapePlan,
    fault: ProviderFault,
    calls: Cell<usize>,
}

impl DeterministicMaterialProvider {
    pub(super) const fn new(plan: ParameterShapePlan, fault: ProviderFault) -> Self {
        Self {
            plan,
            fault,
            calls: Cell::new(0),
        }
    }

    pub(super) fn calls(&self) -> usize {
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
        slices
            .try_reserve_exact(request.selections().len())
            .map_err(|_error| OptimizerResetMaterialProviderError::Refused)?;
        for selection in request.selections() {
            slices.push(material_slice(&self.plan, selection, self.fault)?);
        }
        Ok(build_reset_material_result(request, slices))
    }
}

pub(super) fn material_value(
    role: GraphParameterRole,
    selection: &OptimizerResetSelection,
    axis_index: u64,
) -> Result<f32, Box<dyn Error>> {
    let base = match role {
        GraphParameterRole::BlockUpProjectionWeight => 0.125_f32,
        GraphParameterRole::BlockGateProjectionWeight => -0.25_f32,
        GraphParameterRole::BlockDownProjectionWeight => 0.375_f32,
        _ => return Err("non-reset parameter role".into()),
    };
    Ok(base
        + selection.neuron_reset_generation() as f32 * 0.015_625
        + axis_index as f32 * 0.003_906_25)
}

pub(super) fn records(bytes: &[u8]) -> Result<Vec<TensorRecord>, Box<dyn Error>> {
    Ok(decode_tensorpack(
        bytes,
        &sha256_hex(bytes),
        TensorPackResourceBudget::new(u64::MAX, u32::MAX, u64::MAX),
    )?)
}

pub(super) fn record<'record>(
    records: &'record [TensorRecord],
    name: &str,
) -> Result<&'record TensorRecord, Box<dyn Error>> {
    records
        .iter()
        .find(|record| record.name().as_str() == name)
        .ok_or_else(|| format!("missing record {name}").into())
}

pub(super) fn binary32_words(record: &TensorRecord) -> Vec<u32> {
    record
        .payload()
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(u32::from_le_bytes)
        .collect()
}

fn material_slice(
    plan: &ParameterShapePlan,
    selection: &OptimizerResetSelection,
    fault: ProviderFault,
) -> Result<OptimizerResetSliceMaterial, OptimizerResetMaterialProviderError> {
    let shared_fault = match fault {
        ProviderFault::None => ResetSliceFault::None,
        ProviderFault::WrongDigest => ResetSliceFault::WrongUpDigest,
        ProviderFault::Nonfinite(value) => ResetSliceFault::NonfiniteUp(value),
    };
    build_reset_material_slice(plan, selection, shared_fault, |role, sel, axis| {
        material_value(role, sel, axis).ok()
    })
    .ok_or(OptimizerResetMaterialProviderError::Refused)
}
