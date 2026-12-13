//! Focused reset-operation fixtures and consumer-owned test ports.

use std::cell::Cell;
use std::error::Error;
use std::rc::Rc;

use kamerton_cryptography::sha256_hex;

use crate::configuration::{
    GraphParameterRole, OptimizerConfiguration, OptimizerVariant, ParameterShapeDescriptor,
    ParameterShapePlan,
};

use super::neuron_reset_ledger_codec::encode_ledger;
use super::reset_contract::{
    RESET_CONFIGURATION_IDENTITY, RESET_MATERIAL_PROVIDER_IDENTITY, RESET_MATERIAL_ROUTE_IDENTITY,
    neuron_reset_prng_identity,
};
use super::reset_moment_test_support::seed_nonfresh;
use super::{
    NeuronResetGenerationEntry, NeuronResetGenerationLedger, OptimizerParameterDescriptor,
    OptimizerParameterSource, OptimizerParameterUpdateError, OptimizerParameterUpdateTransaction,
    OptimizerResetAuthorityValues, OptimizerResetCoordinate, OptimizerResetError,
    OptimizerResetMaterialProvider, OptimizerResetMaterialRequest, OptimizerResetMaterialResult,
    OptimizerResetRequest, OptimizerResetSliceMaterial, OptimizerResetTensorAxis,
    OptimizerResetTensorMaterial, OptimizerStateAndLedger, ParameterSourceError, create_state,
};

pub(super) const CONFIGURATION_SHA256: &str =
    "cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc";
pub(super) const GENERATION_ZERO: &str =
    "1111111111111111111111111111111111111111111111111111111111111111";
pub(super) const GENERATION_ONE: &str =
    "2222222222222222222222222222222222222222222222222222222222222222";
pub(super) const ACTION_SHA256: &str =
    "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
pub(super) const POLICY_SHA256: &str =
    "dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd";

#[derive(Clone)]
pub(super) struct OwnedParameterSource {
    descriptors: Vec<OptimizerParameterDescriptor>,
    values: Vec<Vec<f32>>,
    generation: String,
}

impl OwnedParameterSource {
    pub(super) fn zeroed(
        plan: &ParameterShapePlan,
        generation: &str,
    ) -> Result<Self, Box<dyn Error>> {
        let mut descriptors = Vec::new();
        let mut values = Vec::new();
        for index in 0..plan.parameter_count() {
            let descriptor = plan.descriptor(index)?;
            values.push(vec![
                0.0;
                usize::try_from(descriptor.shape().element_count())?
            ]);
            descriptors.push(OptimizerParameterDescriptor::new(
                descriptor.canonical_name().to_owned(),
                descriptor.shape().clone(),
            ));
        }
        Ok(Self {
            descriptors,
            values,
            generation: generation.to_owned(),
        })
    }

    pub(super) fn values(&self, parameter_index: usize) -> Option<&[f32]> {
        self.values.get(parameter_index).map(Vec::as_slice)
    }
    pub(super) fn set_value(
        &mut self,
        parameter_index: usize,
        element_index: usize,
        value: f32,
    ) -> Result<(), ParameterSourceError> {
        *self
            .values
            .get_mut(parameter_index)
            .and_then(|values| values.get_mut(element_index))
            .ok_or(ParameterSourceError::Unavailable)? = value;
        Ok(())
    }
    pub(super) fn set_generation(&mut self, generation: &str) {
        self.generation = generation.to_owned();
    }
    pub(super) fn write_block(
        &mut self,
        parameter_index: u64,
        element_offset: u64,
        values: &[f32],
    ) -> Result<(), OptimizerParameterUpdateError> {
        let parameter = self
            .values
            .get_mut(usize::try_from(parameter_index).map_err(|_| OptimizerParameterUpdateError)?)
            .ok_or(OptimizerParameterUpdateError)?;
        let start = usize::try_from(element_offset).map_err(|_| OptimizerParameterUpdateError)?;
        let stop = start
            .checked_add(values.len())
            .ok_or(OptimizerParameterUpdateError)?;
        parameter
            .get_mut(start..stop)
            .ok_or(OptimizerParameterUpdateError)?
            .copy_from_slice(values);
        Ok(())
    }
}

impl OptimizerParameterSource for OwnedParameterSource {
    fn parameter_count(&self) -> Result<u64, ParameterSourceError> {
        u64::try_from(self.descriptors.len()).map_err(|_| ParameterSourceError::Unavailable)
    }

    fn parameter_generation_id(&self) -> Result<String, ParameterSourceError> {
        Ok(self.generation.clone())
    }

    fn descriptor(&self, index: u64) -> Result<OptimizerParameterDescriptor, ParameterSourceError> {
        self.descriptors
            .get(usize::try_from(index).map_err(|_| ParameterSourceError::Unavailable)?)
            .cloned()
            .ok_or(ParameterSourceError::Unavailable)
    }

    fn copy_parameter_block(
        &self,
        parameter_index: u64,
        element_offset: u64,
        destination: &mut [f32],
    ) -> Result<(), ParameterSourceError> {
        let values = self
            .values
            .get(usize::try_from(parameter_index).map_err(|_| ParameterSourceError::Unavailable)?)
            .ok_or(ParameterSourceError::Unavailable)?;
        let start =
            usize::try_from(element_offset).map_err(|_| ParameterSourceError::Unavailable)?;
        let stop = start
            .checked_add(destination.len())
            .ok_or(ParameterSourceError::Unavailable)?;
        destination.copy_from_slice(
            values
                .get(start..stop)
                .ok_or(ParameterSourceError::Unavailable)?,
        );
        Ok(())
    }
}

pub(super) struct StagedTransaction {
    source: OwnedParameterSource,
    writes: Rc<Cell<usize>>,
    fail_completion: bool,
    next_generation: String,
}

impl StagedTransaction {
    pub(super) fn new(
        plan: &ParameterShapePlan,
        writes: Rc<Cell<usize>>,
        fail_completion: bool,
    ) -> Result<Self, Box<dyn Error>> {
        Ok(Self {
            source: OwnedParameterSource::zeroed(plan, GENERATION_ZERO)?,
            writes,
            fail_completion,
            next_generation: GENERATION_ONE.to_owned(),
        })
    }

    pub(super) fn with_generation(mut self, generation: &str) -> Self {
        self.next_generation = generation.to_owned();
        self
    }
}

impl OptimizerParameterUpdateTransaction for StagedTransaction {
    fn source_parameter_generation_id(&self) -> &str {
        &self.source.generation
    }

    fn write_parameter_block(
        &mut self,
        parameter_index: u64,
        element_offset: u64,
        values: &[f32],
    ) -> Result<(), OptimizerParameterUpdateError> {
        self.writes.set(self.writes.get() + 1);
        self.source
            .write_block(parameter_index, element_offset, values)
    }

    fn complete(
        mut self: Box<Self>,
    ) -> Result<Box<dyn OptimizerParameterSource>, OptimizerParameterUpdateError> {
        if self.fail_completion {
            return Err(OptimizerParameterUpdateError);
        }
        self.source.set_generation(&self.next_generation);
        Ok(Box::new(self.source))
    }
}

pub(super) fn staged(
    transaction: StagedTransaction,
) -> impl FnOnce(&str) -> Result<Box<dyn OptimizerParameterUpdateTransaction>, OptimizerResetError>
{
    |generation| Ok(Box::new(transaction.with_generation(generation)))
}

#[derive(Clone, Copy)]
pub(super) enum ProviderFault {
    None,
    WrongRoute,
    NonFinite,
}

pub(super) struct DeterministicMaterialProvider {
    plan: ParameterShapePlan,
    fault: ProviderFault,
    calls: Rc<Cell<usize>>,
}

impl DeterministicMaterialProvider {
    pub(super) const fn new(
        plan: ParameterShapePlan,
        fault: ProviderFault,
        calls: Rc<Cell<usize>>,
    ) -> Self {
        Self { plan, fault, calls }
    }
}

impl OptimizerResetMaterialProvider for DeterministicMaterialProvider {
    fn materialize(
        &self,
        request: &OptimizerResetMaterialRequest,
    ) -> Result<OptimizerResetMaterialResult, OptimizerResetError> {
        self.calls.set(self.calls.get() + 1);
        let mut slices = Vec::new();
        for selection in request.selections() {
            slices.push(OptimizerResetSliceMaterial::new(
                selection.clone(),
                tensor(
                    &self.plan,
                    selection,
                    GraphParameterRole::BlockUpProjectionWeight,
                    self.fault,
                )?,
                tensor(
                    &self.plan,
                    selection,
                    GraphParameterRole::BlockGateProjectionWeight,
                    self.fault,
                )?,
                tensor(
                    &self.plan,
                    selection,
                    GraphParameterRole::BlockDownProjectionWeight,
                    self.fault,
                )?,
            ));
        }
        let route = if matches!(self.fault, ProviderFault::WrongRoute) {
            "foreign.route"
        } else {
            RESET_MATERIAL_ROUTE_IDENTITY
        };
        Ok(OptimizerResetMaterialResult::new(
            request.clone(),
            RESET_MATERIAL_PROVIDER_IDENTITY.to_owned(),
            request.parameter_seed_identity().to_owned(),
            route.to_owned(),
            request.initialization_lineage_identity_sha256().to_owned(),
            slices,
        ))
    }
}

fn tensor(
    plan: &ParameterShapePlan,
    selection: &super::OptimizerResetSelection,
    role: GraphParameterRole,
    fault: ProviderFault,
) -> Result<OptimizerResetTensorMaterial, OptimizerResetError> {
    let descriptor = find_descriptor(plan, selection.coordinate().block_number(), role)?;
    let (axis, extent, base) = match role {
        GraphParameterRole::BlockUpProjectionWeight => (
            OptimizerResetTensorAxis::Row,
            descriptor.shape().dimensions()[1],
            100.0_f32,
        ),
        GraphParameterRole::BlockGateProjectionWeight => (
            OptimizerResetTensorAxis::Row,
            descriptor.shape().dimensions()[1],
            -200.0_f32,
        ),
        GraphParameterRole::BlockDownProjectionWeight => (
            OptimizerResetTensorAxis::Column,
            descriptor.shape().dimensions()[0],
            300.0_f32,
        ),
        _ => return Err(OptimizerResetError::InvalidSelection),
    };
    let mut payload = Vec::new();
    for index in 0..extent {
        let value = if matches!(fault, ProviderFault::NonFinite) && index == 0 {
            f32::NAN
        } else {
            base + selection.coordinate().intermediate_index() as f32 * 10.0
                + selection.neuron_reset_generation() as f32
                + index as f32 * 0.25
        };
        payload.extend_from_slice(&value.to_bits().to_le_bytes());
    }
    let digest = sha256_hex(&payload);
    Ok(OptimizerResetTensorMaterial::new(
        descriptor.canonical_name().to_owned(),
        axis,
        selection.coordinate().intermediate_index(),
        extent,
        payload,
        digest,
    ))
}

fn find_descriptor(
    plan: &ParameterShapePlan,
    block: u64,
    role: GraphParameterRole,
) -> Result<ParameterShapeDescriptor, OptimizerResetError> {
    for index in 0..plan.parameter_count() {
        let descriptor = plan.descriptor(index)?;
        if descriptor.block_ordinal() == Some(block) && descriptor.graph_role() == role {
            return Ok(descriptor);
        }
    }
    Err(OptimizerResetError::InvalidSelection)
}

pub(super) struct ResetFixture {
    pub(super) plan: ParameterShapePlan,
    pub(super) configuration: OptimizerConfiguration,
    pub(super) source: OwnedParameterSource,
    pub(super) current: OptimizerStateAndLedger,
    pub(super) ledger_payload: Vec<u8>,
    ledger_sha256: String,
    pub(super) initialization_record: crate::configuration::InitializationRecord,
    neuron_reset_prng_id: &'static str,
}

impl ResetFixture {
    pub(super) fn new(variant: OptimizerVariant) -> Result<Self, Box<dyn Error>> {
        let width = if variant == OptimizerVariant::AdamW32 {
            2
        } else {
            64
        };
        let intermediate = if variant == OptimizerVariant::AdamW32 {
            3
        } else {
            64
        };
        let model =
            crate::test_support::model_configuration(width, width, intermediate, 1, 2, false)?;
        let plan = ParameterShapePlan::new(&model);
        let source = OwnedParameterSource::zeroed(&plan, GENERATION_ZERO)?;
        let configuration = super::persistence_test_support::optimizer_configuration(variant)?;
        let fresh = create_state(&configuration, &plan, &source)?;
        let state = seed_nonfresh(&plan, fresh)?;
        let initialization_record = crate::test_support::initialization_record(&model, 0x123)?;
        let ledger = NeuronResetGenerationLedger::new(
            &initialization_record.sha256()?,
            vec![NeuronResetGenerationEntry::new(0, 1, 1)?],
        )?;
        let ledger_payload = encode_ledger(&plan, &ledger)?;
        let ledger_sha256 = sha256_hex(&ledger_payload);
        Ok(Self {
            plan,
            configuration,
            source,
            current: OptimizerStateAndLedger::new(state, ledger),
            ledger_payload,
            ledger_sha256,
            initialization_record,
            neuron_reset_prng_id: neuron_reset_prng_identity()?,
        })
    }

    pub(super) fn request<'fixture>(
        &'fixture self,
        coordinates: &'fixture [OptimizerResetCoordinate],
    ) -> OptimizerResetRequest<'fixture> {
        OptimizerResetRequest::new(
            &self.source,
            &self.current,
            coordinates,
            &self.ledger_payload,
            OptimizerResetAuthorityValues {
                engine_id: "rust_educational",
                configuration_identity: RESET_CONFIGURATION_IDENTITY,
                configuration_sha256: CONFIGURATION_SHA256,
                current_parameter_generation_id: GENERATION_ZERO,
                initialization_record: &self.initialization_record,
                generation_ledger_sha256: &self.ledger_sha256,
                action_identity_sha256: ACTION_SHA256,
                policy_identity_sha256: Some(POLICY_SHA256),
                neuron_reset_prng_id: self.neuron_reset_prng_id,
            },
        )
    }
}
