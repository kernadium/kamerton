//! One bounded device read and shared TensorPack encoding for optimizer comparison.

use burn::tensor::{DType, TensorData, Transaction};
use kamerton_contracts::v1::ElementDataType;
#[cfg(test)]
use kamerton_tensorpack::encode_tensorpack;
use kamerton_tensorpack::{TensorName, TensorRecord};

#[cfg(test)]
use crate::engine::BurnParameterRegistryEntry;
use crate::engine::{BurnParameterReadbackError, binary32_payload};
use crate::optimizer::{OptimizerMomentState, OptimizerState};

use super::{BurnOptimizerComparisonExportError, copy_dimensions, copy_text};
use crate::backend_adapter::BurnOptimizerAllocation;
#[cfg(test)]
use crate::backend_adapter::BurnOptimizerContext;
#[cfg(test)]
use crate::engine::BurnGradientRegistry;
#[cfg(test)]
use crate::runner::BurnOptimizerStepCandidate;

mod payload;
mod state_tensorpack;
#[cfg(test)]
use payload::binary32_values_payload;
use payload::{invalid_device_tensor, shape_matches, unsigned8_payload, unsigned64_payload};
pub(crate) use state_tensorpack::materialize_optimizer_state_tensorpack;

#[cfg(all(test, feature = "cpu"))]
pub(crate) fn detected_export_failure(
    fault: f32,
) -> Result<BurnOptimizerComparisonExportError, Box<dyn std::error::Error>> {
    let descriptor = ExportTensorDescriptor {
        member: ExportMember::SourceOptimizerState,
        name: TensorName::parse("actual_optimizer_moment")?,
        data_type: ElementDataType::Binary32,
        dimensions: vec![1],
    };
    let data = TensorData::new(vec![fault], [1]);
    Ok(canonical_payload(&descriptor, &data)
        .err()
        .ok_or("nonfinite readback admitted")?)
}

#[cfg(test)]
pub(super) struct ComparisonTensorPacks {
    pub(super) source_parameters: Vec<u8>,
    pub(super) gradients: Vec<u8>,
    pub(super) source_optimizer_state: Vec<u8>,
    pub(super) candidate_parameters: Vec<u8>,
    pub(super) candidate_optimizer_state: Vec<u8>,
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum ExportMember {
    #[cfg(test)]
    SourceParameter,
    SourceOptimizerState,
    #[cfg(test)]
    CandidateParameter,
    #[cfg(test)]
    CandidateOptimizerState,
}

struct ExportTensorDescriptor {
    member: ExportMember,
    name: TensorName,
    data_type: ElementDataType,
    dimensions: Vec<u64>,
}

#[cfg(test)]
struct ComparisonRecords {
    source_parameters: Vec<TensorRecord>,
    gradients: Vec<TensorRecord>,
    source_optimizer_state: Vec<TensorRecord>,
    candidate_parameters: Vec<TensorRecord>,
    candidate_optimizer_state: Vec<TensorRecord>,
}

#[cfg(test)]
pub(super) fn materialize_comparison_tensorpacks(
    context: &BurnOptimizerContext<'_>,
    gradients: &BurnGradientRegistry,
    source_state: &OptimizerState<BurnOptimizerAllocation>,
    candidate: &BurnOptimizerStepCandidate,
) -> Result<ComparisonTensorPacks, BurnOptimizerComparisonExportError> {
    let (transaction, descriptors) = export_transaction(context, source_state, candidate)?;
    let data =
        transaction
            .try_execute()
            .map_err(|error| BurnOptimizerComparisonExportError::Runtime {
                detail: format!("{error:?}"),
            })?;
    if data.len() != descriptors.len() {
        return Err(BurnOptimizerComparisonExportError::InventoryMismatch);
    }
    let records = records_from_data(descriptors, data, gradients)?;
    Ok(ComparisonTensorPacks {
        source_parameters: encode_tensorpack(records.source_parameters)?,
        gradients: encode_tensorpack(records.gradients)?,
        source_optimizer_state: encode_tensorpack(records.source_optimizer_state)?,
        candidate_parameters: encode_tensorpack(records.candidate_parameters)?,
        candidate_optimizer_state: encode_tensorpack(records.candidate_optimizer_state)?,
    })
}

#[cfg(test)]
fn export_transaction(
    context: &BurnOptimizerContext<'_>,
    source_state: &OptimizerState<BurnOptimizerAllocation>,
    candidate: &BurnOptimizerStepCandidate,
) -> Result<(Transaction, Vec<ExportTensorDescriptor>), BurnOptimizerComparisonExportError> {
    let source_parameter_count = context.engine.parameter_registry().len();
    let source_state_count = optimizer_state_tensor_count(source_state)?;
    let candidate_parameter_count = candidate.parameters().len();
    let candidate_state_count = optimizer_state_tensor_count(candidate.optimizer_state())?;
    let total_count = source_parameter_count
        .checked_add(source_state_count)
        .and_then(|count| count.checked_add(candidate_parameter_count))
        .and_then(|count| count.checked_add(candidate_state_count))
        .ok_or(BurnOptimizerComparisonExportError::AllocationFailed)?;
    let mut descriptors = Vec::new();
    descriptors
        .try_reserve_exact(total_count)
        .map_err(|_error| BurnOptimizerComparisonExportError::AllocationFailed)?;
    let mut transaction = Transaction::default();
    for parameter in context.engine.parameter_registry().entries() {
        append_source_parameter(&mut transaction, &mut descriptors, parameter)?;
    }
    append_optimizer_state(
        source_state,
        ExportMember::SourceOptimizerState,
        &mut transaction,
        &mut descriptors,
    )?;
    for parameter in candidate.parameters() {
        append_allocation(
            &mut transaction,
            &mut descriptors,
            ExportMember::CandidateParameter,
            parameter.descriptor().canonical_name(),
            ElementDataType::Binary32,
            parameter.descriptor().shape().dimensions(),
            parameter.allocation(),
        )?;
    }
    append_optimizer_state(
        candidate.optimizer_state(),
        ExportMember::CandidateOptimizerState,
        &mut transaction,
        &mut descriptors,
    )?;
    if descriptors.len() != total_count {
        return Err(BurnOptimizerComparisonExportError::InventoryMismatch);
    }
    Ok((transaction, descriptors))
}

#[cfg(test)]
fn append_source_parameter(
    transaction: &mut Transaction,
    descriptors: &mut Vec<ExportTensorDescriptor>,
    parameter: &BurnParameterRegistryEntry,
) -> Result<(), BurnOptimizerComparisonExportError> {
    *transaction = parameter.register_readback(core::mem::take(transaction));
    descriptors.push(descriptor(
        ExportMember::SourceParameter,
        parameter.canonical_name(),
        ElementDataType::Binary32,
        parameter.shape().dimensions(),
    )?);
    Ok(())
}

fn append_optimizer_state(
    state: &OptimizerState<BurnOptimizerAllocation>,
    member: ExportMember,
    transaction: &mut Transaction,
    descriptors: &mut Vec<ExportTensorDescriptor>,
) -> Result<(), BurnOptimizerComparisonExportError> {
    for parameter_state in state.parameter_states() {
        append_moment(
            transaction,
            descriptors,
            member,
            parameter_state.first_moment(),
        )?;
        append_moment(
            transaction,
            descriptors,
            member,
            parameter_state.second_moment(),
        )?;
    }
    let ages = state.cohort_ages();
    for tensor in [
        ages.first_beta_product(),
        ages.second_beta_product(),
        ages.update_count(),
    ] {
        let observed = tensor.descriptor();
        append_allocation(
            transaction,
            descriptors,
            member,
            observed.canonical_name(),
            observed.data_type(),
            observed.shape().dimensions(),
            tensor.allocation(),
        )?;
    }
    Ok(())
}

fn append_moment(
    transaction: &mut Transaction,
    descriptors: &mut Vec<ExportTensorDescriptor>,
    member: ExportMember,
    moment: &OptimizerMomentState<BurnOptimizerAllocation>,
) -> Result<(), BurnOptimizerComparisonExportError> {
    match moment {
        OptimizerMomentState::Binary32(tensor) => {
            let observed = tensor.descriptor();
            append_allocation(
                transaction,
                descriptors,
                member,
                observed.canonical_name(),
                observed.data_type(),
                observed.shape().dimensions(),
                tensor.allocation(),
            )
        }
        OptimizerMomentState::BlockwiseQ8(moment) => {
            for tensor in [moment.moment_code(), moment.moment_scale()] {
                let observed = tensor.descriptor();
                append_allocation(
                    transaction,
                    descriptors,
                    member,
                    observed.canonical_name(),
                    observed.data_type(),
                    observed.shape().dimensions(),
                    tensor.allocation(),
                )?;
            }
            Ok(())
        }
    }
}

fn append_allocation(
    transaction: &mut Transaction,
    descriptors: &mut Vec<ExportTensorDescriptor>,
    member: ExportMember,
    name: &str,
    data_type: ElementDataType,
    dimensions: &[u64],
    allocation: &BurnOptimizerAllocation,
) -> Result<(), BurnOptimizerComparisonExportError> {
    *transaction = register_allocation(core::mem::take(transaction), allocation);
    descriptors.push(descriptor(member, name, data_type, dimensions)?);
    Ok(())
}

fn descriptor(
    member: ExportMember,
    name: &str,
    data_type: ElementDataType,
    dimensions: &[u64],
) -> Result<ExportTensorDescriptor, BurnOptimizerComparisonExportError> {
    Ok(ExportTensorDescriptor {
        member,
        name: TensorName::parse(copy_text(name)?)?,
        data_type,
        dimensions: copy_dimensions(dimensions)?,
    })
}

fn register_allocation(
    transaction: Transaction,
    allocation: &BurnOptimizerAllocation,
) -> Transaction {
    allocation.register_readback(transaction)
}

#[cfg(test)]
fn records_from_data(
    descriptors: Vec<ExportTensorDescriptor>,
    data: Vec<TensorData>,
    gradients: &BurnGradientRegistry,
) -> Result<ComparisonRecords, BurnOptimizerComparisonExportError> {
    let mut records = ComparisonRecords {
        source_parameters: empty_records(gradients.len())?,
        gradients: gradient_records(gradients)?,
        source_optimizer_state: Vec::new(),
        candidate_parameters: empty_records(gradients.len())?,
        candidate_optimizer_state: Vec::new(),
    };
    for (descriptor, value) in descriptors.into_iter().zip(data) {
        let payload = canonical_payload(&descriptor, &value)?;
        let record = TensorRecord::new(
            descriptor.name,
            descriptor.data_type,
            descriptor.dimensions,
            payload,
        )?;
        match descriptor.member {
            ExportMember::SourceParameter => records.source_parameters.push(record),
            ExportMember::SourceOptimizerState => records.source_optimizer_state.push(record),
            ExportMember::CandidateParameter => records.candidate_parameters.push(record),
            ExportMember::CandidateOptimizerState => {
                records.candidate_optimizer_state.push(record);
            }
        }
    }
    Ok(records)
}

#[cfg(test)]
fn gradient_records(
    gradients: &BurnGradientRegistry,
) -> Result<Vec<TensorRecord>, BurnOptimizerComparisonExportError> {
    let mut records = empty_records(gradients.len())?;
    for gradient in gradients.entries() {
        let descriptor = ExportTensorDescriptor {
            member: ExportMember::SourceParameter,
            name: TensorName::parse(copy_text(gradient.canonical_name())?)?,
            data_type: ElementDataType::Binary32,
            dimensions: copy_dimensions(gradient.shape().dimensions())?,
        };
        let payload = binary32_values_payload(&descriptor, gradient.values())?;
        records.push(TensorRecord::new(
            descriptor.name,
            descriptor.data_type,
            descriptor.dimensions,
            payload,
        )?);
    }
    Ok(records)
}

fn canonical_payload(
    descriptor: &ExportTensorDescriptor,
    data: &TensorData,
) -> Result<Vec<u8>, BurnOptimizerComparisonExportError> {
    if !shape_matches(descriptor, data) {
        return Err(invalid_device_tensor(descriptor));
    }
    match (descriptor.data_type, data.dtype()) {
        (ElementDataType::Binary32, DType::F32) => binary32_payload(&descriptor.dimensions, data)
            .map_err(|error| match error {
                BurnParameterReadbackError::AllocationFailed => {
                    BurnOptimizerComparisonExportError::AllocationFailed
                }
                BurnParameterReadbackError::ShapeOrDataTypeMismatch => {
                    invalid_device_tensor(descriptor)
                }
                BurnParameterReadbackError::NonFiniteValue { .. } => {
                    BurnOptimizerComparisonExportError::NonFiniteDeviceTensor {
                        canonical_name: descriptor.name.as_str().into(),
                    }
                }
            }),
        (ElementDataType::Unsigned8, DType::U8) => unsigned8_payload(descriptor, data),
        (ElementDataType::Unsigned64, DType::U64) => unsigned64_payload(descriptor, data),
        _ => Err(invalid_device_tensor(descriptor)),
    }
}

pub(super) fn optimizer_state_tensor_count(
    state: &OptimizerState<BurnOptimizerAllocation>,
) -> Result<usize, BurnOptimizerComparisonExportError> {
    let mut count = 3_usize;
    for parameter_state in state.parameter_states() {
        count = count
            .checked_add(moment_tensor_count(parameter_state.first_moment()))
            .and_then(|value| {
                value.checked_add(moment_tensor_count(parameter_state.second_moment()))
            })
            .ok_or(BurnOptimizerComparisonExportError::AllocationFailed)?;
    }
    Ok(count)
}

pub(super) const fn moment_tensor_count(
    moment: &OptimizerMomentState<BurnOptimizerAllocation>,
) -> usize {
    match moment {
        OptimizerMomentState::Binary32(_) => 1,
        OptimizerMomentState::BlockwiseQ8(_) => 2,
    }
}

pub(super) fn empty_records(
    capacity: usize,
) -> Result<Vec<TensorRecord>, BurnOptimizerComparisonExportError> {
    let mut records = Vec::new();
    records
        .try_reserve_exact(capacity)
        .map_err(|_error| BurnOptimizerComparisonExportError::AllocationFailed)?;
    Ok(records)
}
