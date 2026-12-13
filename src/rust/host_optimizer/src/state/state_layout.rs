//! Exact semantic and physical optimizer-state TensorPack inventories.

use kamerton_contracts::v1::ElementDataType;

use crate::configuration::{OptimizerVariant, ParameterShapePlan};

use super::OptimizerStateCodecError;
use super::cohort_layout::CohortLayout;
use super::resident::{
    FIRST_BETA_PRODUCT, ResidentLayoutError, SECOND_BETA_PRODUCT, UPDATE_COUNT,
    joined_name as join_resident_name, scale_count, uses_blockwise_q8,
};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum StateRecordRole {
    Binary32First(u64),
    Binary32Second(u64),
    Q8FirstCode(u64),
    Q8FirstScale(u64),
    Q8SecondCode(u64),
    Q8SecondScale(u64),
    FirstBetaProduct,
    SecondBetaProduct,
    UpdateCount,
}

pub(super) struct StateRecordLayout {
    name: String,
    data_type: ElementDataType,
    dimensions: Vec<u64>,
    role: StateRecordRole,
}

impl StateRecordLayout {
    pub(super) fn name(&self) -> &str {
        &self.name
    }

    pub(super) const fn data_type(&self) -> ElementDataType {
        self.data_type
    }

    pub(super) fn dimensions(&self) -> &[u64] {
        &self.dimensions
    }

    pub(super) const fn role(&self) -> StateRecordRole {
        self.role
    }

    pub(super) fn into_parts(self) -> (String, ElementDataType, Vec<u64>, StateRecordRole) {
        (self.name, self.data_type, self.dimensions, self.role)
    }
}

pub(super) fn semantic_layout(
    plan: &ParameterShapePlan,
    variant: OptimizerVariant,
) -> Result<Vec<StateRecordLayout>, OptimizerStateCodecError> {
    let mut layout = empty_layout(plan.parameter_count())?;
    for parameter_index in 0..plan.parameter_count() {
        let descriptor = plan.descriptor(parameter_index)?;
        if uses_blockwise_q8(variant, &descriptor) {
            append_q8_layout(&mut layout, parameter_index, &descriptor)?;
        } else {
            append_binary32_layout(&mut layout, parameter_index, &descriptor)?;
        }
    }
    let cohort_count = CohortLayout::derive(plan)?.cohort_count;
    layout.push(entry(
        FIRST_BETA_PRODUCT,
        ElementDataType::Binary32,
        one_dimension(cohort_count)?,
        StateRecordRole::FirstBetaProduct,
    )?);
    layout.push(entry(
        SECOND_BETA_PRODUCT,
        ElementDataType::Binary32,
        one_dimension(cohort_count)?,
        StateRecordRole::SecondBetaProduct,
    )?);
    layout.push(entry(
        UPDATE_COUNT,
        ElementDataType::Unsigned64,
        Vec::new(),
        StateRecordRole::UpdateCount,
    )?);
    Ok(layout)
}

pub(super) fn physical_layout(
    plan: &ParameterShapePlan,
    variant: OptimizerVariant,
) -> Result<Vec<StateRecordLayout>, OptimizerStateCodecError> {
    let mut layout = semantic_layout(plan, variant)?;
    layout.sort_unstable_by(|left, right| left.name.as_bytes().cmp(right.name.as_bytes()));
    Ok(layout)
}

fn empty_layout(parameter_count: u64) -> Result<Vec<StateRecordLayout>, OptimizerStateCodecError> {
    let maximum = parameter_count
        .checked_mul(4)
        .and_then(|value| value.checked_add(3))
        .ok_or(OptimizerStateCodecError::ResourceBudgetOverflow)?;
    let maximum =
        usize::try_from(maximum).map_err(|_| OptimizerStateCodecError::ResourceBudgetOverflow)?;
    let mut layout = Vec::new();
    layout
        .try_reserve_exact(maximum)
        .map_err(|_| OptimizerStateCodecError::AllocationFailed)?;
    Ok(layout)
}

fn append_binary32_layout(
    layout: &mut Vec<StateRecordLayout>,
    parameter_index: u64,
    descriptor: &crate::configuration::ParameterShapeDescriptor,
) -> Result<(), OptimizerStateCodecError> {
    let dimensions = copy_dimensions(descriptor.shape().dimensions())?;
    layout.push(entry(
        &joined_name(descriptor.canonical_name(), ".first_moment")?,
        ElementDataType::Binary32,
        dimensions,
        StateRecordRole::Binary32First(parameter_index),
    )?);
    layout.push(entry(
        &joined_name(descriptor.canonical_name(), ".second_moment")?,
        ElementDataType::Binary32,
        copy_dimensions(descriptor.shape().dimensions())?,
        StateRecordRole::Binary32Second(parameter_index),
    )?);
    Ok(())
}

fn append_q8_layout(
    layout: &mut Vec<StateRecordLayout>,
    parameter_index: u64,
    descriptor: &crate::configuration::ParameterShapeDescriptor,
) -> Result<(), OptimizerStateCodecError> {
    let base = descriptor.canonical_name();
    let dimensions = descriptor.shape().dimensions();
    let scale_dimensions = one_dimension(scale_count(descriptor.shape().element_count()))?;
    append_q8_moment(
        layout,
        base,
        ".first_moment",
        dimensions,
        &scale_dimensions,
        StateRecordRole::Q8FirstCode(parameter_index),
        StateRecordRole::Q8FirstScale(parameter_index),
    )?;
    append_q8_moment(
        layout,
        base,
        ".second_moment",
        dimensions,
        &scale_dimensions,
        StateRecordRole::Q8SecondCode(parameter_index),
        StateRecordRole::Q8SecondScale(parameter_index),
    )
}

fn append_q8_moment(
    layout: &mut Vec<StateRecordLayout>,
    base: &str,
    moment_suffix: &str,
    dimensions: &[u64],
    scale_dimensions: &[u64],
    code_role: StateRecordRole,
    scale_role: StateRecordRole,
) -> Result<(), OptimizerStateCodecError> {
    let prefix = joined_name(base, moment_suffix)?;
    layout.push(entry(
        &joined_name(&prefix, ".moment_code")?,
        ElementDataType::Unsigned8,
        copy_dimensions(dimensions)?,
        code_role,
    )?);
    layout.push(entry(
        &joined_name(&prefix, ".moment_scale")?,
        ElementDataType::Binary32,
        copy_dimensions(scale_dimensions)?,
        scale_role,
    )?);
    Ok(())
}

fn entry(
    name: &str,
    data_type: ElementDataType,
    dimensions: Vec<u64>,
    role: StateRecordRole,
) -> Result<StateRecordLayout, OptimizerStateCodecError> {
    let mut owned_name = String::new();
    owned_name
        .try_reserve_exact(name.len())
        .map_err(|_| OptimizerStateCodecError::AllocationFailed)?;
    owned_name.push_str(name);
    Ok(StateRecordLayout {
        name: owned_name,
        data_type,
        dimensions,
        role,
    })
}

fn joined_name(base: &str, suffix: &str) -> Result<String, OptimizerStateCodecError> {
    join_resident_name(base, suffix).map_err(|error| match error {
        ResidentLayoutError::AllocationFailed => OptimizerStateCodecError::AllocationFailed,
        ResidentLayoutError::ExtentUnrepresentable | ResidentLayoutError::ParameterPlanMismatch => {
            OptimizerStateCodecError::ResourceBudgetOverflow
        }
    })
}

fn copy_dimensions(values: &[u64]) -> Result<Vec<u64>, OptimizerStateCodecError> {
    let mut dimensions = Vec::new();
    dimensions
        .try_reserve_exact(values.len())
        .map_err(|_| OptimizerStateCodecError::AllocationFailed)?;
    dimensions.extend_from_slice(values);
    Ok(dimensions)
}

fn one_dimension(value: u64) -> Result<Vec<u64>, OptimizerStateCodecError> {
    let mut dimensions = Vec::new();
    dimensions
        .try_reserve_exact(1)
        .map_err(|_| OptimizerStateCodecError::AllocationFailed)?;
    dimensions.push(value);
    Ok(dimensions)
}
