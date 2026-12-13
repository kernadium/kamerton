//! Exact configuration-derived physical optimizer-state TensorPack inventory.

use kamerton_configuration::{ModelConfiguration, OptimizerVariant, ParameterShapePlan};
use kamerton_contracts::v1::{ElementDataType, TensorShape};
use kamerton_tensorpack::{TensorPackResourceBudget, exact_tensorpack_resource_budget};

use super::{OptimizerMomentKind, OptimizerStateLoadError, OptimizerStateTensorDescriptor};
use kamerton_host_optimizer::resident::{
    BlockwiseQ8MomentLayout, FIRST_BETA_PRODUCT, SECOND_BETA_PRODUCT, UPDATE_COUNT, cohort_count,
    joined_name, moment_suffix, uses_blockwise_q8,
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
    descriptor: OptimizerStateTensorDescriptor,
    role: StateRecordRole,
}

impl StateRecordLayout {
    pub(super) const fn descriptor(&self) -> &OptimizerStateTensorDescriptor {
        &self.descriptor
    }

    pub(super) const fn role(&self) -> StateRecordRole {
        self.role
    }
}

pub(super) fn physical_layout(
    model: &ModelConfiguration,
    variant: OptimizerVariant,
) -> Result<Vec<StateRecordLayout>, OptimizerStateLoadError> {
    let plan = ParameterShapePlan::new(model);
    let maximum = plan
        .parameter_count()
        .checked_mul(4)
        .and_then(|value| value.checked_add(3))
        .ok_or(OptimizerStateLoadError::ResourceBudgetOverflow)?;
    let mut layout = fallible_layout(maximum)?;
    for parameter_index in 0..plan.parameter_count() {
        let parameter = plan.descriptor(parameter_index)?;
        if uses_blockwise_q8(variant, &parameter) {
            append_q8(&mut layout, parameter_index, &parameter)?;
        } else {
            append_binary32(&mut layout, parameter_index, &parameter)?;
        }
    }
    append_age_layout(&mut layout, model)?;
    layout.sort_unstable_by(|left, right| {
        left.descriptor
            .canonical_name()
            .as_bytes()
            .cmp(right.descriptor.canonical_name().as_bytes())
    });
    Ok(layout)
}

pub(super) fn resource_budget(
    layout: &[StateRecordLayout],
) -> Result<TensorPackResourceBudget, OptimizerStateLoadError> {
    exact_tensorpack_resource_budget(layout.iter().map(|entry| {
        let descriptor = entry.descriptor();
        (
            descriptor.canonical_name(),
            descriptor.data_type(),
            descriptor.shape().dimensions(),
        )
    }))
    .ok_or(OptimizerStateLoadError::ResourceBudgetOverflow)
}

pub(super) fn entry_for_role(
    layout: &[StateRecordLayout],
    role: StateRecordRole,
) -> Result<&StateRecordLayout, OptimizerStateLoadError> {
    layout
        .iter()
        .find(|entry| entry.role == role)
        .ok_or(OptimizerStateLoadError::StateInventoryMismatch)
}

fn append_binary32(
    layout: &mut Vec<StateRecordLayout>,
    parameter_index: u64,
    parameter: &kamerton_configuration::ParameterShapeDescriptor,
) -> Result<(), OptimizerStateLoadError> {
    for (kind, role) in [
        (
            OptimizerMomentKind::First,
            StateRecordRole::Binary32First(parameter_index),
        ),
        (
            OptimizerMomentKind::Second,
            StateRecordRole::Binary32Second(parameter_index),
        ),
    ] {
        layout.push(StateRecordLayout {
            descriptor: OptimizerStateTensorDescriptor::new(
                joined_name(parameter.canonical_name(), moment_suffix(kind))?,
                parameter.shape().clone(),
                ElementDataType::Binary32,
            ),
            role,
        });
    }
    Ok(())
}

fn append_q8(
    layout: &mut Vec<StateRecordLayout>,
    parameter_index: u64,
    parameter: &kamerton_configuration::ParameterShapeDescriptor,
) -> Result<(), OptimizerStateLoadError> {
    for (kind, code_role, scale_role) in [
        (
            OptimizerMomentKind::First,
            StateRecordRole::Q8FirstCode(parameter_index),
            StateRecordRole::Q8FirstScale(parameter_index),
        ),
        (
            OptimizerMomentKind::Second,
            StateRecordRole::Q8SecondCode(parameter_index),
            StateRecordRole::Q8SecondScale(parameter_index),
        ),
    ] {
        let moment = BlockwiseQ8MomentLayout::new(parameter, kind)?;
        layout.push(StateRecordLayout {
            descriptor: moment.moment_code().clone(),
            role: code_role,
        });
        layout.push(StateRecordLayout {
            descriptor: moment.moment_scale().clone(),
            role: scale_role,
        });
    }
    Ok(())
}

fn append_age_layout(
    layout: &mut Vec<StateRecordLayout>,
    model: &ModelConfiguration,
) -> Result<(), OptimizerStateLoadError> {
    let shape = TensorShape::new(&[cohort_count(model)?])
        .map_err(|_error| OptimizerStateLoadError::ResourceBudgetOverflow)?;
    layout.push(StateRecordLayout {
        descriptor: OptimizerStateTensorDescriptor::new(
            FIRST_BETA_PRODUCT.to_owned(),
            shape.clone(),
            ElementDataType::Binary32,
        ),
        role: StateRecordRole::FirstBetaProduct,
    });
    layout.push(StateRecordLayout {
        descriptor: OptimizerStateTensorDescriptor::new(
            SECOND_BETA_PRODUCT.to_owned(),
            shape,
            ElementDataType::Binary32,
        ),
        role: StateRecordRole::SecondBetaProduct,
    });
    layout.push(StateRecordLayout {
        descriptor: OptimizerStateTensorDescriptor::new(
            UPDATE_COUNT.to_owned(),
            TensorShape::new(&[])
                .map_err(|_error| OptimizerStateLoadError::ResourceBudgetOverflow)?,
            ElementDataType::Unsigned64,
        ),
        role: StateRecordRole::UpdateCount,
    });
    Ok(())
}

fn fallible_layout(count: u64) -> Result<Vec<StateRecordLayout>, OptimizerStateLoadError> {
    let count =
        usize::try_from(count).map_err(|_| OptimizerStateLoadError::ResourceBudgetOverflow)?;
    let mut layout = Vec::new();
    layout
        .try_reserve_exact(count)
        .map_err(|_| OptimizerStateLoadError::AllocationFailed)?;
    Ok(layout)
}
