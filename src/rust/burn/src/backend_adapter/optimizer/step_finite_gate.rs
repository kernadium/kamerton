//! Resident whole-step finite conjunction and device-data allocation gates.

use burn::tensor::{DType, Tensor};

use super::{
    BurnOptimizerAllocation, BurnOptimizerContext, BurnOptimizerStepPort, BurnOptimizerTensor,
    BurnStepResult, BurnStepStatus, binary32_rank_one, binary32_rank_two,
};
use crate::engine::{BurnResidentGradientSource, RankedTensor};
use crate::optimizer::OptimizerStepError;

impl<'input, G: BurnResidentGradientSource + ?Sized> BurnOptimizerStepPort<'input, G> {
    pub(crate) fn new(
        context: &'input BurnOptimizerContext<'input>,
        gradients: &'input G,
    ) -> BurnStepResult<Self> {
        let device = context.engine.device().clone().inner();
        let mut finite = gradients
            .resident_loss_finite()
            .unwrap_or_else(|| Tensor::<1>::ones([1], (&device, DType::F32)).equal_elem(1.0));
        // The complete gradient registry is reduced before any candidate update is planned.
        // Retain this one device flag, not a host read or a per-parameter partial decision.
        for index in 0..usize::try_from(gradients.resident_gradient_count())
            .map_err(|_error| OptimizerStepError::ExtentUnrepresentable)?
        {
            let status = match gradients.resident_tensor(index) {
                Some(RankedTensor::RankOne(tensor)) => {
                    tensor.clone().without_autodiff().is_finite().all()
                }
                Some(RankedTensor::RankTwo(tensor)) => {
                    tensor.clone().without_autodiff().is_finite().all()
                }
                None => return Err(OptimizerStepError::InventoryMismatch),
            };
            finite = finite.bool_and(status);
        }
        Ok(Self {
            context,
            gradients,
            input_finite: finite,
        })
    }
    pub(super) fn whole_status(&self, statuses: &[BurnStepStatus]) -> BurnStepStatus {
        let mut whole = BurnStepStatus {
            valid: self.input_finite.clone(),
            finite: self.input_finite.clone(),
        };
        for status in statuses {
            whole.valid = whole.valid.bool_and(status.valid.clone());
            whole.finite = whole.finite.bool_and(status.finite.clone());
        }
        whole
    }

    pub(super) fn retain_parameter(
        &self,
        index: usize,
        next: &mut BurnOptimizerAllocation,
        status: &BurnStepStatus,
    ) -> BurnStepResult<()> {
        let parameter = self
            .context
            .engine
            .parameter_registry()
            .entries()
            .get(index)
            .ok_or(OptimizerStepError::InventoryMismatch)?;
        let current = match &next.tensor {
            BurnOptimizerTensor::Binary32RankOne(_) => binary32_rank_one(
                parameter
                    .rank_one_tensor()
                    .ok_or(OptimizerStepError::InventoryMismatch)?
                    .clone()
                    .without_autodiff(),
            ),
            BurnOptimizerTensor::Binary32RankTwo(_) => binary32_rank_two(
                parameter
                    .rank_two_tensor()
                    .ok_or(OptimizerStepError::InventoryMismatch)?
                    .clone()
                    .without_autodiff(),
            ),
            _ => return Err(OptimizerStepError::InventoryMismatch),
        };
        self.retain_allocation(next, &current, status)
    }

    pub(super) fn retain_allocation(
        &self,
        next: &mut BurnOptimizerAllocation,
        current: &BurnOptimizerAllocation,
        status: &BurnStepStatus,
    ) -> BurnStepResult<()> {
        let keep = status.valid.clone().bool_not();
        macro_rules! retain {
            ($next:expr, $old:expr, $rank:literal) => {{
                let shape = $next.dims();
                $next
                    .clone()
                    .mask_where(keep.clone().reshape([1; $rank]).expand(shape), $old.clone())
            }};
        }
        next.tensor = match (&next.tensor, &current.tensor) {
            (BurnOptimizerTensor::Binary32RankOne(n), BurnOptimizerTensor::Binary32RankOne(o)) => {
                BurnOptimizerTensor::Binary32RankOne(retain!(n, o, 1))
            }
            (BurnOptimizerTensor::Binary32RankTwo(n), BurnOptimizerTensor::Binary32RankTwo(o)) => {
                BurnOptimizerTensor::Binary32RankTwo(retain!(n, o, 2))
            }
            (
                BurnOptimizerTensor::Unsigned8RankTwo(n),
                BurnOptimizerTensor::Unsigned8RankTwo(o),
            ) => BurnOptimizerTensor::Unsigned8RankTwo(retain!(n, o, 2)),
            (
                BurnOptimizerTensor::Unsigned64Scalar(n),
                BurnOptimizerTensor::Unsigned64Scalar(o),
            ) => BurnOptimizerTensor::Unsigned64Scalar(retain!(n, o, 1)),
            _ => return Err(OptimizerStepError::InventoryMismatch),
        };
        Ok(())
    }
}
