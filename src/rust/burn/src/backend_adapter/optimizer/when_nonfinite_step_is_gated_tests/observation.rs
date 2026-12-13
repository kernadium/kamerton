//! Thin test port: observe the actual candidate allocations at existing gate calls.

use super::*;
use std::cell::RefCell;

pub(super) struct ObservedPort<'a> {
    inner: BurnOptimizerStepPort<'a, Gradients<'a>>,
    boundary: RefCell<Transaction>,
    parameters: RefCell<Vec<usize>>,
    state_kinds: RefCell<Vec<DType>>,
}

impl<'a> ObservedPort<'a> {
    pub(super) fn new(inner: BurnOptimizerStepPort<'a, Gradients<'a>>) -> Self {
        Self {
            inner,
            boundary: RefCell::new(Transaction::default()),
            parameters: RefCell::new(Vec::new()),
            state_kinds: RefCell::new(Vec::new()),
        }
    }

    fn record(&self, next: &BurnOptimizerAllocation, old: &BurnOptimizerAllocation) {
        let boundary = std::mem::take(&mut *self.boundary.borrow_mut());
        *self.boundary.borrow_mut() = old.register_readback(next.register_readback(boundary));
    }

    pub(super) fn assert_complete(
        &self,
        count: usize,
        variant: OptimizerVariant,
    ) -> Result<(), Box<dyn std::error::Error>> {
        assert_eq!(*self.parameters.borrow(), (0..count).collect::<Vec<_>>());
        let kinds = self.state_kinds.borrow();
        assert_eq!(kinds.iter().filter(|kind| **kind == DType::U64).count(), 1);
        if variant == OptimizerVariant::HybridBlockwiseAdamW8Bit {
            // Every rank-two parameter has two q8 code arrays AND two binary32 scales.
            let matrices = self
                .inner
                .context
                .engine
                .parameter_registry()
                .entries()
                .iter()
                .filter(|row| {
                    row.rank_two_tensor().is_some() && row.shape().element_count() >= 4096
                })
                .count();
            assert_eq!(
                kinds.iter().filter(|kind| **kind == DType::U8).count(),
                matrices * 2
            );
            assert_eq!(kinds.len(), count * 2 + matrices * 2 + 3);
        } else {
            assert_eq!(kinds.len(), count * 2 + 3);
        }
        Ok(())
    }
}

impl OptimizerStepDevicePort for ObservedPort<'_> {
    type Allocation = BurnOptimizerAllocation;
    type Status = BurnStepStatus;

    fn authority(&self) -> Result<OptimizerStateAllocationAuthority, OptimizerStepError> {
        self.inner.authority()
    }

    fn advance_ages(
        &self,
        request: OptimizerAgeTransitionRequest<'_, Self::Allocation>,
    ) -> BurnStepResult<BurnAgeReceipt> {
        self.inner.advance_ages(request)
    }

    fn apply_binary32_rank_one(
        &self,
        request: OptimizerBinary32TransitionRequest<'_, Self::Allocation>,
    ) -> BurnStepResult<BurnBinaryReceipt> {
        self.inner.apply_binary32_rank_one(request)
    }

    fn apply_binary32_rank_two(
        &self,
        request: OptimizerBinary32TransitionRequest<'_, Self::Allocation>,
    ) -> BurnStepResult<BurnBinaryReceipt> {
        self.inner.apply_binary32_rank_two(request)
    }

    fn apply_q8_rank_two(
        &self,
        request: OptimizerQ8TransitionRequest<'_, Self::Allocation>,
    ) -> BurnStepResult<BurnQ8Receipt> {
        self.inner.apply_q8_rank_two(request)
    }

    fn aggregate_status(&self, statuses: &[Self::Status]) -> Self::Status {
        self.inner.aggregate_status(statuses)
    }

    fn gate_parameter(
        &self,
        index: usize,
        next: &mut Self::Allocation,
        status: &Self::Status,
    ) -> BurnStepResult<()> {
        self.inner.gate_parameter(index, next, status)?;
        let parameter = &self.inner.context.engine.parameter_registry().entries()[index];
        let old = if let Some(tensor) = parameter.rank_one_tensor() {
            binary32_rank_one(tensor.clone().without_autodiff())
        } else {
            binary32_rank_two(
                parameter
                    .rank_two_tensor()
                    .ok_or(OptimizerStepError::InventoryMismatch)?
                    .clone()
                    .without_autodiff(),
            )
        };
        self.parameters.borrow_mut().push(index);
        self.record(next, &old);
        Ok(())
    }

    fn gate_state(
        &self,
        next: &mut Self::Allocation,
        current: &Self::Allocation,
        status: &Self::Status,
    ) -> BurnStepResult<()> {
        self.inner.gate_state(next, current, status)?;
        let kind = match next.tensor {
            BurnOptimizerTensor::Binary32RankOne(_) | BurnOptimizerTensor::Binary32RankTwo(_) => {
                DType::F32
            }
            BurnOptimizerTensor::Unsigned8RankTwo(_) => DType::U8,
            BurnOptimizerTensor::Unsigned64Scalar(_) => DType::U64,
        };
        self.state_kinds.borrow_mut().push(kind);
        self.record(next, current);
        Ok(())
    }

    fn complete(
        &self,
        statuses: Box<[Self::Status]>,
        count: &Self::Allocation,
        expected: u64,
    ) -> BurnStepResult<()> {
        // Observe ACTUAL gated candidates before their refusal/drop, not merely live owners.
        let transaction = std::mem::take(&mut *self.boundary.borrow_mut());
        let data = transaction
            .try_execute()
            .map_err(|error| runtime_error("test gated candidate read", error))?;
        for pair in data.as_chunks::<2>().0 {
            assert_eq!(pair[0].dtype(), pair[1].dtype());
            assert_eq!(pair[0].shape(), pair[1].shape());
            assert_eq!(pair[0].bytes(), pair[1].bytes());
        }
        assert_eq!(data.len() % 2, 0);
        self.inner.complete(statuses, count, expected)
    }
}
