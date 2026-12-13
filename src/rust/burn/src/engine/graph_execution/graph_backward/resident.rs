//! Private loss receipt and resident-gradient boundary for runner-owned training composition.

use burn::tensor::{Tensor, TensorData, Transaction};

use super::terminal::{ResidentBackwardTerminal, ResidentBurnGradientRegistry, read_binary32};
use super::{
    BurnGraphBackwardError, BurnGraphTarget, InitializedBurnEngine, take_resident_reverse,
};

/// Device-resident rank-one scalar loss whose host readback is deferred until cyclic FINISH.
#[derive(Debug)]
pub(crate) struct BurnResidentLoss {
    tensor: Tensor<1>,
    identity: &'static str,
}

impl BurnResidentLoss {
    pub(crate) fn read(self) -> Result<f32, BurnGraphBackwardError> {
        let boundary = Transaction::default()
            .register(self.tensor)
            .try_execute()
            .map_err(|error| BurnGraphBackwardError::BoundaryTransaction {
                detail: format!("{error:?}"),
            })?;
        #[cfg(test)]
        crate::transfer_observation::scalar_loss();
        let actual = boundary.len();
        let [loss] = <[TensorData; 1]>::try_from(boundary).map_err(|_boundary| {
            BurnGraphBackwardError::BoundaryTensorCountMismatch {
                expected: 1,
                actual,
            }
        })?;
        Ok(read_binary32(loss, self.identity, 1)?[0])
    }
}

/// One consumed reverse whose gradients and scalar loss both stay resident on device.
pub(crate) struct BurnResidentDeferredBackward {
    loss: BurnResidentLoss,
    terminal: ResidentBackwardTerminal,
}

impl BurnResidentDeferredBackward {
    pub(crate) fn into_loss(self) -> BurnResidentLoss {
        self.loss
    }

    pub(crate) const fn gradients(&self) -> &ResidentBurnGradientRegistry {
        &self.terminal.gradient_registry
    }

    pub(crate) fn matmul_failure_detail(&self) -> Option<String> {
        self.terminal.matmul_failures.detail()
    }
}

/// One consumed reverse whose gradient payload remains resident and private.
pub(crate) struct BurnResidentBackward {
    loss: f32,
    terminal: ResidentBackwardTerminal,
}

impl BurnResidentBackward {
    pub(crate) const fn loss(&self) -> f32 {
        self.loss
    }

    pub(crate) const fn gradients(&self) -> &ResidentBurnGradientRegistry {
        &self.terminal.gradient_registry
    }

    pub(crate) fn matmul_failure_detail(&self) -> Option<String> {
        self.terminal.matmul_failures.detail()
    }
}

/// Executes reverse without reading the scalar loss to host; device `loss_finite` still gates.
pub(crate) fn backward_resident_deferred(
    engine: &mut InitializedBurnEngine,
    forward_result: &impl super::ForwardAuthority,
    target: &BurnGraphTarget<'_>,
    batch_identity: &str,
) -> Result<BurnResidentDeferredBackward, BurnGraphBackwardError> {
    let resident = take_resident_reverse(engine, forward_result, target, batch_identity)?;
    if let Some(detail) = resident.terminal.matmul_failures.detail() {
        return Err(BurnGraphBackwardError::MatmulSetup { detail });
    }
    Ok(BurnResidentDeferredBackward {
        loss: BurnResidentLoss {
            tensor: resident.loss_graph.loss.without_autodiff(),
            identity: resident.loss_graph.identity,
        },
        terminal: resident.terminal,
    })
}

pub(crate) fn backward_resident(
    engine: &mut InitializedBurnEngine,
    forward_result: &impl super::ForwardAuthority,
    target: &BurnGraphTarget<'_>,
    batch_identity: &str,
) -> Result<BurnResidentBackward, BurnGraphBackwardError> {
    let deferred = backward_resident_deferred(engine, forward_result, target, batch_identity)?;
    let loss = deferred.loss.read()?;
    Ok(BurnResidentBackward {
        loss,
        terminal: deferred.terminal,
    })
}
