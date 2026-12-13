//! Configuration-selected wide loss evaluation over the exact retained compute-mode prediction.

use cubecl::prelude::Client;
use cubecl::std::tensor::TensorHandle;
use kamerton_contracts::v1::TensorShape;

use crate::graph_support::PassStatus;
use crate::host_boundary::{HostTensorShape, RankTwoHostShape};
use crate::{CubeClGraphStage, CubeClGraphTensorRole, mean_squared_error, softmax_cross_entropy};

use super::super::CubeClGraphBackwardError;
use super::super::forward_state::ResidentTensor;
use super::super::graph_storage::GraphStorageDataType;
use super::CubeClGraphTarget;

/// Device-resident rank-zero scalar loss whose host readback is deferred until cyclic FINISH.
pub(crate) struct CubeClResidentLoss {
    tensor: TensorHandle,
    stage: CubeClGraphStage,
}

impl CubeClResidentLoss {
    pub(crate) fn read(self, client: &Client) -> Result<f32, CubeClGraphBackwardError> {
        let values = crate::graph_support::read_checked(client, self.tensor, self.stage, 1)?;
        Ok(values[0])
    }
}

pub(super) struct LossBackwardResult<Loss> {
    pub(super) loss: Loss,
    pub(super) prediction_gradient: ResidentTensor,
    pub(super) per_sample_losses: Option<ResidentTensor>,
}

pub(super) fn execute(
    client: &Client,
    prediction: &ResidentTensor,
    target: &CubeClGraphTarget<'_>,
) -> Result<LossBackwardResult<f32>, CubeClGraphBackwardError> {
    execute_retained(client, prediction, target, false)
}

/// Evaluates the loss as a pass of its own: every check is read once before the scalar loss.
pub(super) fn execute_retained(
    client: &Client,
    prediction: &ResidentTensor,
    target: &CubeClGraphTarget<'_>,
    retain: bool,
) -> Result<LossBackwardResult<f32>, CubeClGraphBackwardError> {
    let status = PassStatus::default();
    let result = execute_in_pass(client, &status, prediction, target, retain);
    status.finish(client)?;
    let deferred = result?;
    let loss = deferred.loss.read(client)?;
    Ok(LossBackwardResult {
        loss,
        prediction_gradient: deferred.prediction_gradient,
        per_sample_losses: deferred.per_sample_losses,
    })
}

/// Launches the loss at the start of any backward pass, keeping the scalar loss resident on device.
pub(super) fn execute_in_pass(
    client: &Client,
    status: &PassStatus,
    prediction: &ResidentTensor,
    target: &CubeClGraphTarget<'_>,
    retain: bool,
) -> Result<LossBackwardResult<CubeClResidentLoss>, CubeClGraphBackwardError> {
    match target {
        CubeClGraphTarget::MeanSquaredError { values, .. } => {
            let operands = prepare_mse_operands(client, status, prediction, values)?;
            let result = mean_squared_error::execute_graph_loss_deferred(
                client,
                status,
                operands.shape,
                &operands.prediction,
                &operands.target,
            )?;
            let per_sample_losses = if retain {
                let rows =
                    RankTwoHostShape::new(prediction.shape(), CubeClGraphTensorRole::Prediction)?;
                let tensor = mean_squared_error::retain_row_losses(
                    client,
                    status,
                    rows,
                    &result.squared_difference,
                )?;
                Some(ResidentTensor::binary32(
                    row_shape(rows.batch_size())?,
                    tensor,
                ))
            } else {
                None
            };
            finish_loss_backward(
                client,
                status,
                prediction,
                CubeClResidentLoss {
                    tensor: result.loss_tensor,
                    stage: CubeClGraphStage::MeanSquaredErrorLoss,
                },
                per_sample_losses,
                result.prediction_gradient,
                CubeClGraphStage::MeanSquaredErrorPredictionGradient,
            )
        }
        CubeClGraphTarget::SoftmaxCrossEntropy { class_index, .. } => {
            let (shape, binary32_logits) = widen_logits(client, prediction)?;
            let result = softmax_cross_entropy::execute_graph_loss_deferred(
                client,
                status,
                shape,
                &binary32_logits,
                class_index,
            )?;
            let per_sample_losses = if retain {
                Some(ResidentTensor::binary32(
                    row_shape(shape.batch_size())?,
                    result.row_losses,
                ))
            } else {
                None
            };
            finish_loss_backward(
                client,
                status,
                prediction,
                CubeClResidentLoss {
                    tensor: result.loss_tensor,
                    stage: CubeClGraphStage::SoftmaxCrossEntropyLoss,
                },
                per_sample_losses,
                result.logits_gradient,
                CubeClGraphStage::SoftmaxLogitsGradient,
            )
        }
    }
}

fn finish_loss_backward<Loss>(
    client: &Client,
    status: &PassStatus,
    prediction: &ResidentTensor,
    loss: Loss,
    per_sample_losses: Option<ResidentTensor>,
    binary32_gradient: TensorHandle,
    stage: CubeClGraphStage,
) -> Result<LossBackwardResult<Loss>, CubeClGraphBackwardError> {
    Ok(LossBackwardResult {
        loss,
        per_sample_losses,
        prediction_gradient: store_prediction_gradient(
            client,
            status,
            prediction.shape().clone(),
            binary32_gradient,
            prediction.storage_data_type(),
            stage,
        )?,
    })
}

fn widen_logits<'shape>(
    client: &Client,
    prediction: &'shape ResidentTensor,
) -> Result<(RankTwoHostShape<'shape>, TensorHandle), CubeClGraphBackwardError> {
    let shape = RankTwoHostShape::new(prediction.shape(), CubeClGraphTensorRole::Logits)?;
    let binary32_logits = prediction.storage_data_type().widen_to_binary32(
        client,
        prediction.tensor(),
        &shape.matrix_dimensions(),
        CubeClGraphStage::SoftmaxRowMaximum,
    )?;
    Ok((shape, binary32_logits))
}

struct MseOperands<'shape> {
    shape: HostTensorShape<'shape>,
    prediction: TensorHandle,
    target: TensorHandle,
}

fn prepare_mse_operands<'shape>(
    client: &Client,
    status: &PassStatus,
    prediction: &'shape ResidentTensor,
    values: &[f32],
) -> Result<MseOperands<'shape>, CubeClGraphBackwardError> {
    let storage_data_type = prediction.storage_data_type();
    let shape = HostTensorShape::new(prediction.shape(), CubeClGraphTensorRole::Prediction)?;
    let stage = CubeClGraphStage::MeanSquaredErrorDifference;
    let binary32_prediction = storage_data_type.widen_to_binary32(
        client,
        prediction.tensor(),
        shape.dimensions(),
        stage,
    )?;
    let compute_target =
        storage_data_type.upload_in_pass(client, status, shape.dimensions(), values, stage)?;
    let binary32_target =
        storage_data_type.widen_to_binary32(client, &compute_target, shape.dimensions(), stage)?;
    Ok(MseOperands {
        shape,
        prediction: binary32_prediction,
        target: binary32_target,
    })
}

fn store_prediction_gradient(
    client: &Client,
    status: &PassStatus,
    shape: TensorShape,
    binary32_gradient: TensorHandle,
    storage_data_type: GraphStorageDataType,
    stage: CubeClGraphStage,
) -> Result<ResidentTensor, CubeClGraphBackwardError> {
    let host = HostTensorShape::new(&shape, CubeClGraphTensorRole::ResultGradient)?;
    let tensor = storage_data_type.round_binary32_in_pass(
        client,
        status,
        &binary32_gradient,
        host.dimensions(),
        stage,
    )?;
    Ok(ResidentTensor::new(shape, tensor, storage_data_type))
}

fn row_shape(batch: usize) -> Result<TensorShape, CubeClGraphBackwardError> {
    TensorShape::new(&[batch as u64]).map_err(|_| CubeClGraphBackwardError::RetainedStateMismatch)
}

#[cfg(test)]
#[path = "loss/when_loss_reductions_are_executed_tests.rs"]
mod when_loss_reductions_are_executed_tests;

#[cfg(test)]
mod when_bfloat16_loss_boundary_is_stored_tests {
    use std::error::Error;

    use cubecl::CubeElement;
    use cubecl::cpu::CpuDevice;
    use cubecl::prelude::Client;
    use half::bf16;
    use kamerton_contracts::v1::TensorShape;

    use super::*;

    #[test]
    fn should_round_mse_target_to_compute_storage_when_bfloat16_loss_executes()
    -> Result<(), Box<dyn Error>> {
        // Given: one target lies exactly halfway between bf16 values and rounds back to prediction.
        let client = cubecl::Device::Cpu(CpuDevice).client();
        let shape = TensorShape::new(&[1, 2])?;
        let prediction = published_bfloat16(&client, &shape, &[0.5, 0.5])?;
        let midpoint_target = f32::from_bits(0x3F00_8000);
        assert_eq!(bf16::from_f32(midpoint_target).to_bits(), 0x3F00);

        // When: MSE evaluates in fp32 and stores only its final prediction gradient to bf16.
        let result = execute(
            &client,
            &prediction,
            &CubeClGraphTarget::MeanSquaredError {
                shape: &shape,
                values: &[midpoint_target, 0.25],
            },
        )?;

        // Then: the compute-mode target rounding and final gradient bytes are exact.
        assert_eq!(result.loss.to_bits(), 0.031_25_f32.to_bits());
        assert_eq!(
            result.prediction_gradient.storage_data_type(),
            GraphStorageDataType::BFloat16
        );
        assert_eq!(
            read_bfloat16(&client, &result.prediction_gradient)?,
            [bf16::from_f32(0.0), bf16::from_f32(0.25),]
        );
        Ok(())
    }

    #[test]
    fn should_keep_cross_entropy_probability_wide_when_bfloat16_loss_reverses()
    -> Result<(), Box<dyn Error>> {
        // Given: non-half literal logits whose early bf16 probability store changes final bits.
        let client = cubecl::Device::Cpu(CpuDevice).client();
        let shape = TensorShape::new(&[1, 2])?;
        let prediction = published_bfloat16(&client, &shape, &[0.0, -0.375])?;

        // When: probability, one-hot subtraction, and batch division remain resident fp32.
        let result = execute(
            &client,
            &prediction,
            &CubeClGraphTarget::SoftmaxCrossEntropy {
                shape: &TensorShape::new(&[1])?,
                class_index: &[0],
            },
        )?;

        // Then: one final bf16 store produces the independent BED1/3ED1 discriminator.
        assert_eq!(
            result.prediction_gradient.storage_data_type(),
            GraphStorageDataType::BFloat16
        );
        assert_eq!(
            read_bfloat16(&client, &result.prediction_gradient)?
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            [0xBED1, 0x3ED1]
        );
        Ok(())
    }

    fn published_bfloat16(
        client: &Client,
        shape: &TensorShape,
        values: &[f32],
    ) -> Result<ResidentTensor, CubeClGraphBackwardError> {
        let storage_data_type = GraphStorageDataType::BFloat16;
        let dimensions = shape
            .dimensions()
            .iter()
            .copied()
            .map(usize::try_from)
            .collect::<Result<Vec<_>, _>>()
            .map_err(|_| CubeClGraphBackwardError::RetainedStateMismatch)?;
        let tensor =
            storage_data_type.upload(client, &dimensions, values, CubeClGraphStage::Prediction)?;
        Ok(ResidentTensor::new(
            shape.clone(),
            tensor,
            storage_data_type,
        ))
    }

    fn read_bfloat16(
        client: &Client,
        tensor: &ResidentTensor,
    ) -> Result<Vec<bf16>, Box<dyn Error>> {
        let bytes = client.read_one(tensor.tensor().handle.clone())?;
        Ok(bf16::from_bytes(&bytes).to_vec())
    }
}
