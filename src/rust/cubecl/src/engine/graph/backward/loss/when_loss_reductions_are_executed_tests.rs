//! Actual graph-loss callers retain row observations and final gradient stores on fixed trees.

use std::error::Error;

use cubecl::CubeElement;

use super::*;
use crate::CubeClGraphError;
use crate::graph_support::upload_tensor;

#[test]
fn should_reduce_graph_losses_with_retained_rows_on_cpu() -> Result<(), Box<dyn Error>> {
    // Given: CPU client and graph loss test inputs.
    // When: executing graph loss reductions with retained rows on CPU.
    // Then: exact loss reductions and row observations are preserved.
    let client = cubecl::Device::Cpu(cubecl::cpu::CpuDevice).client();
    require_graph_loss_reductions(&client)
}

#[cfg(feature = "hip")]
#[test]
fn should_reduce_graph_losses_with_retained_rows_on_hip() -> Result<(), Box<dyn Error>> {
    // Given: HIP client and graph loss test inputs.
    // When: executing graph loss reductions with retained rows on HIP.
    // Then: exact loss reductions and row observations are preserved.
    let client = cubecl::Device::Hip(cubecl::hip::AmdDevice::default()).client();
    require_graph_loss_reductions(&client)
}

fn require_graph_loss_reductions(client: &Client) -> Result<(), Box<dyn Error>> {
    for [batch, width] in [[1, 1], [3, 37], [3, 512], [3, 513]] {
        require_mse_rows(client, batch, width)?;
        require_uniform_softmax_rows(client, batch, width)?;
    }
    require_graph_sum_overflow(client)
}

fn require_mse_rows(client: &Client, batch: usize, width: usize) -> Result<(), Box<dyn Error>> {
    let shape = TensorShape::new(&[batch as u64, width as u64])?;
    let values: Vec<_> = (0..batch)
        .flat_map(|row| std::iter::repeat_n((row + 1) as f32, width))
        .collect();
    let prediction = ResidentTensor::binary32(
        shape.clone(),
        upload_tensor(client, &[batch, width], &values)?,
    );
    let targets = vec![0.0; values.len()];
    let expected_rows: Vec<_> = (0..batch)
        .map(|row| ((row + 1) * (row + 1)) as f32)
        .collect();
    let expected_mean = expected_rows.iter().sum::<f32>() / batch as f32;
    let expected_gradient: Vec<_> = values
        .iter()
        .map(|value| (2.0 * value) / values.len() as f32)
        .collect();
    for _ in 0..2 {
        // When: actual retained graph loss computes all rows and its configured prediction gradient.
        let result = execute_retained(
            client,
            &prediction,
            &CubeClGraphTarget::MeanSquaredError {
                shape: &shape,
                values: &targets,
            },
            true,
        )?;
        // Then: independently exact squares/means and ordinary gradient stores survive each execution.
        assert_eq!(result.loss.to_bits(), expected_mean.to_bits());
        require_bits(
            &read_resident(client, &result.prediction_gradient)?,
            &expected_gradient,
        );
        let rows = result
            .per_sample_losses
            .ok_or("retained MSE row losses absent")?;
        require_bits(&read_resident(client, &rows)?, &expected_rows);
    }
    Ok(())
}

fn require_uniform_softmax_rows(
    client: &Client,
    batch: usize,
    width: usize,
) -> Result<(), Box<dyn Error>> {
    let shape = TensorShape::new(&[batch as u64, width as u64])?;
    let logits = ResidentTensor::binary32(
        shape.clone(),
        upload_tensor(client, &[batch, width], &vec![0.0; batch * width])?,
    );
    let classes: Vec<_> = (0..batch).map(|row| (row % width) as u32).collect();
    let expected_probability = 1.0_f32 / width as f32;
    let expected_gradient: Vec<_> = (0..batch * width)
        .map(|index| {
            let selected = if index % width == classes[index / width] as usize {
                1.0
            } else {
                0.0
            };
            (expected_probability - selected) / batch as f32
        })
        .collect();
    let mut previous_loss = None;
    for _ in 0..2 {
        // When: zero logits force exact row maxima/exponentials/denominators in the real graph path.
        let result = execute_retained(
            client,
            &logits,
            &CubeClGraphTarget::SoftmaxCrossEntropy {
                shape: &shape,
                class_index: &classes,
            },
            true,
        )?;
        // Then: row observations, their explicit batch mean and gradients remain joined and repeatable.
        let rows = read_resident(
            client,
            &result
                .per_sample_losses
                .ok_or("retained softmax rows absent")?,
        )?;
        assert!(rows.iter().all(|value| value.is_finite() && *value >= 0.0));
        assert!(
            rows.iter()
                .all(|value| value.to_bits() == rows[0].to_bits())
        );
        assert_eq!(
            result.loss.to_bits(),
            (rows.iter().sum::<f32>() / batch as f32).to_bits()
        );
        require_bits(
            &read_resident(client, &result.prediction_gradient)?,
            &expected_gradient,
        );
        if let Some(previous) = previous_loss {
            assert_eq!(result.loss.to_bits(), previous);
        }
        previous_loss = Some(result.loss.to_bits());
    }
    Ok(())
}

fn require_graph_sum_overflow(client: &Client) -> Result<(), Box<dyn Error>> {
    // Given: finite predictions and squares, but their total cannot fit fp32 before division.
    let shape = TensorShape::new(&[1, 4])?;
    let prediction =
        ResidentTensor::binary32(shape.clone(), upload_tensor(client, &[1, 4], &[1.0e19; 4])?);
    let result = execute_retained(
        client,
        &prediction,
        &CubeClGraphTarget::MeanSquaredError {
            shape: &shape,
            values: &[0.0; 4],
        },
        true,
    );
    // Then: the actual graph refuses the original loss stage instead of publishing a finite scaled mean.
    assert!(matches!(
        result,
        Err(CubeClGraphBackwardError::Graph(
            CubeClGraphError::NonFiniteMaterialized {
                stage: CubeClGraphStage::MeanSquaredErrorLoss,
                index: 0
            }
        ))
    ));
    Ok(())
}

#[rstest::rstest]
#[case::mean_squared_error(false)]
#[case::softmax_cross_entropy(true)]
fn should_read_status_before_the_scalar_loss_and_at_the_end_when_a_loss_is_evaluated(
    #[case] cross_entropy: bool,
) -> Result<(), Box<dyn Error>> {
    // Given: a resident prediction of two rows, and a target for the loss.
    let client = cubecl::Device::Cpu(cubecl::cpu::CpuDevice).client();
    let shape = TensorShape::new(&[2, 3])?;
    let prediction = ResidentTensor::binary32(
        shape.clone(),
        upload_tensor(&client, &[2, 3], &[0.5, -0.25, 1.0, 0.0, 0.75, -1.0])?,
    );
    let target = if cross_entropy {
        CubeClGraphTarget::SoftmaxCrossEntropy {
            shape: &shape,
            class_index: &[0, 2],
        }
    } else {
        CubeClGraphTarget::MeanSquaredError {
            shape: &shape,
            values: &[0.25; 6],
        }
    };
    crate::graph_support::take_status_reads();

    // When: the loss and its row losses are evaluated as a pass of their own.
    let result = execute_retained(&client, &prediction, &target, true)?;

    // Then: every check launched during the loss pass is read once before the scalar loss,
    // however many stages the loss has.
    assert_eq!(crate::graph_support::take_status_reads(), 1);
    assert!(result.loss.is_finite());
    Ok(())
}

use crate::engine::graph_storage_assertions::require_bits;

fn read_resident(client: &Client, tensor: &ResidentTensor) -> Result<Vec<f32>, Box<dyn Error>> {
    let bytes = client.read_one(tensor.tensor().handle.clone())?;
    Ok(f32::from_bytes(&bytes).to_vec())
}
