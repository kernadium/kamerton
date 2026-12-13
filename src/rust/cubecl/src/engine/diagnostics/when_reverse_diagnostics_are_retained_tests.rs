//! Same-runtime CPU/HIP trajectory and truthful-readback controls for opt-in reverse retention.

use super::test_support::{
    bfloat16_configuration_with_loss, configuration_with_loss, constant_engine_with_delta,
};
use super::{
    CubeClGraphTarget, InitializedCubeClEngine, backward, backward_with_diagnostics, forward,
    materialize_diagnostic_reverse,
};
use crate::mean_squared_error::{
    MeanSquaredErrorForwardHostRequest, execute_mean_squared_error_forward_unattested,
};
use crate::softmax_cross_entropy::{
    SoftmaxCrossEntropyForwardHostRequest, execute_softmax_cross_entropy_forward_unattested,
};
use cubecl::cpu::CpuDevice;
use half::bf16;
use kamerton_configuration::{LossIdentity, WorkloadConfiguration};
use kamerton_contracts::v1::TensorShape;
use rstest::rstest;
use std::error::Error;

#[rstest]
#[case::fp32_mse(false, LossIdentity::MeanSquaredError)]
#[case::bf16_mse(true, LossIdentity::MeanSquaredError)]
#[case::fp32_cross_entropy(false, LossIdentity::SoftmaxCrossEntropy)]
#[case::bf16_cross_entropy(true, LossIdentity::SoftmaxCrossEntropy)]
fn should_preserve_exact_trajectory_when_reverse_diagnostics_are_selected(
    #[case] bfloat16: bool,
    #[case] loss: LossIdentity,
) -> Result<(), Box<dyn Error>> {
    // Given: two independent identical nonzero owners and three unequal input/target rows.
    let configuration = if bfloat16 {
        bfloat16_configuration_with_loss(2, 3, 4, 2, 2, true, loss)?
    } else {
        configuration_with_loss(2, 3, 4, 2, 2, true, loss)?
    };
    let ordinary = constant_engine_with_delta(
        &configuration,
        0.125,
        0.05,
        "output_projection.weight",
        0,
        0.03125,
    )?;
    let selected = constant_engine_with_delta(
        &configuration,
        0.125,
        0.05,
        "output_projection.weight",
        0,
        0.03125,
    )?;
    // When: the existing shared control executes both actual paths on the same CPU runtime.
    let observed = exercise(
        &cubecl::Device::Cpu(CpuDevice),
        ordinary,
        selected,
        bfloat16,
        loss,
    );
    // Then: the common production-path assertions must all finish, not a different evaluator.
    observed
}

#[cfg(feature = "hip")]
#[rstest]
#[case::fp32_mse(false, LossIdentity::MeanSquaredError)]
#[case::bf16_mse(true, LossIdentity::MeanSquaredError)]
#[case::fp32_cross_entropy(false, LossIdentity::SoftmaxCrossEntropy)]
#[case::bf16_cross_entropy(true, LossIdentity::SoftmaxCrossEntropy)]
fn should_preserve_exact_native_trajectory_when_hip_reverse_diagnostics_are_selected(
    #[case] bfloat16: bool,
    #[case] loss: LossIdentity,
) -> Result<(), Box<dyn Error>> {
    use cubecl::hip::AmdDevice;
    // Given: exact nonzero CPU-created parameter bytes as fixture setup, not a compute fallback.
    let configuration = if bfloat16 {
        bfloat16_configuration_with_loss(2, 3, 4, 2, 2, true, loss)?
    } else {
        configuration_with_loss(2, 3, 4, 2, 2, true, loss)?
    };
    let source = constant_engine_with_delta(
        &configuration,
        0.125,
        0.05,
        "output_projection.weight",
        0,
        0.03125,
    )?;
    let pack = super::dump_state(&source)?;
    let device = cubecl::Device::Hip(AmdDevice::default());
    let capture = || {
        super::capture_training_parameters(
            &device,
            &configuration,
            (
                pack.bytes(),
                pack.artifact().byte_count(),
                pack.artifact().sha256(),
            ),
            source.parameter_generation_id().clone(),
        )
    };
    // When: independent actual HIP owners execute the same ordinary/retained production control.
    let observed = exercise(&device, capture()?, capture()?, bfloat16, loss);
    // Then: same-runtime bits, actual intermediate stores/row losses and authority must all agree.
    observed
}

fn exercise(
    device: &cubecl::Device,
    mut ordinary: InitializedCubeClEngine,
    mut selected: InitializedCubeClEngine,
    bfloat16: bool,
    loss: LossIdentity,
) -> Result<(), Box<dyn Error>> {
    let workload = WorkloadConfiguration::new(3, Some(loss))?;
    let input_shape = TensorShape::new(&[3, 2])?;
    let class_shape = TensorShape::new(&[3])?;
    let inputs = [0.25, -0.5, 0.75, 0.125, -0.125, 0.875];
    let targets = [0.0, 0.125, 0.5, -0.25, 0.375_1, 0.062_6];
    let classes = [0, 1, 0];
    let target = match loss {
        LossIdentity::MeanSquaredError => CubeClGraphTarget::MeanSquaredError {
            shape: &input_shape,
            values: &targets,
        },
        LossIdentity::SoftmaxCrossEntropy => CubeClGraphTarget::SoftmaxCrossEntropy {
            shape: &class_shape,
            class_index: &classes,
        },
    };
    let a = forward(&mut ordinary, workload, &input_shape, &inputs, "retention")?;
    let b = forward(&mut selected, workload, &input_shape, &inputs, "retention")?;

    // When: one reverse retains production buffers and the other uses the ordinary path.
    let plain = backward(&mut ordinary, &a, &target, "retention")?;
    let retained = backward_with_diagnostics(&mut selected, &b, &target, "retention")?;
    let readback = materialize_diagnostic_reverse(&selected, &b, &retained)
        .map_err(|_| "capture refused")?
        .ok_or("capture missing")?;

    // Then: every numerical result is bitwise equal, and only selected actual fields are available.
    check_trajectory(&plain, &retained);
    assert!(plain.diagnostics.is_none());
    assert!(
        materialize_diagnostic_reverse(&ordinary, &a, &plain)
            .map_err(|_| "ordinary capture refused")?
            .is_none()
    );
    check_readback(&readback, loss);
    check_row_losses(
        device,
        &readback.per_sample_losses,
        b.output_values(),
        &targets,
        &classes,
        bfloat16,
        loss,
    )?;
    assert!(selected.activation_cache().is_none());
    assert!(backward_with_diagnostics(&mut selected, &b, &target, "retention").is_err());
    assert!(materialize_diagnostic_reverse(&selected, &a, &retained).is_err());
    Ok(())
}

fn check_trajectory(
    plain: &super::CubeClGraphBackwardResult,
    retained: &super::CubeClGraphBackwardResult,
) {
    kamerton_device_support::test_support::assert_backward_trajectory_bits(
        plain.loss(),
        retained.loss(),
        plain.input_gradient_values(),
        retained.input_gradient_values(),
        plain
            .gradient_registry()
            .entries()
            .iter()
            .map(|entry| (entry.canonical_name(), entry.values())),
        retained
            .gradient_registry()
            .entries()
            .iter()
            .map(|entry| (entry.canonical_name(), entry.values())),
    );
}

fn check_readback(
    readback: &super::diagnostic_readback::CubeClDiagnosticReverseReadback,
    loss: LossIdentity,
) {
    assert_eq!(readback.neurons.len(), 2);
    assert_eq!(readback.layers.len(), 3);
    assert_eq!(readback.per_sample_losses.len(), 3);
    assert_eq!(readback.output_gradient.row_count, 3);
    assert_eq!(readback.output_gradient.column_count, 2);
    assert_eq!(readback.output_gradient.values.len(), 6);
    assert!(
        readback
            .output_gradient
            .values
            .iter()
            .all(|value| value.is_finite())
    );
    assert!(
        readback
            .output_gradient
            .values
            .iter()
            .any(|value| *value != 0.0)
    );
    assert!(
        readback
            .neurons
            .iter()
            .all(|matrix| matrix.row_count == 3 && matrix.column_count == 4)
    );
    assert!(
        readback
            .layers
            .iter()
            .all(|matrix| matrix.row_count == 3 && matrix.column_count == 3)
    );
    assert!(
        readback
            .layers
            .iter()
            .flat_map(|matrix| &matrix.values)
            .any(|value| *value != 0.0)
    );
    if loss == LossIdentity::MeanSquaredError {
        assert!(
            readback
                .neurons
                .iter()
                .flat_map(|matrix| &matrix.values)
                .any(|value| *value != 0.0)
        );
    }
}

fn check_row_losses(
    device: &cubecl::Device,
    observed: &[f32],
    prediction: &[f32],
    targets: &[f32],
    classes: &[u32],
    bfloat16: bool,
    loss: LossIdentity,
) -> Result<(), Box<dyn Error>> {
    let shape = TensorShape::new(&[1, 2])?;
    let class_shape = TensorShape::new(&[1])?;
    for row in 0..3 {
        let prediction = &prediction[row * 2..row * 2 + 2];
        let expected = match loss {
            LossIdentity::MeanSquaredError => {
                let target = targets[row * 2..row * 2 + 2]
                    .iter()
                    .map(|value| {
                        if bfloat16 {
                            f32::from(bf16::from_f32(*value))
                        } else {
                            *value
                        }
                    })
                    .collect::<Vec<_>>();
                execute_mean_squared_error_forward_unattested(
                    device,
                    MeanSquaredErrorForwardHostRequest::new(&shape, prediction, &target)?,
                )?
                .loss()
            }
            LossIdentity::SoftmaxCrossEntropy => execute_softmax_cross_entropy_forward_unattested(
                device,
                SoftmaxCrossEntropyForwardHostRequest::new(
                    &shape,
                    prediction,
                    &class_shape,
                    &classes[row..row + 1],
                )?,
            )?
            .loss(),
        };
        assert_eq!(observed[row].to_bits(), expected.to_bits());
    }
    Ok(())
}
