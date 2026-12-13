//! Finite stored moments must not turn an infinite denominator into a zero update.

use super::*;
use crate::backend_adapter::authenticate_step_completion_boundary;
use crate::optimizer::OptimizerStepError;
use burn::tensor::{DType, Int, Transaction};
use kamerton_configuration::{OptimizerConfiguration, OptimizerVariant};

#[test]
fn should_refuse_corrected_second_overflow_on_cpu() -> Result<(), Box<dyn std::error::Error>> {
    // Given: finite admitted state whose age-one correction overflows binary32.
    let device = crate::graph_support::cpu_autodiff_device();
    // When: the actual AdamW program and completion receipt run on the CPU backend.
    for active in [true, false] {
        assert_corrected_second_refusal_on(&device, active)?;
    }
    // Then: the shared control requires the production nonfinite error, not a domain error.
    Ok(())
}

#[cfg(feature = "rocm")]
#[test]
fn should_refuse_corrected_second_overflow_on_rocm() -> Result<(), Box<dyn std::error::Error>> {
    // Given: the same finite stored state on the actual ROCm backend.
    let device = crate::graph_support::rocm_autodiff_device(0);
    // When: the actual device program and bounded receipt execute.
    for active in [true, false] {
        assert_corrected_second_refusal_on(&device, active)?;
    }
    // Then: deleting the corrected-second guard restores the silent zero adaptive update.
    Ok(())
}

fn assert_corrected_second_refusal_on(
    device: &burn::tensor::Device,
    active: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    let configuration =
        OptimizerConfiguration::new(OptimizerVariant::AdamW32, 0.01, 0.9, 0.95, 1e-8, 0.0)?;
    let scalars = OptimizerStepScalars::new(&configuration);
    let transition = apply_adamw(
        AdamProgramInput::<1> {
            active: Some(Tensor::full(
                [1],
                f32::from(u8::from(active)),
                (device, DType::F32),
            )),
            parameter: Tensor::ones([1], (device, DType::F32)),
            gradient: Tensor::ones([1], (device, DType::F32)),
            current_first: Tensor::full([1], 1e30, (device, DType::F32)),
            current_second: Tensor::full([1], f32::MAX, (device, DType::F32)),
            next_first_products: Tensor::full([1], scalars.beta_one(), (device, DType::F32)),
            next_second_products: Tensor::full([1], scalars.beta_two(), (device, DType::F32)),
        },
        scalars,
        false,
    );
    // Given: all published numerical candidates remain finite, exposing the lost intermediate.
    let count = Tensor::<1, Int>::ones([1], (device, DType::U64))
        .mask_fill(transition.status.clone().bool_not(), 0);
    let data = Transaction::default()
        .register(transition.parameter)
        .register(transition.first_moment)
        .register(transition.second_moment)
        .register(transition.status)
        .register(transition.finite)
        .register(count)
        .try_execute()?;
    assert_eq!(data[0].as_slice::<f32>()?, &[1.0]);
    assert!(data[1].as_slice::<f32>()?[0].is_finite());
    assert!(data[2].as_slice::<f32>()?[0].is_finite());
    if !active {
        assert_eq!(data[1].as_slice::<f32>()?, &[1e30]);
        assert_eq!(data[2].as_slice::<f32>()?, &[f32::MAX]);
    }
    // When: the existing production receipt authenticates failed status and unchanged count.
    let boundary = data.into_iter().skip(3).collect::<Vec<_>>();
    let result = authenticate_step_completion_boundary(boundary, 1, 1);
    // Then: infinity in the corrected denominator is a nonfinite failure even with finite outputs.
    if active {
        assert!(
            matches!(result, Err(OptimizerStepError::NonFiniteStepValue)),
            "receipt={result:?}; parameter remained 1 and produced moments remained finite"
        );
    } else {
        assert!(
            result.is_ok(),
            "frozen finite state must remain admissible: {result:?}"
        );
    }
    Ok(())
}
