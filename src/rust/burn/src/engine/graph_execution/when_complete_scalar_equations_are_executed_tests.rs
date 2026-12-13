//! Exact complete-graph unit witnesses; no cross-engine reduction tolerance is invented.

use super::*;
use kamerton_configuration::{
    LossIdentity, ParameterKind, ParameterShapeDescriptor, ParameterShapePlan,
};
use kamerton_contracts::v1::TensorShape;
use std::error::Error;

fn execution(
    backend: &str,
    dtype: &str,
) -> Result<kamerton_contracts::v1::ExecutionConfiguration, Box<dyn Error>> {
    Ok(match backend {
        #[cfg(feature = "cpu")]
        "cpu" => when_cpu_graph_is_executed_tests::execution(dtype),
        #[cfg(feature = "rocm")]
        "rocm" => {
            assert_eq!(dtype, "bf16");
            crate::process::test_admitted_execution()
        }
        _ => return Err("fixture backend is not compiled".into()),
    })
}

fn engine(
    backend: &str,
    dtype: &str,
    bias: bool,
    loss: LossIdentity,
) -> Result<InitializedBurnEngine, Box<dyn Error>> {
    let execution = execution(backend, dtype)?;
    let configuration = crate::test_support::with_execution(
        crate::test_support::configuration_with_loss(bias, loss)?,
        &execution,
    )?;
    let configuration = crate::test_support::with_dimensions(configuration, [4, 3, 2, 5, 2])?;
    let mut engine = initialize_selected_unregistered(
        &configuration,
        &crate::test_support::initialization_input(0)?,
    )?;
    // These exact equations are wiring witnesses, not matrix/TOL acceptance.
    #[cfg(feature = "rocm")]
    if backend == "rocm" {
        engine.select_exact_wiring_route();
    }
    let model = engine.model_configuration();
    let plan = ParameterShapePlan::new(&model);
    let mut parameters = Vec::new();
    for ordinal in 0..plan.parameter_count() {
        let descriptor = plan.descriptor(ordinal)?;
        let values = wiring_parameter_values(&descriptor)?;
        parameters.push(registry::HostParameter::new(descriptor, values)?);
    }
    engine.parameter_registry = BurnParameterRegistry::upload(engine.device(), parameters)?;
    Ok(engine)
}

fn wiring_parameter_values(
    descriptor: &ParameterShapeDescriptor,
) -> Result<Vec<f32>, Box<dyn Error>> {
    let count = usize::try_from(descriptor.shape().element_count())?;
    let mut values = match descriptor.kind() {
        ParameterKind::NormalizationScale => vec![1.0; count],
        ParameterKind::Bias => vec![0.25; count],
        ParameterKind::MatrixWeight => vec![0.0; count],
    };
    let name = descriptor.canonical_name();
    if name == "input_projection.weight" {
        values[0] = 1.0;
    }
    if name.ends_with("up_projection.weight") || name == "output_projection.weight" {
        for row in values.as_chunks_mut::<2>().0 {
            row[0] = 1.0;
        }
    }
    if name.ends_with("down_projection.weight") {
        values[..5].fill(0.125);
    }
    Ok(values)
}

#[rstest::rstest]
#[cfg_attr(
    feature = "cpu",
    case::cpu_bf16_unbiased_mse("cpu", "bf16", false, LossIdentity::MeanSquaredError)
)]
#[cfg_attr(
    feature = "cpu",
    case::cpu_bf16_biased_mse("cpu", "bf16", true, LossIdentity::MeanSquaredError)
)]
#[cfg_attr(
    feature = "cpu",
    case::cpu_fp32_unbiased_mse("cpu", "fp32", false, LossIdentity::MeanSquaredError)
)]
#[cfg_attr(
    feature = "cpu",
    case::cpu_fp32_biased_mse("cpu", "fp32", true, LossIdentity::MeanSquaredError)
)]
#[cfg_attr(
    feature = "cpu",
    case::cpu_bf16_unbiased_ce("cpu", "bf16", false, LossIdentity::SoftmaxCrossEntropy)
)]
#[cfg_attr(
    feature = "cpu",
    case::cpu_bf16_biased_ce("cpu", "bf16", true, LossIdentity::SoftmaxCrossEntropy)
)]
#[cfg_attr(
    feature = "cpu",
    case::cpu_fp32_unbiased_ce("cpu", "fp32", false, LossIdentity::SoftmaxCrossEntropy)
)]
#[cfg_attr(
    feature = "cpu",
    case::cpu_fp32_biased_ce("cpu", "fp32", true, LossIdentity::SoftmaxCrossEntropy)
)]
#[cfg_attr(
    feature = "rocm",
    case::rocm_bf16_unbiased_mse("rocm", "bf16", false, LossIdentity::MeanSquaredError)
)]
#[cfg_attr(
    feature = "rocm",
    case::rocm_bf16_biased_mse("rocm", "bf16", true, LossIdentity::MeanSquaredError)
)]
#[cfg_attr(
    feature = "rocm",
    case::rocm_bf16_unbiased_ce("rocm", "bf16", false, LossIdentity::SoftmaxCrossEntropy)
)]
#[cfg_attr(
    feature = "rocm",
    case::rocm_bf16_biased_ce("rocm", "bf16", true, LossIdentity::SoftmaxCrossEntropy)
)]
fn should_match_independent_complete_equations_with_nontrivial_shapes(
    #[case] backend: &str,
    #[case] dtype: &str,
    #[case] bias: bool,
    #[case] loss: LossIdentity,
) -> Result<(), Box<dyn Error>> {
    // Given: B4/I3/D2/F5/O2/two blocks, nonzero gate-weight adjoints and independently exact stores.
    let mut engine = engine(backend, dtype, bias, loss)?;
    let input = [
        1.0, 0.5, 0.25, -1.0, -0.5, 0.0, 1.0, 0.25, 0.0, -1.0, 0.0, 0.5,
    ];
    let mse = [0.25, -0.5, 1.5, 0.75, -0.25, 0.5, 0.0, -1.0];
    let classes = [0, 0, 0, 1];
    let input_shape = TensorShape::new(&[4, 3])?;
    let output_shape = TensorShape::new(&[4, 2])?;
    let class_shape = TensorShape::new(&[4])?;
    let (expected, target) = match loss {
        LossIdentity::MeanSquaredError => (
            manual_reference::evaluate_mse(&engine, &input, &mse)?,
            BurnGraphTarget::MeanSquaredError {
                shape: &output_shape,
                values: &mse,
            },
        ),
        LossIdentity::SoftmaxCrossEntropy => (
            manual_reference::evaluate_softmax_cross_entropy(&engine, &input, &classes)?,
            BurnGraphTarget::SoftmaxCrossEntropy {
                shape: &class_shape,
                class_index: &classes,
            },
        ),
    };
    // When: the single production model differentiates each configured complete scalar objective.
    let prediction = forward(&mut engine, &input_shape, &input, "exact-complete")?;
    let reverse = backward(&mut engine, &prediction, &target, "exact-complete")?;
    // Then: every logical prediction/input/master gradient matches the independent GRAPH equations.
    manual_reference::assertions::assert_binary32_bits(
        prediction.output_values(),
        &expected.prediction,
    );
    manual_reference::assertions::assert_matches_manual_reference(&reverse, &expected);
    let gate_is_nonzero = reverse
        .gradient_registry()
        .get("blocks.00000000.gate_projection.weight")
        .ok_or("gate weight gradient absent")?
        .values()
        .iter()
        .any(|value| *value != 0.0);
    // Equal CE logits/weights cancel trunk seeds exactly; MSE retains nonzero branch adjoints.
    assert_eq!(gate_is_nonzero, loss == LossIdentity::MeanSquaredError);
    Ok(())
}
