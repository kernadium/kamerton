//! Complete graph-forward behavior and publication tests.

use std::error::Error;

use super::super::{GraphExecutionError, GraphOutputView, forward};
use super::graph_test_support::{binary32, engine, model};
use crate::configuration::WorkloadConfiguration;
use crate::kernels::{EducationalExecutionProfile, OperatorError};

struct ScalarForwardCase {
    engine: super::super::InitializedEngine,
    result: super::super::GraphForwardResult,
}

fn run_scalar_forward(
    batch_id: &str,
    profile: EducationalExecutionProfile,
) -> Result<ScalarForwardCase, Box<dyn Error>> {
    let mut engine = engine(model(true, 1, 1.0e-6)?)?;
    let input = binary32(&[2.0_f32], &[1, 1])?;
    let result = forward(
        &mut engine,
        WorkloadConfiguration::new(1, None)?,
        &input.view()?,
        batch_id,
        profile,
    )?;
    Ok(ScalarForwardCase { engine, result })
}

#[test]
fn should_match_dotnet_output_bits_when_fp32_graph_runs_forward() -> Result<(), Box<dyn Error>> {
    // Given: The asymmetric one-scalar graph and exact .NET fixture parameters.
    // When: The complete graph evaluates through the fp32 route.
    let ScalarForwardCase { engine, result } =
        run_scalar_forward("batch-1", EducationalExecutionProfile::Binary32Diagnostic)?;

    // Then: The output is bit-identical to the .NET fixture and cache binding is exact.
    let GraphOutputView::Binary32(output) = result.output()? else {
        return Err("forward returned the wrong resolved storage".into());
    };
    assert_eq!(output.value_at(&[0, 0])?.to_bits(), 0x40A0_0000);
    assert_eq!(result.batch_identity(), "batch-1");
    assert_eq!(
        engine
            .activation_cache()
            .map(super::super::ActivationCache::parameter_generation_id),
        Some(engine.parameter_generation_id())
    );
    Ok(())
}

#[test]
fn should_match_dotnet_output_bits_when_bfloat16_graph_runs_forward() -> Result<(), Box<dyn Error>>
{
    // Given: The same graph and fp32 source input resolved to bfloat16 compute storage.
    // When: Every declared activation boundary rounds through bfloat16.
    let ScalarForwardCase { engine: _, result } =
        run_scalar_forward("batch-2", EducationalExecutionProfile::BFloat16Conformance)?;

    // Then: The final stored output matches the exact .NET bfloat16 fixture bits.
    let GraphOutputView::BFloat16(output) = result.output()? else {
        return Err("forward returned the wrong resolved storage".into());
    };
    assert_eq!(output.value_at(&[0, 0])?.to_bits(), 0x40A0);
    assert_eq!(
        result.execution_profile(),
        EducationalExecutionProfile::BFloat16Conformance
    );
    Ok(())
}

#[test]
fn should_publish_no_partial_state_when_input_shape_is_wrong() -> Result<(), Box<dyn Error>> {
    // Given: One empty engine and an input whose feature width disagrees with its model.
    let mut engine = engine(model(true, 1, 1.0e-6)?)?;
    let input = binary32(&[1.0_f32, 2.0_f32], &[1, 2])?;

    // When: Graph input admission runs before any forward publication.
    let observed = forward(
        &mut engine,
        WorkloadConfiguration::new(1, None)?,
        &input.view()?,
        "batch-3",
        EducationalExecutionProfile::Binary32Diagnostic,
    );

    // Then: The exact dimension refusal is visible and the engine still owns no cache.
    assert!(matches!(
        observed,
        Err(GraphExecutionError::Operator(
            OperatorError::DimensionMismatch
        ))
    ));
    assert!(engine.activation_cache().is_none());
    Ok(())
}
