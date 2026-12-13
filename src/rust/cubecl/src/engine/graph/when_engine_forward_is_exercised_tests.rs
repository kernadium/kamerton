//! Complete graph-forward KATs through the available physical CubeCL CPU runtime.

use kamerton_contracts::v1::TensorShape;
use std::error::Error;

use super::test_support::{configuration, fixed_engine};
use super::{CubeClGraphForwardError, forward, initialize};
use crate::{CubeClGraphError, CubeClGraphStage};

#[test]
fn should_match_reference_bits_when_bias_modes_run_on_cpu() -> Result<(), Box<dyn Error>> {
    // Given: the one-scalar .NET Educational witness plus exact zero and nonzero bias variants.
    let shape = TensorShape::new(&[1, 1])?;
    for (output_bias, bias_value, expected_bits, expected_cache_len) in [
        (false, 0.0, 0x40A0_0000, 4),
        (true, 0.0, 0x40A0_0000, 5),
        (true, 0.5, 0x40B0_0000, 5),
    ] {
        let configuration = configuration(1, 1, 1, 1, 1, output_bias)?;
        let mut engine = fixed_engine(&configuration, bias_value, None)?;

        // When: every graph stage runs through fresh CubeCL CPU allocations.
        let result = forward(
            &mut engine,
            *configuration.workload_configuration().ok_or("workload")?,
            &shape,
            &[2.0],
            "batch-1",
        )?;

        // Then: exact output bits, identity, shape, and complete ordered cache extent agree.
        assert_eq!(result.output_shape(), &shape);
        assert_eq!(result.output_values()[0].to_bits(), expected_bits);
        assert_eq!(result.batch_identity(), "batch-1");
        assert_eq!(
            result.parameter_generation_id(),
            engine.parameter_generation_id().as_str()
        );
        let cache = engine.activation_cache().ok_or("missing cache")?;
        assert_eq!(
            cache.parameter_generation_id(),
            result.parameter_generation_id()
        );
        assert_eq!(cache.batch_identity(), "batch-1");
        assert_eq!(cache.len(), expected_cache_len);
    }
    Ok(())
}

#[test]
fn should_retain_every_block_record_when_multiblock_graph_succeeds() -> Result<(), Box<dyn Error>> {
    // Given: an asymmetric two-block graph whose output remains finite.
    let configuration = configuration(2, 2, 3, 2, 2, false)?;
    let mut engine = initialize(
        &cubecl::Device::Cpu(cubecl::cpu::CpuDevice),
        &crate::engine::test_support::initialization_configuration(&configuration)?,
        &crate::engine::test_support::initialization_input(0)?,
    )?;
    let shape = TensorShape::new(&[1, 2])?;

    // When: the complete model-level forward succeeds.
    let result = forward(
        &mut engine,
        *configuration.workload_configuration().ok_or("workload")?,
        &shape,
        &[1.0, -0.5],
        "batch-many",
    )?;

    // Then: all outputs are fresh finite values and 3*L+1 cache records were retained.
    assert_eq!(result.output_shape(), &shape);
    assert!(result.output_values().iter().all(|value| value.is_finite()));
    assert_eq!(engine.activation_cache().map(|cache| cache.len()), Some(7));
    Ok(())
}

#[test]
fn should_preserve_first_authority_when_second_forward_is_requested() -> Result<(), Box<dyn Error>>
{
    // Given: one successful prediction and its exact engine-owned one-use authority.
    let configuration = configuration(1, 1, 1, 1, 1, false)?;
    let mut engine = fixed_engine(&configuration, 0.0, None)?;
    let shape = TensorShape::new(&[1, 1])?;
    let first = forward(
        &mut engine,
        *configuration.workload_configuration().ok_or("workload")?,
        &shape,
        &[2.0],
        "batch-first",
    )?;
    let first_bits = first.output_values()[0].to_bits();

    // When: another forward is requested before a matching backward consumes the first.
    let observed = forward(
        &mut engine,
        *configuration.workload_configuration().ok_or("workload")?,
        &shape,
        &[3.0],
        "batch-second",
    );

    // Then: the request is refused without replacing either retained authority or result bytes.
    assert!(matches!(
        observed,
        Err(CubeClGraphForwardError::OutstandingForwardAuthority)
    ));
    assert_eq!(first.output_values()[0].to_bits(), first_bits);
    assert_eq!(first.batch_identity(), "batch-first");
    assert_eq!(
        engine
            .activation_cache()
            .map(|cache| cache.batch_identity()),
        Some("batch-first")
    );
    Ok(())
}

#[test]
fn should_read_every_status_check_once_when_a_forward_pass_executes() -> Result<(), Box<dyn Error>>
{
    // Given: a graph whose operators each launch a finite-status check.
    let configuration = configuration(1, 1, 1, 1, 1, true)?;
    let mut engine = fixed_engine(&configuration, 0.5, None)?;
    let shape = TensorShape::new(&[1, 1])?;
    crate::graph_support::take_status_reads();

    // When: one forward pass executes.
    let result = forward(
        &mut engine,
        *configuration.workload_configuration().ok_or("workload")?,
        &shape,
        &[2.0],
        "batch-status",
    )?;

    // Then: the pass waited for all its checks once, and its prediction is unchanged.
    assert_eq!(crate::graph_support::take_status_reads(), 1);
    assert_eq!(result.output_values()[0].to_bits(), 0x40B0_0000);
    Ok(())
}

#[test]
fn should_publish_nothing_when_late_projection_is_nonfinite() -> Result<(), Box<dyn Error>> {
    // Given: finite admitted parameters that overflow only at the block down projection.
    let configuration = configuration(1, 1, 1, 1, 1, false)?;
    let mut engine = fixed_engine(&configuration, 0.0, Some(f32::MAX))?;
    let shape = TensorShape::new(&[1, 1])?;

    // When: execution reaches that late materialization after earlier local cache records.
    let observed = forward(
        &mut engine,
        *configuration.workload_configuration().ok_or("workload")?,
        &shape,
        &[2.0],
        "batch-overflow",
    );

    // Then: the exact nonfinite stage escapes and neither state nor cache is published.
    assert!(matches!(
        observed,
        Err(CubeClGraphForwardError::Graph(
            CubeClGraphError::NonFiniteMaterialized {
                stage: CubeClGraphStage::DownProjection,
                index: 0,
            }
        ))
    ));
    assert!(engine.activation_cache().is_none());
    Ok(())
}

#[test]
fn should_own_prediction_when_caller_storage_and_engine_are_dropped() -> Result<(), Box<dyn Error>>
{
    // Given: caller-owned input storage and a fixed finite engine.
    let shape = TensorShape::new(&[1, 1])?;
    let configuration = configuration(1, 1, 1, 1, 1, false)?;
    let mut input = vec![2.0];
    let result = {
        let mut engine = fixed_engine(&configuration, 0.0, None)?;
        let result = forward(
            &mut engine,
            *configuration.workload_configuration().ok_or("workload")?,
            &shape,
            &input,
            "batch-owned",
        )?;
        input[0] = -99.0;
        result
    };

    // When: caller storage is changed and both source owners leave scope.
    // Then: the retained immutable prediction and batch identity remain exact.
    assert_eq!(result.output_values()[0].to_bits(), 0x40A0_0000);
    assert_eq!(result.batch_identity(), "batch-owned");
    Ok(())
}
