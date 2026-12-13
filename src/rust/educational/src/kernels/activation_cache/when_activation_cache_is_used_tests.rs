//! Behavior tests for the engine-owned activation-cache boundary.

use std::error::Error;

use crate::data_type::Tensor;
use crate::engine::{ActivationCache, ActivationCacheError};

use super::super::kernel_test_support::{
    binary32, consume_dense_cache, invocation, record_dense_cache,
};
use super::super::{
    ActivationCachePort, DenseBackwardResult, DenseForwardResult, EducationalExecutionProfile,
    OperatorError, RmsNormBackwardResult, RmsNormForwardResult, rms_norm_backward,
    rms_norm_forward, silu_backward, silu_forward, swiglu_backward, swiglu_forward,
};

const BATCH_IDENTITY: &str = "batch-0001";
const DENSE_INVOCATION: &str = "output.dense";
const RMS_NORM_INVOCATION: &str = "block-00000000.rms-norm";
const SILU_INVOCATION: &str = "block-00000000.silu";
const SWIGLU_INVOCATION: &str = "block-00000000.swiglu";
const PROFILE: EducationalExecutionProfile = EducationalExecutionProfile::Binary32Diagnostic;

struct CachedGraphFixture {
    input: Tensor<f32>,
    weight: Tensor<f32>,
    dense_result_gradient: Tensor<f32>,
    residual_stream: Tensor<f32>,
    normalization_scale: Tensor<f32>,
    rms_result_gradient: Tensor<f32>,
    gate_projection: Tensor<f32>,
    swiglu_result_gradient: Tensor<f32>,
    up_projection: Tensor<f32>,
    dense_forward_result: DenseForwardResult<f32>,
    rms_forward_result: RmsNormForwardResult<f32>,
    silu_gate: Tensor<f32>,
    gated_activation: Tensor<f32>,
}

struct GraphBackwardResults {
    silu_input_gradient: Tensor<f32>,
    gate_projection_gradient: Tensor<f32>,
    rms_backward_result: RmsNormBackwardResult<f32>,
    dense_backward_result: DenseBackwardResult<f32>,
    repeated_dense_error: Option<OperatorError>,
}

fn record_graph_forwards(
    activation_cache: &mut ActivationCache,
    generation_id: &str,
) -> Result<CachedGraphFixture, Box<dyn Error>> {
    let input = binary32(&[1.0, -2.0], &[1, 2])?;
    let weight = binary32(&[0.5, 0.25], &[1, 2])?;
    let bias = binary32(&[0.0], &[1])?;
    let dense_result_gradient = binary32(&[1.0], &[1, 1])?;
    let residual_stream = binary32(&[2.0, -1.0], &[1, 2])?;
    let normalization_scale = binary32(&[1.0, 1.5], &[2])?;
    let rms_result_gradient = binary32(&[0.25, -0.5], &[1, 2])?;
    let gate_projection = binary32(&[-1.0, 2.0], &[1, 2])?;
    let swiglu_result_gradient = binary32(&[0.5, -0.25], &[1, 2])?;
    let up_projection = binary32(&[3.0, 4.0], &[1, 2])?;
    let dense_forward_result = record_dense_cache(
        activation_cache,
        generation_id,
        BATCH_IDENTITY,
        DENSE_INVOCATION,
        &input.view()?,
        &weight.view()?,
        &bias.view()?,
    )?;
    let rms_forward_result = rms_norm_forward(
        &residual_stream.view()?,
        &normalization_scale.view()?,
        1.0e-6,
        invocation(
            activation_cache,
            generation_id,
            BATCH_IDENTITY,
            RMS_NORM_INVOCATION,
        ),
        PROFILE,
    )?;
    let silu_gate = silu_forward(
        &gate_projection.view()?,
        invocation(
            activation_cache,
            generation_id,
            BATCH_IDENTITY,
            SILU_INVOCATION,
        ),
        PROFILE,
    )?;
    let gated_activation = swiglu_forward(
        &up_projection.view()?,
        &gate_projection.view()?,
        invocation(
            activation_cache,
            generation_id,
            BATCH_IDENTITY,
            SWIGLU_INVOCATION,
        ),
        PROFILE,
    )?;
    Ok(CachedGraphFixture {
        input,
        weight,
        dense_result_gradient,
        residual_stream,
        normalization_scale,
        rms_result_gradient,
        gate_projection,
        swiglu_result_gradient,
        up_projection,
        dense_forward_result,
        rms_forward_result,
        silu_gate,
        gated_activation,
    })
}

fn consume_graph_backwards(
    fixture: &CachedGraphFixture,
    activation_cache: &mut ActivationCache,
    generation_id: &str,
) -> Result<GraphBackwardResults, Box<dyn Error>> {
    let swiglu_backward_result = swiglu_backward(
        &fixture.up_projection.view()?,
        &fixture.gate_projection.view()?,
        &fixture.swiglu_result_gradient.view()?,
        invocation(
            activation_cache,
            generation_id,
            BATCH_IDENTITY,
            SWIGLU_INVOCATION,
        ),
        PROFILE,
    )?;
    let silu_input_gradient = silu_backward(
        &fixture.gate_projection.view()?,
        &fixture.swiglu_result_gradient.view()?,
        invocation(
            activation_cache,
            generation_id,
            BATCH_IDENTITY,
            SILU_INVOCATION,
        ),
        PROFILE,
    )?;
    let (_, gate_projection_gradient) = swiglu_backward_result.into_parts();
    let rms_backward_result = rms_norm_backward(
        &fixture.residual_stream.view()?,
        &fixture.normalization_scale.view()?,
        &fixture.rms_result_gradient.view()?,
        &fixture
            .rms_forward_result
            .inverse_root_mean_square()
            .view()?,
        invocation(
            activation_cache,
            generation_id,
            BATCH_IDENTITY,
            RMS_NORM_INVOCATION,
        ),
        PROFILE,
    )?;
    let input = fixture.input.view()?;
    let weight = fixture.weight.view()?;
    let result_gradient = fixture.dense_result_gradient.view()?;
    let dense_backward_result = consume_dense_cache(
        activation_cache,
        generation_id,
        BATCH_IDENTITY,
        DENSE_INVOCATION,
        &input,
        &weight,
        &result_gradient,
    )?;
    let repeated_dense_error = consume_dense_cache(
        activation_cache,
        generation_id,
        BATCH_IDENTITY,
        DENSE_INVOCATION,
        &input,
        &weight,
        &result_gradient,
    )
    .err();
    Ok(GraphBackwardResults {
        silu_input_gradient,
        gate_projection_gradient,
        rms_backward_result,
        dense_backward_result,
        repeated_dense_error,
    })
}

#[test]
fn should_consume_each_matching_entry_once_when_one_graph_cache_covers_four_operations()
-> Result<(), Box<dyn Error>> {
    // Given: four forward operations append their exact retained views to one graph-owned cache.
    let mut activation_cache = ActivationCache::new_for_test(BATCH_IDENTITY)?;
    let generation_id = activation_cache.parameter_generation_id().to_owned();
    let fixture = record_graph_forwards(&mut activation_cache, &generation_id)?;

    // When: matching reverse operations consume the records in reverse graph order.
    let backward = consume_graph_backwards(&fixture, &mut activation_cache, &generation_id)?;

    // Then: arithmetic results remain observable and every second consumption is refused.
    assert_eq!(
        fixture.dense_forward_result.result().shape().dimensions(),
        &[1, 1]
    );
    assert_eq!(fixture.gated_activation.shape().dimensions(), &[1, 2]);
    assert_eq!(fixture.silu_gate.shape().dimensions(), &[1, 2]);
    assert_eq!(backward.silu_input_gradient.shape().dimensions(), &[1, 2]);
    assert_eq!(
        backward.gate_projection_gradient.shape().dimensions(),
        &[1, 2]
    );
    assert_eq!(
        backward
            .rms_backward_result
            .input_gradient()
            .shape()
            .dimensions(),
        &[1, 2]
    );
    assert_eq!(
        backward
            .dense_backward_result
            .input_gradient()
            .shape()
            .dimensions(),
        &[1, 2]
    );
    assert_eq!(
        backward.repeated_dense_error,
        Some(OperatorError::StaleOrMissingCache)
    );
    Ok(())
}

#[test]
fn should_refuse_new_forward_records_when_backward_consumption_has_started()
-> Result<(), Box<dyn Error>> {
    // Given: a dense forward entry has been consumed successfully.
    let mut activation_cache = ActivationCache::new_for_test(BATCH_IDENTITY)?;
    let generation_id = activation_cache.parameter_generation_id().to_owned();
    let input = binary32(&[1.0], &[1, 1])?;
    let weight = binary32(&[1.0], &[1, 1])?;
    let bias = binary32(&[0.0], &[1])?;
    let result_gradient = binary32(&[1.0], &[1, 1])?;
    let input_view = input.view()?;
    let weight_view = weight.view()?;
    let bias_view = bias.view()?;
    let result_gradient_view = result_gradient.view()?;
    record_dense_cache(
        &mut activation_cache,
        &generation_id,
        BATCH_IDENTITY,
        DENSE_INVOCATION,
        &input_view,
        &weight_view,
        &bias_view,
    )?;
    consume_dense_cache(
        &mut activation_cache,
        &generation_id,
        BATCH_IDENTITY,
        DENSE_INVOCATION,
        &input_view,
        &weight_view,
        &result_gradient_view,
    )?;

    // When: another forward wrapper tries to append a record to the same cache.
    let observed = silu_forward(
        &input_view,
        invocation(
            &mut activation_cache,
            &generation_id,
            BATCH_IDENTITY,
            SILU_INVOCATION,
        ),
        PROFILE,
    );

    // Then: the phase violation is reported through the stable cache refusal.
    assert_eq!(observed.err(), Some(OperatorError::StaleOrMissingCache));
    Ok(())
}

pub(super) struct DenseCacheFixture {
    pub(super) activation_cache: ActivationCache,
    pub(super) generation_id: String,
    pub(super) input: Tensor<f32>,
    pub(super) weight: Tensor<f32>,
    pub(super) bias: Tensor<f32>,
    pub(super) result_gradient: Tensor<f32>,
}

pub(super) fn dense_cache_fixture(
    batch_identity: &str,
) -> Result<DenseCacheFixture, Box<dyn Error>> {
    let activation_cache = ActivationCache::new_for_test(batch_identity)?;
    let generation_id = activation_cache.parameter_generation_id().to_owned();
    let input = binary32(&[1.0, 2.0], &[1, 2])?;
    let weight = binary32(&[0.5, 0.25], &[1, 2])?;
    let bias = binary32(&[0.0], &[1])?;
    let result_gradient = binary32(&[1.0], &[1, 1])?;
    Ok(DenseCacheFixture {
        activation_cache,
        generation_id,
        input,
        weight,
        bias,
        result_gradient,
    })
}

#[test]
fn should_preserve_storage_binding_when_retained_tensor_moves_between_forward_and_backward()
-> Result<(), Box<dyn Error>> {
    // Given: dense forward records an input allocation before its Rust owner is moved.
    let DenseCacheFixture {
        mut activation_cache,
        generation_id,
        input,
        weight,
        bias,
        result_gradient,
    } = dense_cache_fixture(BATCH_IDENTITY)?;
    {
        let input_view = input.view()?;
        record_dense_cache(
            &mut activation_cache,
            &generation_id,
            BATCH_IDENTITY,
            DENSE_INVOCATION,
            &input_view,
            &weight.view()?,
            &bias.view()?,
        )?;
    }

    // When: ownership moves and backward borrows a new view over the same allocation.
    let moved_input = input;
    let observed = consume_dense_cache(
        &mut activation_cache,
        &generation_id,
        BATCH_IDENTITY,
        DENSE_INVOCATION,
        &moved_input.view()?,
        &weight.view()?,
        &result_gradient.view()?,
    );

    // Then: allocation identity survives the owner move and the matching entry is consumed.
    assert!(observed.is_ok());
    Ok(())
}

#[test]
fn should_validate_batch_identity_when_activation_cache_is_constructed() {
    // Given: an identifier containing a forbidden space.

    // When: the engine-owned activation cache validates its batch binding.
    let observed = ActivationCache::new_for_test("not a batch");

    // Then: construction refuses the invalid identity before retaining any state.
    assert_eq!(
        observed.err(),
        Some(ActivationCacheError::InvalidBatchIdentity)
    );
}

#[test]
fn should_authenticate_raw_gate_when_compound_swiglu_consumes_its_cache()
-> Result<(), Box<dyn Error>> {
    // Given: one forward call retains exact raw up/gate allocations, not the stored SiLU value.
    let mut activation_cache = ActivationCache::new_for_test(BATCH_IDENTITY)?;
    let generation_id = activation_cache.parameter_generation_id().to_owned();
    let up_projection = binary32(&[3.0], &[1, 1])?;
    let gate_projection = binary32(&[0.5], &[1, 1])?;
    let replacement_gate_projection = binary32(&[0.5], &[1, 1])?;
    let result_gradient = binary32(&[2.0], &[1, 1])?;
    swiglu_forward(
        &up_projection.view()?,
        &gate_projection.view()?,
        invocation(
            &mut activation_cache,
            &generation_id,
            BATCH_IDENTITY,
            SWIGLU_INVOCATION,
        ),
        PROFILE,
    )?;

    // When: an equal-valued foreign gate is rejected, then the original allocation is consumed.
    let rejected = swiglu_backward(
        &up_projection.view()?,
        &replacement_gate_projection.view()?,
        &result_gradient.view()?,
        invocation(
            &mut activation_cache,
            &generation_id,
            BATCH_IDENTITY,
            SWIGLU_INVOCATION,
        ),
        PROFILE,
    );
    let accepted = swiglu_backward(
        &up_projection.view()?,
        &gate_projection.view()?,
        &result_gradient.view()?,
        invocation(
            &mut activation_cache,
            &generation_id,
            BATCH_IDENTITY,
            SWIGLU_INVOCATION,
        ),
        PROFILE,
    );
    let repeated = swiglu_backward(
        &up_projection.view()?,
        &gate_projection.view()?,
        &result_gradient.view()?,
        invocation(
            &mut activation_cache,
            &generation_id,
            BATCH_IDENTITY,
            SWIGLU_INVOCATION,
        ),
        PROFILE,
    );

    // Then: rejection preserves the valid record, and successful reverse consumption is once-only.
    assert!(matches!(rejected, Err(OperatorError::StaleOrMissingCache)));
    assert!(accepted.is_ok());
    assert!(matches!(repeated, Err(OperatorError::StaleOrMissingCache)));
    Ok(())
}

#[test]
fn should_bind_engine_cache_to_consumer_owned_port_when_type_relationship_is_checked() {
    // Given: the kernels facade owns only its sealed semantic port declaration.
    fn require_consumer_owned_port<Cache: ActivationCachePort>() {}

    // When: the engine-owned concrete cache is checked at compile time.
    require_consumer_owned_port::<ActivationCache>();

    // Then: compilation proves engine implements kernels' port without a kernels-to-engine edge.
}
