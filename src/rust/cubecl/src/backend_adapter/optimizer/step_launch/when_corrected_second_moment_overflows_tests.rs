//! Production launch status refuses a finite-state infinite corrected denominator.

use super::*;
use crate::backend_adapter::optimizer::reset_launch;
use crate::optimizer::OptimizerResetError;
use crate::optimizer::device_bindings::{
    ResetAgeTensors, ResetBinaryMomentTensors, ResetParameterTensors,
};
use kamerton_configuration::{OptimizerConfiguration, OptimizerVariant};

#[test]
fn should_refuse_corrected_second_overflow_on_cpu() -> Result<(), Box<dyn std::error::Error>> {
    // Given: the host test-double client with finite age-one optimizer state.
    let device = cubecl::Device::Cpu(cubecl::cpu::CpuDevice);
    // When: the real typed launch and status adapter execute the overflow fixture.
    for active in [true, false] {
        assert_corrected_second_refusal_on(&device.client(), active)?;
    }
    // Then: the shared control requires the exact nonfinite taxonomy and no output publication.
    Ok(())
}

#[cfg(feature = "hip")]
#[test]
fn should_refuse_corrected_second_overflow_on_hip() -> Result<(), Box<dyn std::error::Error>> {
    // Given: the actual HIP client and the same finite stored moment.
    let device = cubecl::Device::Hip(cubecl::hip::AmdDevice::default());
    // When: the actual GPU program and production completion adapter execute.
    for active in [true, false] {
        assert_corrected_second_refusal_on(&device.client(), active)?;
    }
    // Then: removing the corrected-second guard makes this control accept a silent zero update.
    Ok(())
}

struct SingleCohortStepFixtures<'tensors> {
    parameter: &'tensors TensorHandle,
    gradient: &'tensors TensorHandle,
    active: &'tensors TensorHandle,
    first_products: &'tensors TensorHandle,
    second_products: &'tensors TensorHandle,
    next_parameter: &'tensors TensorHandle,
    moments: BinaryMomentTensors<'tensors, TensorHandle>,
    scalars: &'tensors StepScalars,
    label: &'static str,
}

fn run_single_cohort_binary32_step(
    client: &Client,
    fixtures: SingleCohortStepFixtures<'_>,
) -> Result<(), OptimizerStepError> {
    let batch = StatusBatch::default();
    apply_binary32(
        client,
        &batch,
        ParameterTensors {
            parameter: fixtures.parameter,
            gradient: fixtures.gradient,
            cohort_mapping: ParameterCohortMapping::constant(0),
            active_cohorts: fixtures.active,
            next_first_products: fixtures.first_products,
            next_second_products: fixtures.second_products,
            next_parameter: fixtures.next_parameter,
        },
        fixtures.moments,
        fixtures.scalars,
        0,
        fixtures.label,
    )
    .and_then(|()| batch.finish(client))
}

fn assert_corrected_second_refusal_on(
    client: &Client,
    is_active: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    let configuration =
        OptimizerConfiguration::new(OptimizerVariant::AdamW32, 0.01, 0.9, 0.95, 1e-8, 0.0)?;
    let scalars = StepScalars::new(&configuration);
    let parameter = upload_binary32(client, &[1.0]);
    let gradient = upload_binary32(client, &[1.0]);
    let first = upload_binary32(client, &[1e30]);
    let second = upload_binary32(client, &[f32::MAX]);
    let active = upload_unsigned8(client, &[u8::from(is_active)]);
    let first_products = upload_binary32(client, &[scalars.beta_one]);
    let second_products = upload_binary32(client, &[scalars.beta_two]);
    let next_parameter = upload_binary32(client, &[-7.0]);
    let next_first = upload_binary32(client, &[-7.0]);
    let next_second = upload_binary32(client, &[-7.0]);
    // Given: the next buffers are private sentinels, not live state or a numerical oracle.
    // When: the shared AdamW32 production path computes a nonfinite corrected second moment.
    let result = run_single_cohort_binary32_step(
        client,
        SingleCohortStepFixtures {
            parameter: &parameter,
            gradient: &gradient,
            active: &active,
            first_products: &first_products,
            second_products: &second_products,
            next_parameter: &next_parameter,
            moments: BinaryMomentTensors {
                current_first: &first,
                current_second: &second,
                next_first: &next_first,
                next_second: &next_second,
            },
            scalars: &scalars,
            label: "corrected second overflow control",
        },
    );
    // Then: the public failure class is exact and no numerical candidate was written.
    if is_active {
        assert!(
            matches!(
                result,
                Err(OptimizerStepError::NonFinite(
                    "corrected second overflow control"
                ))
            ),
            "receipt={result:?}; candidate parameter={:?}",
            f32::from_bytes(&client.read_one(next_parameter.handle.clone())?)
        );
    } else {
        assert!(
            result.is_ok(),
            "frozen finite state must remain admissible: {result:?}"
        );
    }
    for (output, expected) in [
        (next_parameter, 1.0),
        (next_first, 1e30),
        (next_second, f32::MAX),
    ] {
        let bytes = client.read_one(output.handle)?;
        assert_eq!(
            f32::from_bytes(&bytes),
            &[if is_active { -7.0 } else { expected }]
        );
    }
    Ok(())
}

#[test]
fn should_keep_ordered_step_failures_on_cpu() -> Result<(), Box<dyn std::error::Error>> {
    // Given: CPU device client for optimizer step launch.
    // When: evaluating ordered parameter failures and age overflow.
    // Then: step failure ordering is strictly preserved.
    let client = cubecl::Device::Cpu(cubecl::cpu::CpuDevice).client();
    require_ordered_parameter_failures(&client)?;
    require_age_overflow_priority(&client)
}

#[cfg(feature = "hip")]
#[test]
fn should_keep_ordered_step_failures_on_hip() -> Result<(), Box<dyn std::error::Error>> {
    // Given: HIP device client for optimizer step launch.
    // When: evaluating ordered parameter failures and age overflow.
    // Then: step failure ordering is strictly preserved.
    let client = cubecl::Device::Hip(cubecl::hip::AmdDevice::default()).client();
    require_ordered_parameter_failures(&client)?;
    require_age_overflow_priority(&client)
}

fn require_ordered_parameter_failures(client: &Client) -> Result<(), Box<dyn std::error::Error>> {
    let configuration =
        OptimizerConfiguration::new(OptimizerVariant::AdamW32, 0.01, 0.9, 0.95, 1e-8, 0.0)?;
    let scalars = StepScalars::new(&configuration);
    // Given: failures separated by a status-summary boundary, with reversed code ranking.
    for first_failure_is_domain in [true, false] {
        let parameter = upload_binary32(client, &[1.0; 257]);
        let gradient = upload_binary32(client, &[0.0; 257]);
        let first = upload_binary32(client, &[0.0; 257]);
        let mut second_values = [0.0; 257];
        second_values[0] = if first_failure_is_domain {
            -1.0
        } else {
            f32::NAN
        };
        second_values[256] = if first_failure_is_domain {
            f32::NAN
        } else {
            -1.0
        };
        let second = upload_binary32(client, &second_values);
        let active = upload_unsigned8(client, &[1]);
        let first_products = upload_binary32(client, &[scalars.beta_one]);
        let second_products = upload_binary32(client, &[scalars.beta_two]);
        let next_parameter = upload_binary32(client, &[-7.0; 257]);
        let next_first = upload_binary32(client, &[-7.0; 257]);
        let next_second = upload_binary32(client, &[-7.0; 257]);
        let source_before = client.read_one(second.handle.clone())?;
        // When: the actual production launch and ordered summaries execute independently.
        let result = run_single_cohort_binary32_step(
            client,
            SingleCohortStepFixtures {
                parameter: &parameter,
                gradient: &gradient,
                active: &active,
                first_products: &first_products,
                second_products: &second_products,
                next_parameter: &next_parameter,
                moments: BinaryMomentTensors {
                    current_first: &first,
                    current_second: &second,
                    next_first: &next_first,
                    next_second: &next_second,
                },
                scalars: &scalars,
                label: "ordered parameter control",
            },
        );
        // Then: logical element0 wins, not status numeric rank or device scheduling.
        let expected = if first_failure_is_domain {
            OptimizerStepError::InvalidNumericDomain("ordered parameter control")
        } else {
            OptimizerStepError::NonFinite("ordered parameter control")
        };
        assert_eq!(result, Err(expected));
        require_reset_parameter_failure(
            client,
            &parameter,
            &first,
            &second,
            first_failure_is_domain,
        );
        assert_eq!(client.read_one(second.handle)?, source_before);
        assert_eq!(
            f32::from_bytes(&client.read_one(parameter.handle)?),
            &[1.0; 257]
        );
    }
    Ok(())
}

fn require_reset_parameter_failure(
    client: &Client,
    parameter: &TensorHandle,
    first: &TensorHandle,
    second: &TensorHandle,
    first_failure_is_domain: bool,
) {
    // Reset shares partition ordering, not step arithmetic or a failed step's candidates.
    let replacement_mask = upload_unsigned8(client, &[0; 257]);
    let replacements = upload_binary32(client, &[0.0; 257]);
    let next_parameter = upload_binary32(client, &[-7.0; 257]);
    let next_first = upload_binary32(client, &[-7.0; 257]);
    let next_second = upload_binary32(client, &[-7.0; 257]);
    let batch = StatusBatch::default();
    let reset = reset_launch::reset_binary32(
        client,
        &batch,
        ResetParameterTensors {
            current_parameter: parameter,
            replacement_mask: &replacement_mask,
            replacement_values: &replacements,
            next_parameter: &next_parameter,
        },
        ResetBinaryMomentTensors {
            current_first: first,
            current_second: second,
            next_first: &next_first,
            next_second: &next_second,
        },
    )
    .and_then(|()| batch.finish(client).map_err(OptimizerResetError::from));
    let expected = if first_failure_is_domain {
        OptimizerStepError::InvalidNumericDomain("optimizer reset parameter and moments")
    } else {
        OptimizerStepError::NonFinite("optimizer reset parameter and moments")
    };
    assert_eq!(reset, Err(OptimizerResetError::Transition(expected)));
}

fn require_age_overflow_priority(client: &Client) -> Result<(), Box<dyn std::error::Error>> {
    let configuration =
        OptimizerConfiguration::new(OptimizerVariant::AdamW32, 0.01, 0.9, 0.95, 1e-8, 0.0)?;
    let scalars = StepScalars::new(&configuration);
    // Given: the final cohort is invalid while the root count may already be exhausted.
    for count in [0, u64::MAX] {
        let mut first_values = [1.0; 257];
        first_values[256] = -1.0;
        let first = upload_binary32(client, &first_values);
        let second = upload_binary32(client, &[1.0; 257]);
        let current_count = upload_unsigned64(client, &[count]);
        let active = upload_unsigned8(client, &[1; 257]);
        let next_first = upload_binary32(client, &[-7.0; 257]);
        let next_second = upload_binary32(client, &[-7.0; 257]);
        let next_count = upload_unsigned64(client, &[9]);
        // When: the production age adapter partitions cohorts, including its partial tail.
        let step_batch = StatusBatch::default();
        let result = advance_ages(
            client,
            &step_batch,
            AgeTensors {
                current_first: &first,
                current_second: &second,
                current_update_count: &current_count,
                active_cohorts: &active,
                next_first: &next_first,
                next_second: &next_second,
                next_update_count: &next_count,
            },
            &scalars,
        )
        .and_then(|()| step_batch.finish(client));
        // Then: count overflow outranks any cohort failure, and live inputs stay unchanged.
        let expected = if count == u64::MAX {
            OptimizerStepError::UpdateCountExhausted
        } else {
            OptimizerStepError::InvalidNumericDomain("cohort-age transition")
        };
        assert_eq!(result, Err(expected));
        let reset_batch = StatusBatch::default();
        let reset = reset_launch::reset_ages(
            client,
            &reset_batch,
            ResetAgeTensors {
                current_first: &first,
                current_second: &second,
                current_update_count: &current_count,
                selected_cohorts: &active,
                next_first: &next_first,
                next_second: &next_second,
                next_update_count: &next_count,
            },
        )
        .and_then(|()| {
            reset_batch
                .finish(client)
                .map_err(OptimizerResetError::from)
        });
        assert_eq!(
            reset,
            Err(OptimizerResetError::Transition(
                OptimizerStepError::InvalidNumericDomain("optimizer reset cohort ages")
            ))
        );
        assert_eq!(
            u64::from_bytes(&client.read_one(current_count.handle)?),
            &[count]
        );
        assert_eq!(
            f32::from_bytes(&client.read_one(first.handle)?),
            &first_values
        );
    }
    Ok(())
}
