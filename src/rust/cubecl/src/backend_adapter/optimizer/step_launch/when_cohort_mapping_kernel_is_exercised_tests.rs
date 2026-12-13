//! Verifies the device kernel's cohort formula against CohortLayout and unknown-mode refusals.

use std::error::Error;

use kamerton_configuration::{
    ModelConfiguration, ModelConfigurationValues, OptimizerConfiguration, OptimizerVariant,
    ParameterShapePlan,
};
use kamerton_dtypes::{
    BlockwiseQ8MomentKind, decode_blockwise_q8_codebook_payload,
    reconstruct_blockwise_q8_codebook_payload,
};
use kamerton_host_optimizer::resident::CohortLayout;

use crate::optimizer::device_bindings::{COHORT_STRIDE_COLUMN, COHORT_STRIDE_ROW};

use super::*;

fn verify_model_kernel_cohorts(
    client: &Client,
    scalars: &StepScalars,
    output_bias: bool,
) -> Result<(), Box<dyn Error>> {
    let model = ModelConfiguration::new(ModelConfigurationValues {
        input_width: 3,
        model_width: 5,
        intermediate_width: 7,
        block_count: 2,
        output_width: 4,
        output_bias,
        rms_epsilon: 1e-5,
    })?;
    let plan = ParameterShapePlan::new(&model);
    let layout = CohortLayout::derive_from_model(&model)?;
    let cohort_count = usize::try_from(layout.cohort_count())?;
    let active = upload_unsigned8(client, &vec![1_u8; cohort_count]);
    let first_products_host: Vec<f32> = (0..cohort_count)
        .map(|cohort| (cohort as f32 + 1.0) / (cohort_count as f32 + 2.0))
        .collect();
    let first_products = upload_binary32(client, &first_products_host);
    let second_products = upload_binary32(client, &vec![0.0_f32; cohort_count]);

    for parameter_index in 0..plan.parameter_count() {
        let descriptor = plan.descriptor(parameter_index)?;
        let mapping = ParameterCohortMapping::for_parameter(layout, &descriptor)?;
        let count = usize::try_from(descriptor.shape().element_count())?;
        let zeros = upload_binary32(client, &vec![0.0_f32; count]);
        let ones = upload_binary32(client, &vec![1.0_f32; count]);
        let next_parameter = upload_binary32(client, &vec![0.0_f32; count]);
        let next_first = upload_binary32(client, &vec![0.0_f32; count]);
        let next_second = upload_binary32(client, &vec![0.0_f32; count]);
        let batch = StatusBatch::default();
        apply_binary32(
            client,
            &batch,
            ParameterTensors {
                parameter: &zeros,
                gradient: &ones,
                cohort_mapping: mapping,
                active_cohorts: &active,
                next_first_products: &first_products,
                next_second_products: &second_products,
                next_parameter: &next_parameter,
            },
            BinaryMomentTensors {
                current_first: &zeros,
                current_second: &zeros,
                next_first: &next_first,
                next_second: &next_second,
            },
            scalars,
            0,
            "kernel cohort formula check",
        )?;
        batch.finish(client)?;
        let bytes = client.read_one(next_parameter.handle)?;
        for (element, &updated) in f32::from_bytes(&bytes).iter().enumerate() {
            let expected_cohort =
                usize::try_from(layout.cohort_ordinal(&descriptor, element as u64)?)?;
            let first_product = first_products_host[expected_cohort];
            let expected_param = -0.5_f32 * ((1.0_f32 / (1.0_f32 - first_product)) / 2.0_f32);
            assert_eq!(
                updated.to_bits(),
                expected_param.to_bits(),
                "kernel cohort mismatch for {} element {element} (expected cohort {expected_cohort})",
                descriptor.canonical_name()
            );
        }
    }
    Ok(())
}

#[test]
fn should_match_cohort_layout_in_adamw32_kernel_across_every_role_and_element()
-> Result<(), Box<dyn Error>> {
    // Given: biased and biasless multi-block models and distinct per-cohort beta products.
    let client = cubecl::Device::Cpu(cubecl::cpu::CpuDevice).client();
    let optimizer =
        OptimizerConfiguration::new(OptimizerVariant::AdamW32, 0.5, 0.0, 0.0, 1.0, 0.0)?;
    let scalars = StepScalars::new(&optimizer);
    // When: shipping adamw32_step_kernel runs across every parameter role with its derived mapping.
    // Then: every element's device output matches the exact CohortLayout cohort ordinal.
    for output_bias in [true, false] {
        verify_model_kernel_cohorts(&client, &scalars, output_bias)?;
    }
    Ok(())
}

struct InvalidMappingProbeOutcome {
    step: Result<(), OptimizerStepError>,
    q8: Result<(), OptimizerStepError>,
}

fn run_invalid_mapping_probes(
    client: &Client,
    scalars: &StepScalars,
    codebooks: &CodebookTensors<TensorHandle>,
    mapping: ParameterCohortMapping,
) -> Result<InvalidMappingProbeOutcome, OptimizerStepError> {
    let zeros = upload_binary32(client, &[0.0_f32; 4]);
    let ones = upload_binary32(client, &[1.0_f32; 4]);
    let active = upload_unsigned8(client, &[1_u8]);
    let products = upload_binary32(client, &[0.5_f32]);
    let codes = upload_unsigned8(client, &[127_u8; 4]);
    let unsigned_codes = upload_unsigned8(client, &[0_u8; 4]);
    let scales = upload_binary32(client, &[0.0_f32]);
    let changed = upload_unsigned8(client, &[0_u8]);
    let next_p = upload_binary32(client, &[0.0_f32; 4]);
    let next_f = upload_binary32(client, &[0.0_f32; 4]);
    let next_s = upload_binary32(client, &[0.0_f32; 4]);

    let step_batch = StatusBatch::default();
    apply_binary32(
        client,
        &step_batch,
        ParameterTensors {
            parameter: &ones,
            gradient: &ones,
            cohort_mapping: mapping,
            active_cohorts: &active,
            next_first_products: &products,
            next_second_products: &products,
            next_parameter: &next_p,
        },
        BinaryMomentTensors {
            current_first: &zeros,
            current_second: &zeros,
            next_first: &next_f,
            next_second: &next_s,
        },
        scalars,
        0,
        "invalid stride step",
    )?;
    let step_result = step_batch.finish(client);

    let q8_batch = StatusBatch::default();
    let decoded_f = upload_binary32(client, &[0.0_f32; 4]);
    let decoded_s = upload_binary32(client, &[0.0_f32; 4]);
    let codec = Q8CodecLaunch {
        current_first_codes: &codes,
        current_first_scales: &scales,
        current_second_codes: &unsigned_codes,
        current_second_scales: &scales,
        cohort_mapping: mapping,
        cohorts: &active,
        decoded_first: &decoded_f,
        decoded_second: &decoded_s,
        next_first: &next_f,
        next_second: &next_s,
        next_first_codes: &codes,
        next_first_scales: &scales,
        next_second_codes: &unsigned_codes,
        next_second_scales: &scales,
        changed_blocks: &changed,
    };
    launch_q8_decode(client, &q8_batch, &codec, codebooks, "invalid stride q8")?;
    let q8_result = q8_batch.finish(client);
    Ok(InvalidMappingProbeOutcome {
        step: step_result,
        q8: q8_result,
    })
}

#[test]
fn should_refuse_unknown_stride_mode_and_zero_divisor_in_step_and_q8_kernels()
-> Result<(), Box<dyn Error>> {
    // Given: malformed ParameterCohortMapping values fed directly into step and Q8 decode kernels.
    let client = cubecl::Device::Cpu(cubecl::cpu::CpuDevice).client();
    let optimizer = OptimizerConfiguration::new(
        OptimizerVariant::HybridBlockwiseAdamW8Bit,
        0.01,
        0.9,
        0.95,
        1e-8,
        0.0,
    )?;
    let scalars = StepScalars::new(&optimizer);
    let codebooks = CodebookTensors {
        signed: upload_binary32(
            &client,
            &decode_blockwise_q8_codebook_payload(&reconstruct_blockwise_q8_codebook_payload(
                BlockwiseQ8MomentKind::First,
            )),
        ),
        unsigned: upload_binary32(
            &client,
            &decode_blockwise_q8_codebook_payload(&reconstruct_blockwise_q8_codebook_payload(
                BlockwiseQ8MomentKind::Second,
            )),
        ),
    };
    let invalid_mappings = [
        ParameterCohortMapping {
            base_cohort: 0,
            stride_mode: 3,
            stride_divisor: 1,
        },
        ParameterCohortMapping {
            base_cohort: 0,
            stride_mode: 99,
            stride_divisor: 4,
        },
        ParameterCohortMapping {
            base_cohort: 0,
            stride_mode: COHORT_STRIDE_ROW,
            stride_divisor: 0,
        },
        ParameterCohortMapping {
            base_cohort: 0,
            stride_mode: COHORT_STRIDE_COLUMN,
            stride_divisor: 0,
        },
    ];
    // When: both adamw32_step_kernel and q8_decode_kernel execute each malformed mapping.
    // Then: both kernels refuse every malformed mapping with InvalidNumericDomain.
    for mapping in invalid_mappings {
        let outcome = run_invalid_mapping_probes(&client, &scalars, &codebooks, mapping)?;
        assert_eq!(
            outcome.step,
            Err(OptimizerStepError::InvalidNumericDomain(
                "invalid stride step"
            ))
        );
        assert_eq!(
            outcome.q8,
            Err(OptimizerStepError::InvalidNumericDomain(
                "invalid stride q8"
            ))
        );
    }
    Ok(())
}
