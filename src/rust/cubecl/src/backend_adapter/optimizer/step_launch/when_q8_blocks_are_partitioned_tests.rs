//! Partial q8 blocks remain exact through the real partitioned launch adapters.

use super::*;
use kamerton_configuration::{OptimizerConfiguration, OptimizerVariant};
use kamerton_dtypes::{
    BlockwiseQ8MomentKind, decode_blockwise_q8_codebook_payload,
    reconstruct_blockwise_q8_codebook_payload,
};

#[test]
fn should_preserve_frozen_partial_q8_blocks_on_cpu() -> Result<(), Box<dyn std::error::Error>> {
    // Given: CPU client and partitioned Q8 blocks with tail.
    // When: launching partitioned Q8 optimizer step on CPU.
    // Then: frozen partial Q8 blocks are preserved.
    let client = cubecl::Device::Cpu(cubecl::cpu::CpuDevice).client();
    require_frozen_partial_blocks(&client)
}

#[cfg(feature = "hip")]
#[test]
fn should_preserve_frozen_partial_q8_blocks_on_hip() -> Result<(), Box<dyn std::error::Error>> {
    // Given: HIP client and partitioned Q8 blocks with tail.
    // When: launching partitioned Q8 optimizer step on HIP.
    // Then: frozen partial Q8 blocks are preserved.
    let client = cubecl::Device::Hip(cubecl::hip::AmdDevice::default()).client();
    require_frozen_partial_blocks(&client)
}

fn require_frozen_partial_blocks(client: &Client) -> Result<(), Box<dyn std::error::Error>> {
    // Given: seventeen blocks with a one-element tail, all frozen but fully validated.
    let count = 4097;
    let block_count = 17;
    let parameter = upload_binary32(client, &vec![1.0; count]);
    let gradient = upload_binary32(client, &vec![0.0; count]);
    let active = upload_unsigned8(client, &[0]);
    let products = upload_binary32(client, &[1.0]);
    let current_first_codes = upload_unsigned8(client, &vec![127; count]);
    let current_second_codes = upload_unsigned8(client, &vec![0; count]);
    let scales = upload_binary32(client, &vec![0.0; block_count]);
    let decoded_first = upload_binary32(client, &vec![-7.0; count]);
    let decoded_second = upload_binary32(client, &vec![-7.0; count]);
    let changed = upload_unsigned8(client, &vec![9; block_count]);
    let next_parameter = upload_binary32(client, &vec![-7.0; count]);
    let next_first = upload_binary32(client, &vec![-7.0; count]);
    let next_second = upload_binary32(client, &vec![-7.0; count]);
    let next_first_codes = upload_unsigned8(client, &vec![9; count]);
    let next_second_codes = upload_unsigned8(client, &vec![9; count]);
    let next_first_scales = upload_binary32(client, &vec![-7.0; block_count]);
    let next_second_scales = upload_binary32(client, &vec![-7.0; block_count]);
    let codebooks = CodebookTensors {
        signed: codebook(client, BlockwiseQ8MomentKind::First),
        unsigned: codebook(client, BlockwiseQ8MomentKind::Second),
    };
    let configuration = OptimizerConfiguration::new(
        OptimizerVariant::HybridBlockwiseAdamW8Bit,
        0.01,
        0.9,
        0.95,
        1e-8,
        0.0,
    )?;
    // When: the actual decode -> frozen update -> encode path executes with a partial block.
    let batch = StatusBatch::default();
    apply_q8(
        client,
        &batch,
        ParameterTensors {
            parameter: &parameter,
            gradient: &gradient,
            cohort_mapping: ParameterCohortMapping::constant(0),
            active_cohorts: &active,
            next_first_products: &products,
            next_second_products: &products,
            next_parameter: &next_parameter,
        },
        Q8MomentTensors {
            current_first_codes: &current_first_codes,
            current_first_scales: &scales,
            current_second_codes: &current_second_codes,
            current_second_scales: &scales,
            next_first_codes: &next_first_codes,
            next_first_scales: &next_first_scales,
            next_second_codes: &next_second_codes,
            next_second_scales: &next_second_scales,
            decoded_first: &decoded_first,
            decoded_second: &decoded_second,
            next_first: &next_first,
            next_second: &next_second,
            changed_blocks: &changed,
        },
        &codebooks,
        &StepScalars::new(&configuration),
        0,
    )?;
    batch.finish(client)?;
    // Then: every block/tail byte is the original canonical frozen representation.
    require_frozen_q8_outputs(
        client,
        [next_first_codes, next_second_codes],
        [next_first_scales, next_second_scales],
        changed,
        next_parameter,
        [current_first_codes, current_second_codes],
    )
}

fn require_frozen_q8_outputs(
    client: &Client,
    next_codes: [TensorHandle; 2],
    next_scales: [TensorHandle; 2],
    changed: TensorHandle,
    next_parameter: TensorHandle,
    current_codes: [TensorHandle; 2],
) -> Result<(), Box<dyn std::error::Error>> {
    let count = next_codes[0].shape()[0];
    let block_count = next_scales[0].shape()[0];
    // First/second moment roles stay explicit, including original-source immutability.
    for codes in [next_codes, current_codes] {
        assert_eq!(
            u8::from_bytes(&client.read_one(codes[0].handle.clone())?),
            vec![127; count]
        );
        assert_eq!(
            u8::from_bytes(&client.read_one(codes[1].handle.clone())?),
            vec![0; count]
        );
    }
    assert_eq!(
        u8::from_bytes(&client.read_one(changed.handle)?),
        vec![0; block_count]
    );
    for tensor in next_scales {
        let bytes = client.read_one(tensor.handle)?;
        assert_eq!(
            u8::from_bytes(&bytes),
            vec![0; block_count * size_of::<f32>()]
        );
    }
    assert_eq!(
        f32::from_bytes(&client.read_one(next_parameter.handle)?),
        vec![1.0; count]
    );
    Ok(())
}

pub(super) fn codebook(client: &Client, kind: BlockwiseQ8MomentKind) -> TensorHandle {
    let payload = reconstruct_blockwise_q8_codebook_payload(kind);
    upload_binary32(client, &decode_blockwise_q8_codebook_payload(&payload))
}
