//! Exact q8 codec tests through CubeCL's physical HIP launch adapters.

use std::error::Error;

use kamerton_dtypes::{BLOCKWISE_Q8_BLOCK_SIZE, BlockwiseQ8MomentKind};
use kamerton_host_optimizer::q8_test_cases::{Q8HardCase, load_hard_cases};

use super::when_q8_blocks_are_partitioned_tests::codebook;
use super::{
    Client, CodebookTensors, CubeElement, ParameterCohortMapping, Q8CodecLaunch, StatusBatch,
    TensorHandle, launch_q8_decode, launch_q8_encode, upload_binary32, upload_unsigned8,
};

#[test]
fn should_match_stored_codes_and_scale_when_hip_encodes_hard_cases() -> Result<(), Box<dyn Error>> {
    // Given: a physical HIP client and the shared logical blocks to encode.
    let client = hip_client();
    let launch = CodecBuffers::new(&client);
    let cases = load_hard_cases()?;
    for pair in moment_pairs(cases.iter().filter(|case| case.input.is_some())) {
        let moments = pair.map(|case| MomentBuffers::new(&client, case));
        // When: the resident optimizer's actual encode adapter runs on the device.
        launch_q8_encode(
            &client,
            &launch.binding(&moments),
            &launch.codebooks,
            "hard-case encode",
        )?;
        // Then: both encoded blocks match the stored bytes and FP32 scale words.
        for (case, buffers) in pair.into_iter().zip(moments) {
            let codes = client.read_one(buffers.encoded_codes.handle)?;
            let scales = client.read_one(buffers.encoded_scale.handle)?;
            case.assert_encoded(u8::from_bytes(&codes), f32::from_bytes(&scales));
        }
    }
    Ok(())
}

#[test]
fn should_match_stored_words_when_hip_decodes_hard_cases() -> Result<(), Box<dyn Error>> {
    // Given: a physical HIP client and the shared stored codes and scales.
    let client = hip_client();
    let launch = CodecBuffers::new(&client);
    let cases = load_hard_cases()?;
    for pair in moment_pairs(cases.iter()) {
        let moments = pair.map(|case| MomentBuffers::new(&client, case));
        let batch = StatusBatch::default();
        // When: the resident optimizer's actual decode adapter runs on the device.
        launch_q8_decode(
            &client,
            &batch,
            &launch.binding(&moments),
            &launch.codebooks,
            "hard-case decode",
        )?;
        batch.finish(&client)?;
        // Then: both reconstructed blocks match the stored decoded words.
        for (case, buffers) in pair.into_iter().zip(moments) {
            let values = client.read_one(buffers.decoded.handle)?;
            case.assert_decoded(f32::from_bytes(&values));
        }
    }
    Ok(())
}

fn hip_client() -> Client {
    cubecl::Device::Hip(cubecl::hip::AmdDevice::default()).client()
}

// The reader validates equal encode/decode counts for the two moment kinds before pairing.
fn moment_pairs<'case>(
    cases: impl Iterator<Item = &'case Q8HardCase> + Clone,
) -> impl Iterator<Item = [&'case Q8HardCase; 2]> {
    cases
        .clone()
        .filter(|case| case.kind == BlockwiseQ8MomentKind::First)
        .zip(cases.filter(|case| case.kind == BlockwiseQ8MomentKind::Second))
        .map(|(first, second)| [first, second])
}

struct MomentBuffers {
    codes: TensorHandle,
    scale: TensorHandle,
    values: TensorHandle,
    decoded: TensorHandle,
    encoded_codes: TensorHandle,
    encoded_scale: TensorHandle,
}

impl MomentBuffers {
    fn new(client: &Client, case: &Q8HardCase) -> Self {
        Self {
            codes: upload_unsigned8(client, &case.codes),
            scale: upload_binary32(client, &[case.scale]),
            values: upload_binary32(
                client,
                case.input
                    .as_deref()
                    .unwrap_or(&[0.0; BLOCKWISE_Q8_BLOCK_SIZE]),
            ),
            decoded: upload_binary32(client, &[f32::NAN; BLOCKWISE_Q8_BLOCK_SIZE]),
            encoded_codes: upload_unsigned8(
                client,
                &[case.kind.zero_code(); BLOCKWISE_Q8_BLOCK_SIZE],
            ),
            encoded_scale: upload_binary32(client, &[0.0]),
        }
    }
}

struct CodecBuffers {
    codebooks: CodebookTensors<TensorHandle>,
    active_cohort: TensorHandle,
    changed_block: TensorHandle,
}

impl CodecBuffers {
    fn new(client: &Client) -> Self {
        Self {
            codebooks: CodebookTensors {
                signed: codebook(client, BlockwiseQ8MomentKind::First),
                unsigned: codebook(client, BlockwiseQ8MomentKind::Second),
            },
            active_cohort: upload_unsigned8(client, &[1]),
            changed_block: upload_unsigned8(client, &[1]),
        }
    }

    fn binding<'block>(
        &'block self,
        [first, second]: &'block [MomentBuffers; 2],
    ) -> Q8CodecLaunch<'block> {
        Q8CodecLaunch {
            current_first_codes: &first.codes,
            current_first_scales: &first.scale,
            current_second_codes: &second.codes,
            current_second_scales: &second.scale,
            cohort_mapping: ParameterCohortMapping::constant(0),
            cohorts: &self.active_cohort,
            decoded_first: &first.decoded,
            decoded_second: &second.decoded,
            next_first: &first.values,
            next_second: &second.values,
            next_first_codes: &first.encoded_codes,
            next_first_scales: &first.encoded_scale,
            next_second_codes: &second.encoded_codes,
            next_second_scales: &second.encoded_scale,
            changed_blocks: &self.changed_block,
        }
    }
}
