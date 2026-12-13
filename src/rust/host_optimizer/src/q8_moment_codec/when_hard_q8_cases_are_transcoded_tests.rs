//! Exact host codec tests over the shared hard-case fixture.

use std::error::Error;

use kamerton_dtypes::{BLOCKWISE_Q8_BLOCK_SIZE, BlockwiseQ8MomentKind};

use crate::q8_test_cases::load_hard_cases;
use crate::{OptimizerMomentKind, decode_q8_moment_block, encode_q8_moment_block};

#[test]
fn should_match_stored_codes_and_scale_when_host_encodes_hard_cases() -> Result<(), Box<dyn Error>>
{
    // Given: the shared hard cases with their exact encoded bytes and scale.
    let cases = load_hard_cases()?;
    for case in cases {
        if let Some(input) = &case.input {
            let mut codes = [0; BLOCKWISE_Q8_BLOCK_SIZE];
            // When: the host optimizer encodes this logical moment block.
            let scale = encode_q8_moment_block(host_kind(case.kind), input, &mut codes)?;
            // Then: every code and the scale word match the stored result.
            case.assert_encoded(&codes, &[scale]);
        }
    }
    Ok(())
}

#[test]
fn should_match_stored_words_when_host_decodes_hard_cases() -> Result<(), Box<dyn Error>> {
    // Given: the stored codes, scale, and decoded words of every hard case.
    let cases = load_hard_cases()?;
    for case in cases {
        let mut decoded = [0.0; BLOCKWISE_Q8_BLOCK_SIZE];
        // When: the host optimizer decodes the stored block.
        decode_q8_moment_block(host_kind(case.kind), &case.codes, case.scale, &mut decoded)?;
        // Then: every decoded word matches, including subnormal results.
        case.assert_decoded(&decoded);
    }
    Ok(())
}

fn host_kind(kind: BlockwiseQ8MomentKind) -> OptimizerMomentKind {
    match kind {
        BlockwiseQ8MomentKind::First => OptimizerMomentKind::First,
        BlockwiseQ8MomentKind::Second => OptimizerMomentKind::Second,
    }
}
