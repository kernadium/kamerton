//! Exact bf16 declared-store encodings against the `half` crate's round-to-nearest-even.

use std::error::Error;

use cubecl::CubeElement;
use cubecl::cpu::CpuDevice;
use half::bf16;

use super::GraphStorageDataType;
use crate::{CubeClGraphError, CubeClGraphStage};

#[test]
fn should_match_round_to_nearest_even_when_binary32_values_are_stored_as_bfloat16()
-> Result<(), Box<dyn Error>> {
    // Given: ties with even and odd kept bits, near-ties, subnormals, signed zeros and extremes.
    let client = cubecl::Device::Cpu(CpuDevice).client();
    let storage = GraphStorageDataType::BFloat16;
    let values = boundary_values();

    // When: each value is stored once and widened back through the graph storage.
    let dimensions = [values.len()];
    let stage = CubeClGraphStage::RmsNormalized;
    let stored = storage.upload(&client, &dimensions, &values, stage)?;
    let encodings = bf16::from_bytes(&client.read_one(stored.handle.clone())?).to_vec();
    let widened = storage.read_as_binary32(&client, &stored, &dimensions, stage)?;

    // Then: every encoding is the RNE bf16 and widening reproduces it exactly.
    for ((value, encoding), wide) in values.iter().zip(&encodings).zip(&widened) {
        let expected = bf16::from_f32(*value);
        assert_eq!(
            encoding.to_bits(),
            expected.to_bits(),
            "{:#010x}",
            value.to_bits()
        );
        assert_eq!(wide.to_bits(), f32::from(expected).to_bits());
    }
    assert!(values.len() > 4_000);
    Ok(())
}

#[test]
fn should_refuse_as_nonfinite_when_a_binary32_value_rounds_past_the_largest_bfloat16()
-> Result<(), Box<dyn Error>> {
    // Given: a finite binary32 value at or above the largest bf16 plus one half unit.
    let client = cubecl::Device::Cpu(CpuDevice).client();
    let storage = GraphStorageDataType::BFloat16;
    let overflowing = f32::from_bits(0x7F7F_8000);

    // When: the value reaches a declared bf16 store.
    let observed = storage.upload(
        &client,
        &[2],
        &[1.0, overflowing],
        CubeClGraphStage::RmsNormalized,
    );

    // Then: the store refuses at the overflowing element rather than keeping an infinity.
    assert!(matches!(
        observed,
        Err(CubeClGraphError::NonFiniteMaterialized { index: 1, .. })
    ));
    Ok(())
}

/// Every discarded-half pattern around ties for a spread of exponents and both signs.
fn boundary_values() -> Vec<f32> {
    let exponents = [0_u32, 1, 2, 60, 100, 126, 127, 128, 150, 200, 253, 254];
    let kept = [0x0000_u32, 0x0001, 0x0040, 0x007E, 0x007F];
    let discarded = [
        0x0000_u32, 0x0001, 0x3FFF, 0x7FFF, 0x8000, 0x8001, 0xBFFF, 0xFFFE, 0xFFFF,
    ];
    let mut values = Vec::new();
    for sign in [0_u32, 0x8000_0000] {
        for exponent in exponents {
            for high in kept {
                for low in discarded {
                    let bits = sign | (exponent << 23) | (high << 16) | low;
                    let value = f32::from_bits(bits);
                    if bf16::from_f32(value).is_finite() {
                        values.push(value);
                    }
                }
            }
        }
    }
    let mut state = 0x2545_F491_u32;
    while values.len() < 4_096 {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        let value = f32::from_bits(state);
        if bf16::from_f32(value).is_finite() {
            values.push(value);
        }
    }
    values
}
