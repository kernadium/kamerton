//! Exact PRNG-001 Philox4x32-10 value functions.

const MULTIPLIER_ZERO: u32 = 0xD251_1F53;
const MULTIPLIER_ONE: u32 = 0xCD9E_8D57;
const KEY_INCREMENT_ZERO: u32 = 0x9E37_79B9;
const KEY_INCREMENT_ONE: u32 = 0xBB67_AE85;
const ROUND_COUNT: usize = 10;
const WORD_BIT_COUNT: u32 = 32;

/// Reads a whole Philox block at already-admitted coordinates, with no stream policy.
#[must_use]
pub fn words_at_coordinates(stream_id: u64, seed: u64, block_counter: u64) -> [u32; 4] {
    let [counter_low, counter_high] = halves(block_counter);
    let [stream_low, stream_high] = halves(stream_id);
    philox4x32_10(
        [counter_low, counter_high, stream_low, stream_high],
        halves(seed),
    )
}

fn halves(value: u64) -> [u32; 2] {
    let bytes = value.to_le_bytes();
    [
        u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]),
        u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]),
    ]
}

/// Applies the exact ten-round Philox4x32 permutation fixed by PRNG-001.
#[must_use]
pub fn philox4x32_10(mut counter: [u32; 4], mut key: [u32; 2]) -> [u32; 4] {
    for round_number in 0..ROUND_COUNT {
        let (product_zero_high, product_zero_low) = multiply_high_low(MULTIPLIER_ZERO, counter[0]);
        let (product_one_high, product_one_low) = multiply_high_low(MULTIPLIER_ONE, counter[2]);
        counter = [
            product_one_high ^ counter[1] ^ key[0],
            product_one_low,
            product_zero_high ^ counter[3] ^ key[1],
            product_zero_low,
        ];
        if round_number + 1 < ROUND_COUNT {
            key[0] = key[0].wrapping_add(KEY_INCREMENT_ZERO);
            key[1] = key[1].wrapping_add(KEY_INCREMENT_ONE);
        }
    }
    counter
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "PRNG-001 requires the explicit high and modulo-2^32 low product halves"
)]
fn multiply_high_low(left: u32, right: u32) -> (u32, u32) {
    let product = u64::from(left) * u64::from(right);
    ((product >> WORD_BIT_COUNT) as u32, product as u32)
}
