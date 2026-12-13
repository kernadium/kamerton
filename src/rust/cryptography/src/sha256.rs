//! Streaming FIPS 180-4 SHA-256 with exact lowercase hexadecimal rendering.

const INITIAL_STATE: [u32; 8] = [
    0x6a09_e667,
    0xbb67_ae85,
    0x3c6e_f372,
    0xa54f_f53a,
    0x510e_527f,
    0x9b05_688c,
    0x1f83_d9ab,
    0x5be0_cd19,
];

const ROUND_CONSTANTS: [u32; 64] = [
    0x428a_2f98,
    0x7137_4491,
    0xb5c0_fbcf,
    0xe9b5_dba5,
    0x3956_c25b,
    0x59f1_11f1,
    0x923f_82a4,
    0xab1c_5ed5,
    0xd807_aa98,
    0x1283_5b01,
    0x2431_85be,
    0x550c_7dc3,
    0x72be_5d74,
    0x80de_b1fe,
    0x9bdc_06a7,
    0xc19b_f174,
    0xe49b_69c1,
    0xefbe_4786,
    0x0fc1_9dc6,
    0x240c_a1cc,
    0x2de9_2c6f,
    0x4a74_84aa,
    0x5cb0_a9dc,
    0x76f9_88da,
    0x983e_5152,
    0xa831_c66d,
    0xb003_27c8,
    0xbf59_7fc7,
    0xc6e0_0bf3,
    0xd5a7_9147,
    0x06ca_6351,
    0x1429_2967,
    0x27b7_0a85,
    0x2e1b_2138,
    0x4d2c_6dfc,
    0x5338_0d13,
    0x650a_7354,
    0x766a_0abb,
    0x81c2_c92e,
    0x9272_2c85,
    0xa2bf_e8a1,
    0xa81a_664b,
    0xc24b_8b70,
    0xc76c_51a3,
    0xd192_e819,
    0xd699_0624,
    0xf40e_3585,
    0x106a_a070,
    0x19a4_c116,
    0x1e37_6c08,
    0x2748_774c,
    0x34b0_bcb5,
    0x391c_0cb3,
    0x4ed8_aa4a,
    0x5b9c_ca4f,
    0x682e_6ff3,
    0x748f_82ee,
    0x78a5_636f,
    0x84c8_7814,
    0x8cc7_0208,
    0x90be_fffa,
    0xa450_6ceb,
    0xbef9_a3f7,
    0xc671_78f2,
];

/// Incremental SHA-256 state whose final digest binds the exact ordered input bytes.
#[derive(Clone, Debug)]
pub struct Sha256 {
    state: [u32; 8],
    tail: [u8; 64],
    tail_length: usize,
    byte_count: u64,
}

impl Sha256 {
    /// Constructs one empty SHA-256 message state.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            state: INITIAL_STATE,
            tail: [0; 64],
            tail_length: 0,
            byte_count: 0,
        }
    }

    /// Appends the exact bytes to this message in order.
    pub fn update(&mut self, mut bytes: &[u8]) {
        self.byte_count = self.byte_count.wrapping_add(bytes.len() as u64);
        if self.tail_length != 0 {
            let copied = (64 - self.tail_length).min(bytes.len());
            self.tail[self.tail_length..self.tail_length + copied]
                .copy_from_slice(&bytes[..copied]);
            self.tail_length += copied;
            bytes = &bytes[copied..];
            if self.tail_length < 64 {
                return;
            }
            compress(&mut self.state, &self.tail);
            self.tail_length = 0;
        }

        let (blocks, remainder) = bytes.as_chunks::<64>();
        for block in blocks {
            compress(&mut self.state, block);
        }
        self.tail[..remainder.len()].copy_from_slice(remainder);
        self.tail_length = remainder.len();
    }

    /// Finalizes the message and returns its exact 32-byte digest.
    #[must_use]
    pub fn finalize(mut self) -> [u8; 32] {
        let mut padding = [0_u8; 128];
        padding[..self.tail_length].copy_from_slice(&self.tail[..self.tail_length]);
        padding[self.tail_length] = 0x80;
        let padded_length = if self.tail_length < 56 { 64 } else { 128 };
        let bit_count = self.byte_count.wrapping_mul(8);
        padding[padded_length - 8..padded_length].copy_from_slice(&bit_count.to_be_bytes());
        for block in padding[..padded_length].as_chunks::<64>().0 {
            compress(&mut self.state, block);
        }

        let mut digest = [0_u8; 32];
        for (output, word) in digest.as_chunks_mut::<4>().0.iter_mut().zip(self.state) {
            output.copy_from_slice(&word.to_be_bytes());
        }
        digest
    }

    /// Finalizes the message and returns its exact lowercase hexadecimal digest.
    #[must_use]
    pub fn finalize_hex(self) -> String {
        lowercase_hex(self.finalize())
    }
}

impl Default for Sha256 {
    fn default() -> Self {
        Self::new()
    }
}

/// Computes the exact SHA-256 digest of one complete byte slice.
#[must_use]
pub fn sha256(bytes: &[u8]) -> [u8; 32] {
    let mut digest = Sha256::new();
    digest.update(bytes);
    digest.finalize()
}

/// Computes the exact lowercase hexadecimal SHA-256 identity of one byte slice.
#[must_use]
pub fn sha256_hex(bytes: &[u8]) -> String {
    lowercase_hex(sha256(bytes))
}

fn compress(state: &mut [u32; 8], block: &[u8; 64]) {
    let mut schedule = [0_u32; 64];
    for (word, bytes) in schedule[..16].iter_mut().zip(block.as_chunks::<4>().0) {
        *word = u32::from_be_bytes(*bytes);
    }
    for index in 16..64 {
        let lower = schedule[index - 15].rotate_right(7)
            ^ schedule[index - 15].rotate_right(18)
            ^ (schedule[index - 15] >> 3);
        let upper = schedule[index - 2].rotate_right(17)
            ^ schedule[index - 2].rotate_right(19)
            ^ (schedule[index - 2] >> 10);
        schedule[index] = schedule[index - 16]
            .wrapping_add(lower)
            .wrapping_add(schedule[index - 7])
            .wrapping_add(upper);
    }

    let mut working = *state;
    for (constant, word) in ROUND_CONSTANTS.into_iter().zip(schedule) {
        round(&mut working, constant, word);
    }
    for (destination, value) in state.iter_mut().zip(working) {
        *destination = destination.wrapping_add(value);
    }
}

fn round(working: &mut [u32; 8], constant: u32, word: u32) {
    let choice = (working[4] & working[5]) ^ (!working[4] & working[6]);
    let upper =
        working[4].rotate_right(6) ^ working[4].rotate_right(11) ^ working[4].rotate_right(25);
    let temporary_one = working[7]
        .wrapping_add(upper)
        .wrapping_add(choice)
        .wrapping_add(constant)
        .wrapping_add(word);
    let majority =
        (working[0] & working[1]) ^ (working[0] & working[2]) ^ (working[1] & working[2]);
    let lower =
        working[0].rotate_right(2) ^ working[0].rotate_right(13) ^ working[0].rotate_right(22);
    let temporary_two = lower.wrapping_add(majority);
    working.copy_within(0..7, 1);
    working[4] = working[4].wrapping_add(temporary_one);
    working[0] = temporary_one.wrapping_add(temporary_two);
}

fn lowercase_hex(digest: [u8; 32]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut output = String::with_capacity(64);
    for byte in digest {
        output.push(char::from(HEX[usize::from(byte >> 4)]));
        output.push(char::from(HEX[usize::from(byte & 0x0f)]));
    }
    output
}

#[cfg(test)]
mod when_sha256_is_evaluated {
    use super::{Sha256, sha256_hex};

    #[test]
    fn should_match_fips_digest_when_complete_message_is_supplied() {
        // Given: named FIPS 180-4 complete-message known-answer vectors.
        let cases = [
            (
                "empty message",
                b"".as_slice(),
                "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
            ),
            (
                "short message",
                b"abc".as_slice(),
                "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
            ),
        ];

        for (name, message, expected_digest) in cases {
            // When: the complete message is hashed.
            let observed = sha256_hex(message);

            // Then: its exact published lowercase digest is returned.
            assert_eq!(observed, expected_digest, "known-answer case: {name}");
        }
    }

    #[test]
    fn should_match_fips_digest_when_multiblock_message_is_fragmented() {
        // Given: the FIPS 180-4 448-bit vector split across hostile update boundaries.
        let mut digest = Sha256::new();

        // When: fragments cross the final-block padding boundary in exact order.
        digest.update(b"abcdbcdecdefdefg");
        digest.update(b"efghfghighijhijkijkljklmklmnlmnomnopnopq");
        let observed = digest.finalize_hex();

        // Then: streaming produces the exact published multi-block digest.
        assert_eq!(
            observed,
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
    }
}
