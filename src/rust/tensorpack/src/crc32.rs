//! Backend-free exact CRC-32/ISO-HDLC payload checksum.

const REFLECTED_POLYNOMIAL: u32 = 0xEDB8_8320;
const BIT_COUNT_PER_BYTE: usize = 8;

/// Computes the CRC-32/ISO-HDLC checksum of the exact input bytes.
#[must_use]
pub fn crc32_iso_hdlc(bytes: &[u8]) -> u32 {
    let mut remainder = u32::MAX;
    for &value in bytes {
        remainder ^= u32::from(value);
        for _ in 0..BIT_COUNT_PER_BYTE {
            let low_bit_mask = 0_u32.wrapping_sub(remainder & 1);
            remainder = (remainder >> 1) ^ (REFLECTED_POLYNOMIAL & low_bit_mask);
        }
    }
    !remainder
}

#[cfg(test)]
mod when_the_crc32_iso_hdlc_check_sequence_is_processed {
    use super::crc32_iso_hdlc;

    #[test]
    fn should_match_standard_checksum_when_ascii_123456789_is_processed() {
        // Given: the standard CRC-32/ISO-HDLC ASCII check sequence.
        let check_sequence = b"123456789";

        // When: the dependency-free checksum implementation processes it.
        let observed = crc32_iso_hdlc(check_sequence);

        // Then: the checksum matches the frozen TENSORPACK-001 value.
        assert_eq!(observed, 0xCBF4_3926);
    }
}

#[cfg(test)]
mod when_an_empty_payload_checksum_is_computed {
    use super::crc32_iso_hdlc;

    #[test]
    fn should_return_zero_when_payload_has_no_bytes() {
        // Given: an empty payload.

        // When: its CRC-32/ISO-HDLC checksum is computed.
        let observed = crc32_iso_hdlc(&[]);

        // Then: the initial and final XOR values cancel to zero.
        assert_eq!(observed, 0);
    }
}
