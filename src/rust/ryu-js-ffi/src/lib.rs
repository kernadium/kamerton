//! One-function C ABI for the pinned `ryu-js` binary64 formatter.
//!
//! This narrow bridge is selected for the Mojo configuration projection.
//! It deliberately owns no parsing, hashing, JSON emission, or schema behavior.

use core::{ptr, slice};

use ryu_js::Buffer;

/// The formatter completed and wrote the reported number of ASCII bytes.
pub const FORMAT_STATUS_SUCCESS: u32 = 0;
/// The input bits encode NaN or either infinity.
pub const FORMAT_STATUS_NONFINITE: u32 = 1;
/// A required caller-owned pointer is null.
pub const FORMAT_STATUS_INVALID_OUTPUT: u32 = 2;
/// The caller-owned output buffer cannot hold the formatted bytes.
pub const FORMAT_STATUS_INSUFFICIENT_CAPACITY: u32 = 3;

/// Formats one finite IEEE 754 binary64 value through the pinned `ryu-js` crate.
///
/// Signed zero is normalized to the RFC 8785 spelling `0`. On success, the
/// function writes exactly `*written` non-null-terminated ASCII bytes. On any
/// refusal it leaves the caller's byte buffer unchanged and reports zero bytes
/// through a valid `written` pointer.
///
/// # Safety
///
/// A non-null `written` must be valid and aligned for one writable `u32`. A
/// non-null `output` must be valid for writes of `capacity` bytes. The two
/// regions must not overlap for the duration of this call. Null pointers are
/// admitted only so the function can return `FORMAT_STATUS_INVALID_OUTPUT`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kamerton_ryu_js_format_binary64(
    binary64_bits: u64,
    output: *mut u8,
    capacity: u32,
    written: *mut u32,
) -> u32 {
    if written.is_null() {
        return FORMAT_STATUS_INVALID_OUTPUT;
    }
    // SAFETY: The function contract requires one valid, aligned output word.
    unsafe { written.write(0) };

    let value = f64::from_bits(binary64_bits);
    if !value.is_finite() {
        return FORMAT_STATUS_NONFINITE;
    }
    if output.is_null() {
        return FORMAT_STATUS_INVALID_OUTPUT;
    }

    let mut formatter = Buffer::new();
    let formatted = if value == 0.0 {
        "0"
    } else {
        formatter.format_finite(value)
    };
    let Ok(formatted_length) = u32::try_from(formatted.len()) else {
        return FORMAT_STATUS_INSUFFICIENT_CAPACITY;
    };
    if formatted_length > capacity {
        return FORMAT_STATUS_INSUFFICIENT_CAPACITY;
    }

    // SAFETY: The function contract makes the output region writable, and the
    // capacity check proves this exact source slice fits without overlap.
    unsafe {
        let output = slice::from_raw_parts_mut(output, formatted.len());
        ptr::copy_nonoverlapping(formatted.as_ptr(), output.as_mut_ptr(), formatted.len());
        written.write(formatted_length);
    }
    FORMAT_STATUS_SUCCESS
}

#[cfg(test)]
mod when_the_c_abi_formats_binary64 {
    use core::ptr;

    use super::*;

    fn invoke(binary64_bits: u64, output: &mut [u8]) -> (u32, u32) {
        let mut written = u32::MAX;
        let capacity = match u32::try_from(output.len()) {
            Ok(value) => value,
            Err(_) => return (FORMAT_STATUS_INSUFFICIENT_CAPACITY, 0),
        };
        // SAFETY: Both Rust slices supply valid, disjoint caller-owned regions.
        let status = unsafe {
            kamerton_ryu_js_format_binary64(
                binary64_bits,
                output.as_mut_ptr(),
                capacity,
                &raw mut written,
            )
        };
        (status, written)
    }

    #[test]
    fn should_write_exact_ascii_when_midpoint_discriminator_is_formatted() {
        // Given: A retained ECMAScript midpoint bit pattern and caller-owned storage.
        let mut output = [0xA5; 132];

        // When: The one-function ABI formats the binary64 bits.
        let (status, written) = invoke(0x42D7_5AFE_2351_24E8, &mut output);

        // Then: The exact protected ASCII spelling is returned without a terminator.
        assert_eq!(status, FORMAT_STATUS_SUCCESS);
        assert_eq!(written, 18);
        assert_eq!(&output[..written as usize], b"102718312891539.62");
        assert_eq!(output[written as usize], 0xA5);
    }

    #[test]
    fn should_normalize_sign_when_either_zero_is_formatted() {
        // Given: Positive and negative binary64 zero.
        let zero_bits = [0_u64, 0x8000_0000_0000_0000];

        // When: Each value is formatted through the C ABI.
        for binary64_bits in zero_bits {
            let mut output = [0xA5; 8];
            let (status, written) = invoke(binary64_bits, &mut output);

            // Then: Both encodings produce the one-byte canonical spelling.
            assert_eq!(status, FORMAT_STATUS_SUCCESS);
            assert_eq!(written, 1);
            assert_eq!(&output[..1], b"0");
        }
    }

    #[test]
    fn should_preserve_output_when_value_is_nonfinite() {
        // Given: Nonfinite bits and a sentinel-filled caller buffer.
        let mut output = [0xA5; 32];

        // When: The formatter rejects positive infinity.
        let (status, written) = invoke(0x7FF0_0000_0000_0000, &mut output);

        // Then: The refusal is typed and publishes no output bytes.
        assert_eq!(status, FORMAT_STATUS_NONFINITE);
        assert_eq!(written, 0);
        assert_eq!(output, [0xA5; 32]);
    }

    #[test]
    fn should_preserve_output_when_capacity_is_insufficient() {
        // Given: A finite value whose retained spelling exceeds the buffer.
        let mut output = [0xA5; 4];

        // When: The formatter validates capacity before copying.
        let (status, written) = invoke(0x42D7_5AFE_2351_24E8, &mut output);

        // Then: The caller receives an atomic capacity refusal.
        assert_eq!(status, FORMAT_STATUS_INSUFFICIENT_CAPACITY);
        assert_eq!(written, 0);
        assert_eq!(output, [0xA5; 4]);
    }

    #[test]
    fn should_report_invalid_output_when_either_pointer_is_null() {
        // Given: One valid output region and the two possible missing pointers.
        let mut output = [0xA5; 8];
        let mut written = u32::MAX;

        // When: Each required pointer is omitted at the ABI boundary.
        // SAFETY: Null is an explicitly admitted refusal input; `written` refers to valid storage.
        let missing_output_status =
            unsafe { kamerton_ryu_js_format_binary64(0, ptr::null_mut(), 8, &raw mut written) };
        // SAFETY: Null is an explicitly admitted refusal input; `output` refers to valid storage.
        let missing_written_status =
            unsafe { kamerton_ryu_js_format_binary64(0, output.as_mut_ptr(), 8, ptr::null_mut()) };

        // Then: Both calls return the closed invalid-output status atomically.
        assert_eq!(missing_output_status, FORMAT_STATUS_INVALID_OUTPUT);
        assert_eq!(missing_written_status, FORMAT_STATUS_INVALID_OUTPUT);
        assert_eq!(written, 0);
        assert_eq!(output, [0xA5; 8]);
    }
}
