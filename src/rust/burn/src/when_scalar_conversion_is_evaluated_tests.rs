//! Burn consumer proof for the shared Rust-family strict scalar conversion operation.

use super::{BFloat16Bits, convert_scalar};

#[test]
fn should_match_direct_rne_bits_when_burn_consumes_shared_scalar_conversion() {
    // Given: a frozen binary64-to-bfloat16 witness that an fp32 intermediate would erase.
    let source = f64::from_bits(0x3FF0_1000_0800_0000);

    // When: the Burn package invokes its exact shared-family scalar conversion export.
    let observed = convert_scalar(source, BFloat16Bits);

    // Then: the direct route returns the authenticated destination bits.
    assert_eq!(observed, Ok(0x3F81));
}
