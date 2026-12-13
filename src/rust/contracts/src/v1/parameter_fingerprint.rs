//! Canonical name/shape/fp32-value byte identity, independent of transaction generations.

use kamerton_cryptography::Sha256;

/// Hashes an already ordered parameter inventory without selecting or validating an engine plan.
///
/// Each entry contributes name, NUL, comma-separated decimal extents, NUL and little-endian fp32
/// words. The caller owns inventory/order authentication; this leaf never derives a later generation.
#[must_use]
pub fn parameter_fingerprint_sha256<'values>(
    parameters: impl IntoIterator<Item = (&'values str, &'values [u64], &'values [f32])>,
) -> String {
    let mut digest = Sha256::new();
    for (name, dimensions, values) in parameters {
        digest.update(name.as_bytes());
        digest.update(&[0]);
        for (axis, dimension) in dimensions.iter().enumerate() {
            if axis != 0 {
                digest.update(b",");
            }
            digest.update(dimension.to_string().as_bytes());
        }
        digest.update(&[0]);
        for value in values {
            digest.update(&value.to_bits().to_le_bytes());
        }
    }
    digest.finalize_hex()
}
