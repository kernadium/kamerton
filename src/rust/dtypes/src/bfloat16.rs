//! Bit-preserving bfloat16 storage value.

/// One bfloat16 value represented by its exact unsigned 16-bit payload.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct BFloat16 {
    bits: u16,
}

impl BFloat16 {
    /// Creates a bfloat16 storage value without changing any payload bit.
    #[must_use]
    pub const fn from_bits(bits: u16) -> Self {
        Self { bits }
    }

    /// Returns the exact bfloat16 storage bits.
    #[must_use]
    pub const fn to_bits(self) -> u16 {
        self.bits
    }

    /// Widens the exact payload to binary32 without rounding or a logical store.
    #[must_use]
    pub const fn to_binary32(self) -> f32 {
        f32::from_bits((self.bits as u32) << 16)
    }
}
