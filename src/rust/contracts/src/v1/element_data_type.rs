//! Closed semantic element-data-type identities.

use core::fmt;

/// One element data type admitted by the version-one contracts.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum ElementDataType {
    /// IEEE-754 binary16.
    Binary16,
    /// Bfloat16 using the high binary32 significand bits.
    BFloat16,
    /// IEEE-754 binary32.
    Binary32,
    /// IEEE-754 binary64.
    Binary64,
    /// Unsigned 8-bit integer.
    Unsigned8,
    /// Two's-complement signed 8-bit integer.
    Signed8,
    /// Unsigned 32-bit integer.
    Unsigned32,
    /// Unsigned 64-bit integer.
    Unsigned64,
}

impl ElementDataType {
    /// Returns the exact storage width in bytes.
    #[must_use]
    pub const fn byte_count(self) -> u64 {
        match self {
            Self::Binary16 | Self::BFloat16 => 2,
            Self::Binary32 | Self::Unsigned32 => 4,
            Self::Binary64 | Self::Unsigned64 => 8,
            Self::Unsigned8 | Self::Signed8 => 1,
        }
    }

    /// Returns the canonical version-one identifier.
    #[must_use]
    pub const fn identifier(self) -> &'static str {
        match self {
            Self::Binary16 => "fp16",
            Self::BFloat16 => "bf16",
            Self::Binary32 => "fp32",
            Self::Binary64 => "fp64",
            Self::Unsigned8 => "uint8",
            Self::Signed8 => "int8",
            Self::Unsigned32 => "uint32",
            Self::Unsigned64 => "uint64",
        }
    }
}

impl fmt::Display for ElementDataType {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.identifier())
    }
}

#[cfg(test)]
mod when_an_element_data_type_is_inspected {
    use rstest::rstest;

    use super::ElementDataType;

    #[rstest]
    #[case::binary32(ElementDataType::Binary32, 4, "fp32")]
    #[case::binary64(ElementDataType::Binary64, 8, "fp64")]
    #[case::binary16(ElementDataType::Binary16, 2, "fp16")]
    #[case::bfloat16(ElementDataType::BFloat16, 2, "bf16")]
    #[case::unsigned8(ElementDataType::Unsigned8, 1, "uint8")]
    #[case::signed8(ElementDataType::Signed8, 1, "int8")]
    #[case::unsigned32(ElementDataType::Unsigned32, 4, "uint32")]
    #[case::unsigned64(ElementDataType::Unsigned64, 8, "uint64")]
    fn should_match_semantic_identity_when_data_type_is_inspected(
        #[case] data_type: ElementDataType,
        #[case] byte_count: u64,
        #[case] identifier: &str,
    ) {
        // Given: one row from the closed version-one semantic data-type table.

        // When: its backend-free storage and identifier properties are inspected.
        let observed_display = data_type.to_string();

        // Then: every semantic property matches the frozen row exactly.
        assert_eq!(data_type.byte_count(), byte_count);
        assert_eq!(data_type.identifier(), identifier);
        assert_eq!(observed_display, identifier);
    }
}
