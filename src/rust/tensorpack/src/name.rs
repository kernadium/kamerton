//! Parsed backend-free canonical `TensorPack` tensor name.

use core::fmt;

use super::{MAXIMUM_NAME_BYTE_COUNT, TensorPackError};

/// One owned name proven to satisfy the v1 ASCII grammar and byte limit.
#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct TensorName {
    value: String,
}

impl TensorName {
    /// Parses and owns one canonical tensor name.
    ///
    /// # Errors
    ///
    /// Returns [`TensorPackError`] when the name is empty, longer than 512 bytes, or outside the
    /// exact TENSORPACK-001 ASCII grammar.
    pub fn parse(value: impl Into<String>) -> Result<Self, TensorPackError> {
        let value = value.into();
        let byte_count = value.len();
        if byte_count == 0 {
            return Err(TensorPackError::EmptyName);
        }
        if byte_count > MAXIMUM_NAME_BYTE_COUNT {
            return Err(TensorPackError::NameTooLong { byte_count });
        }
        if !has_canonical_grammar(value.as_bytes()) {
            return Err(TensorPackError::InvalidNameGrammar);
        }
        Ok(Self { value })
    }

    /// Returns the canonical name as a string slice.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.value
    }

    /// Returns the canonical unsigned UTF-8 ordering bytes.
    #[must_use]
    pub const fn as_bytes(&self) -> &[u8] {
        self.value.as_bytes()
    }
}

impl fmt::Display for TensorName {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

fn has_canonical_grammar(bytes: &[u8]) -> bool {
    let mut segments = bytes.split(|value| *value == b'.');
    let Some(first_segment) = segments.next() else {
        return false;
    };
    is_named_segment(first_segment)
        && segments.all(|segment| is_named_segment(segment) || is_numeric_segment(segment))
}

fn is_named_segment(segment: &[u8]) -> bool {
    let Some((first, remaining)) = segment.split_first() else {
        return false;
    };
    first.is_ascii_lowercase()
        && remaining
            .iter()
            .all(|value| value.is_ascii_lowercase() || value.is_ascii_digit() || *value == b'_')
}

fn is_numeric_segment(segment: &[u8]) -> bool {
    !segment.is_empty() && segment.iter().all(u8::is_ascii_digit)
}

#[cfg(test)]
mod when_a_tensor_name_is_parsed {
    use rstest::rstest;

    use super::TensorName;

    #[rstest]
    #[case::single_segment("a")]
    #[case::named_segments("output_projection.weight")]
    #[case::numeric_segment("blocks.00000000.normalization_scale")]
    #[case::underscores_and_digits("optimizer_state.first_moment_8")]
    fn should_retain_exact_name_when_grammar_is_canonical(#[case] value: &str) {
        // Given: a name satisfying the exact TENSORPACK-001 grammar.

        // When: the name is parsed into its semantic value type.
        let observed = TensorName::parse(value);

        // Then: parsing succeeds without changing its UTF-8 bytes.
        assert_eq!(observed.as_ref().map(TensorName::as_str), Ok(value));
    }
}

#[cfg(test)]
mod when_a_noncanonical_tensor_name_is_parsed {
    use rstest::rstest;

    use super::{TensorName, TensorPackError};

    #[rstest]
    #[case::uppercase("A")]
    #[case::numeric_first_segment("0")]
    #[case::empty_later_segment("a..b")]
    #[case::leading_separator(".a")]
    #[case::trailing_separator("a.")]
    #[case::hyphen("a-b")]
    #[case::non_ascii("café")]
    fn should_refuse_name_when_grammar_is_noncanonical(#[case] value: &str) {
        // Given: a nonempty name outside the canonical ASCII grammar.

        // When: the name is parsed into its semantic value type.
        let observed = TensorName::parse(value);

        // Then: parsing returns the exact grammar refusal.
        assert_eq!(observed, Err(TensorPackError::InvalidNameGrammar));
    }

    #[test]
    fn should_refuse_name_when_utf8_extent_exceeds_version_one_limit() {
        // Given: a grammatically valid name whose UTF-8 extent is 513 bytes.
        let value = "a".repeat(513);

        // When: the name is parsed into its semantic value type.
        let observed = TensorName::parse(value);

        // Then: parsing reports the observed over-limit extent.
        assert_eq!(
            observed,
            Err(TensorPackError::NameTooLong { byte_count: 513 })
        );
    }

    #[test]
    fn should_refuse_name_when_value_is_empty() {
        // Given: an empty name.

        // When: the name is parsed into its semantic value type.
        let observed = TensorName::parse("");

        // Then: parsing returns the dedicated empty-name refusal.
        assert_eq!(observed, Err(TensorPackError::EmptyName));
    }
}
