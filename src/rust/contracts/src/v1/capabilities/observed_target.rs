//! Byte-preserving target value extraction; runtime and prefix selection remain engine-owned.

/// Returns a nonempty printable-ASCII suffix without normalizing any observed target byte.
/// Engine owners authenticate the observation API, selected device and exact prefix separately.
#[must_use]
pub fn observed_target_suffix<'a>(observation: &'a str, prefix: &str) -> Option<&'a str> {
    observation
        .strip_prefix(prefix)
        .filter(|value| !value.is_empty() && value.bytes().all(|byte| byte.is_ascii_graphic()))
}

#[cfg(test)]
mod when_observed_target_is_extracted_tests {
    use super::observed_target_suffix;

    #[test]
    fn should_preserve_suffix_bytes_and_refuse_absent_or_nonprinting_values() {
        // Given: exact printable and malformed target suffixes, without a device query.
        // When: the backend-free extraction sees each exact prefix and suffix.
        // Then: valid suffix bytes are preserved; missing/nonprinting bytes refuse.
        assert_eq!(
            observed_target_suffix("prefix-GFX1151:xnack-", "prefix-"),
            Some("GFX1151:xnack-")
        );
        for input in [
            "prefix-",
            "other-GFX1151",
            "prefix-gfx1151 ",
            "prefix-gfx1151\n",
        ] {
            assert_eq!(observed_target_suffix(input, "prefix-"), None);
        }
    }
}
