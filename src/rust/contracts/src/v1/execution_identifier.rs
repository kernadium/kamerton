//! Backend-free validation for bounded execution-lifecycle identifiers.

/// One field of the closed requested execution identity.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ExecutionIdentityField {
    /// Engine implementation identity.
    EngineId,
    /// Compute-backend identity.
    BackendId,
    /// Numerical-provider identity.
    ProviderId,
    /// Closed configuration-row identity.
    ConfigurationId,
    /// Build-target identity.
    TargetId,
    /// Runtime-device identity.
    DeviceId,
    /// Primary-parameter data type.
    MasterDataType,
    /// Graph-compute data type.
    ComputeDataType,
    /// Accumulator data type.
    AccumulationDataType,
    /// Physical-storage data type.
    StorageDataType,
    /// Materialization permission.
    MaterializationPermission,
}

/// Returns whether a batch or operator invocation identity uses the frozen bounded ASCII grammar.
///
/// The first byte must be alphanumeric. Remaining bytes may additionally contain `.`, `_`, `:`,
/// and `-`; the complete identifier contains between one and 128 bytes.
#[must_use]
pub fn is_valid_execution_identifier(value: &str) -> bool {
    let bytes = value.as_bytes();
    if bytes.is_empty() || bytes.len() > 128 || !bytes[0].is_ascii_alphanumeric() {
        return false;
    }
    bytes[1..]
        .iter()
        .all(|byte| byte.is_ascii_alphanumeric() || matches!(*byte, b'.' | b'_' | b':' | b'-'))
}

#[cfg(test)]
mod when_an_execution_identifier_is_validated {
    use super::is_valid_execution_identifier;

    #[test]
    fn should_accept_boundaries_when_ascii_grammar_is_canonical() {
        // Given: the shortest and longest accepted spellings.
        let maximum = format!("a{}", "-".repeat(127));

        // When: both canonical length boundaries enter the identifier predicate.
        // Then: the shortest and longest spellings are admitted.
        assert!(is_valid_execution_identifier("a"));
        assert!(is_valid_execution_identifier(&maximum));
    }

    #[test]
    fn should_refuse_value_when_one_identifier_rule_is_violated() {
        // Given: empty, non-alphanumeric-first, non-ASCII, forbidden, and oversized values.
        let oversized = "a".repeat(129);
        let candidates = ["", "-batch", "batch/one", "batché", &oversized];

        // When: each independently noncanonical spelling enters the identifier predicate.
        // Then: every violated grammar rule is refused.
        assert!(
            candidates
                .iter()
                .all(|value| !is_valid_execution_identifier(value))
        );
    }
}
