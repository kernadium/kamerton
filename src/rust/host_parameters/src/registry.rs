//! Immutable engine-owned parameter entries and their canonical byte fingerprint.

use core::fmt;
use std::sync::OnceLock;

use crate::configuration::ParameterShapeDescriptor;
use kamerton_contracts::v1::{TensorShape, parameter_fingerprint_sha256};
use kamerton_cryptography::is_lowercase_sha256_hex;

use super::ParameterInitializationError;

/// One validated lowercase SHA-256 identity for a complete parameter generation.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct ParameterGenerationId(String);

impl ParameterGenerationId {
    /// Parses one externally supplied generation identity.
    ///
    /// # Errors
    ///
    /// Returns [`ParameterGenerationIdError`] unless `value` is exactly 64 lowercase hexadecimal
    /// digits.
    pub fn parse(value: impl Into<String>) -> Result<Self, ParameterGenerationIdError> {
        let value = value.into();
        if !is_lowercase_sha256_hex(&value) {
            return Err(ParameterGenerationIdError);
        }
        Ok(Self(value))
    }

    /// Returns the exact lowercase SHA-256 spelling.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }

    fn from_fingerprint(value: String) -> Self {
        debug_assert!(is_lowercase_sha256_hex(&value));
        Self(value)
    }
}

impl fmt::Display for ParameterGenerationId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// Refusal to construct a parameter-generation identity from noncanonical text.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ParameterGenerationIdError;

impl fmt::Display for ParameterGenerationIdError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("parameter generation identity must be lowercase SHA-256")
    }
}

impl std::error::Error for ParameterGenerationIdError {}

/// One immutable name-to-owned-binary32 tensor entry in canonical GRAPH-001 order.
#[derive(Debug)]
pub struct ParameterRegistryEntry {
    descriptor: ParameterShapeDescriptor,
    values: Box<[f32]>,
}

impl ParameterRegistryEntry {
    /// Validates and owns one complete finite parameter tensor.
    ///
    /// # Errors
    /// Refuses a descriptor extent mismatch, unrepresentable length, or nonfinite value.
    pub fn new(
        descriptor: ParameterShapeDescriptor,
        values: Vec<f32>,
    ) -> Result<Self, ParameterInitializationError> {
        let value_count = u64::try_from(values.len())
            .map_err(|_| ParameterInitializationError::ExtentUnrepresentable)?;
        if descriptor.shape().element_count() != value_count {
            return Err(ParameterInitializationError::PlanMismatch);
        }
        if values.iter().any(|value| !value.is_finite()) {
            return Err(ParameterInitializationError::NonFiniteValue);
        }
        Ok(Self {
            descriptor,
            values: values.into_boxed_slice(),
        })
    }

    /// Returns the exact canonical parameter name.
    #[must_use]
    pub fn canonical_name(&self) -> &str {
        self.descriptor.canonical_name()
    }

    /// Returns the immutable canonical shape.
    #[must_use]
    pub const fn shape(&self) -> &TensorShape {
        self.descriptor.shape()
    }

    /// Returns an immutable view of privately owned row-major binary32 values.
    #[must_use]
    pub fn values(&self) -> &[f32] {
        &self.values
    }

    /// Consumes this parameter entry into its shape descriptor and row-major values.
    #[must_use]
    pub fn into_parts(self) -> (ParameterShapeDescriptor, Box<[f32]>) {
        (self.descriptor, self.values)
    }
}

/// One complete immutable parameter generation and its lowercase SHA-256 identity.
#[derive(Debug)]
pub struct ParameterRegistry {
    entries: Box<[ParameterRegistryEntry]>,
    generation_id: ParameterGenerationId,
    parameter_fingerprint_sha256: OnceLock<String>,
}

impl ParameterRegistry {
    /// Adopts checked entries and derives their canonical byte fingerprint.
    pub fn new(entries: Vec<ParameterRegistryEntry>) -> Self {
        let fingerprint = parameter_entries_fingerprint_sha256(&entries);
        let generation_id = ParameterGenerationId::from_fingerprint(fingerprint.clone());
        let cached = OnceLock::new();
        let _ = cached.set(fingerprint);
        Self {
            entries: entries.into_boxed_slice(),
            generation_id,
            parameter_fingerprint_sha256: cached,
        }
    }

    /// Adopts checked entries with a minted transaction generation, deferring full-model
    /// SHA-256 hashing until an external persistence or snapshot boundary reads it.
    #[must_use]
    pub fn with_deferred_fingerprint(
        entries: Vec<ParameterRegistryEntry>,
        generation_id: ParameterGenerationId,
    ) -> Self {
        Self {
            entries: entries.into_boxed_slice(),
            generation_id,
            parameter_fingerprint_sha256: OnceLock::new(),
        }
    }

    /// Returns whether the canonical full-model parameter SHA-256 has been materialized.
    #[cfg(any(test, feature = "test-support"))]
    #[must_use]
    pub fn has_computed_fingerprint(&self) -> bool {
        self.parameter_fingerprint_sha256.get().is_some()
    }

    /// Returns the complete canonical entry count.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns whether the complete registry contains no parameters.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Returns all entries in canonical GRAPH-001 order.
    #[must_use]
    pub fn entries(&self) -> &[ParameterRegistryEntry] {
        &self.entries
    }

    /// Returns an entry by exact canonical name.
    #[must_use]
    pub fn get(&self, canonical_name: &str) -> Option<&ParameterRegistryEntry> {
        self.entries
            .iter()
            .find(|entry| entry.canonical_name() == canonical_name)
    }

    /// Returns the transaction generation, equal to the byte fingerprint only at initialization.
    #[must_use]
    pub fn generation_id(&self) -> &str {
        self.generation_id.as_str()
    }

    /// Returns the strongly typed parameter-generation identity.
    #[must_use]
    pub const fn generation_identity(&self) -> &ParameterGenerationId {
        &self.generation_id
    }

    /// Returns the independently computed SHA-256 over names, shapes, and little-endian values.
    #[must_use]
    pub fn parameter_fingerprint_sha256(&self) -> &str {
        self.parameter_fingerprint_sha256
            .get_or_init(|| parameter_entries_fingerprint_sha256(&self.entries))
    }

    /// Binds the caller-authenticated transaction generation without changing parameter bytes.
    pub fn with_generation(mut self, generation_id: ParameterGenerationId) -> Self {
        self.generation_id = generation_id;
        self
    }
}

/// Computes the canonical lowercase SHA-256 over names, shapes, and little-endian binary32 values.
#[must_use]
pub fn parameter_entries_fingerprint_sha256(entries: &[ParameterRegistryEntry]) -> String {
    parameter_fingerprint_sha256(entries.iter().map(|entry| {
        (
            entry.canonical_name(),
            entry.shape().dimensions(),
            entry.values(),
        )
    }))
}

/// Converts canonical 64-bit tensor dimensions into checked host-sized indices.
///
/// # Errors
/// Returns an allocation or extent refusal when target dimensions cannot represent `shape`.
pub fn tensor_dimensions(shape: &TensorShape) -> Result<Vec<usize>, ParameterInitializationError> {
    let mut dimensions = Vec::new();
    dimensions
        .try_reserve_exact(shape.rank())
        .map_err(|_| ParameterInitializationError::AllocationFailed)?;
    for dimension in shape.dimensions() {
        dimensions.push(
            usize::try_from(*dimension)
                .map_err(|_| ParameterInitializationError::ExtentUnrepresentable)?,
        );
    }
    Ok(dimensions)
}

#[cfg(test)]
mod when_a_parameter_registry_adopts_values {
    use std::error::Error;

    use super::{
        ParameterGenerationId, ParameterRegistry, ParameterRegistryEntry,
        parameter_entries_fingerprint_sha256,
    };
    use crate::configuration::{ModelConfiguration, ModelConfigurationValues, ParameterShapePlan};

    #[test]
    fn should_retain_private_values_when_caller_storage_changes() -> Result<(), Box<dyn Error>> {
        // Given: a caller-owned value and a configuration-owned matrix descriptor.
        let configuration = ModelConfiguration::new(ModelConfigurationValues {
            input_width: 1,
            model_width: 1,
            intermediate_width: 1,
            block_count: 1,
            output_width: 1,
            output_bias: false,
            rms_epsilon: 1.0e-6,
        })?;
        let descriptor = ParameterShapePlan::new(&configuration).matrix_descriptor(0)?;
        let retained = f32::from_bits(0xBEC6_CE34);
        let mut caller_values = [retained];

        // When: the registry adopts a private vector and caller storage is then mutated.
        let entry = ParameterRegistryEntry::new(descriptor, caller_values.to_vec())?;
        let registry = ParameterRegistry::new(vec![entry]);
        caller_values[0] = 1.0;

        // Then: only an immutable view of the privately owned retained value is exposed.
        assert_eq!(caller_values, [1.0]);
        assert_eq!(
            registry
                .get("input_projection.weight")
                .map(ParameterRegistryEntry::values),
            Some([retained].as_slice())
        );
        Ok(())
    }

    #[test]
    fn should_defer_fingerprint_until_materialized_when_constructed_with_transaction_generation()
    -> Result<(), Box<dyn Error>> {
        // Given: one validated entry and an externally minted lowercase SHA-256 generation.
        let configuration = ModelConfiguration::new(ModelConfigurationValues {
            input_width: 1,
            model_width: 1,
            intermediate_width: 1,
            block_count: 1,
            output_width: 1,
            output_bias: false,
            rms_epsilon: 1.0e-6,
        })?;
        let descriptor = ParameterShapePlan::new(&configuration).matrix_descriptor(0)?;
        let generation = ParameterGenerationId::parse("a".repeat(64))?;
        let eager = ParameterRegistry::new(vec![ParameterRegistryEntry::new(
            descriptor.clone(),
            vec![0.25],
        )?]);
        let deferred = ParameterRegistry::with_deferred_fingerprint(
            vec![ParameterRegistryEntry::new(descriptor, vec![0.25])?],
            generation.clone(),
        );

        // When: inspected before and after requesting the canonical parameter fingerprint.
        assert!(eager.has_computed_fingerprint());
        assert!(!deferred.has_computed_fingerprint());
        assert_eq!(deferred.generation_id(), generation.as_str());
        let expected = parameter_entries_fingerprint_sha256(deferred.entries());
        let observed = deferred.parameter_fingerprint_sha256().to_owned();

        // Then: the fingerprint matches canonical hashing and is cached after first read.
        assert!(deferred.has_computed_fingerprint());
        assert_eq!(observed, expected);
        assert_eq!(observed, eager.parameter_fingerprint_sha256());
        Ok(())
    }
}
