//! Device-free proof of the engine-to-optimizer consumer adapter, not gradient arithmetic.

use super::*;
use crate::engine::RankedTensor;
use kamerton_contracts::v1::TensorShape;

struct Source;

impl BurnResidentGradientSource for Source {
    fn source_configuration_sha256(&self) -> &str {
        "configuration"
    }
    fn source_batch_identity(&self) -> &str {
        "batch"
    }
    fn source_generation_sha256(&self) -> &str {
        "generation"
    }
    fn resident_gradient_count(&self) -> u64 {
        1
    }

    fn resident_descriptor(
        &self,
        index: u64,
    ) -> Result<(String, TensorShape), BurnGradientSourceError> {
        match index {
            0 => Ok((
                "gradient".to_owned(),
                TensorShape::new(&[2]).map_err(|_| BurnGradientSourceError::AllocationFailed)?,
            )),
            1 => Err(BurnGradientSourceError::IndexOutOfRange),
            _ => Err(BurnGradientSourceError::AllocationFailed),
        }
    }

    fn resident_tensor(&self, _index: usize) -> Option<&RankedTensor> {
        None
    }
}

#[test]
fn should_preserve_exact_metadata_when_the_optimizer_borrows_its_engine_source()
-> Result<(), Box<dyn std::error::Error>> {
    // Given: an engine-owned immutable source with no device tensor or numerical computation.
    let source = Source;
    // When: the existing consumer interface reads the adapted authority and descriptor.
    let descriptor = source
        .descriptor(0)
        .map_err(|error| format!("fixed descriptor refused: {error:?}"))?;
    // Then: authority, inventory and descriptor retain their exact source values.
    assert_eq!(source.configuration_sha256(), "configuration");
    assert_eq!(source.batch_identity(), "batch");
    assert_eq!(source.source_parameter_generation_id(), "generation");
    assert_eq!(source.gradient_count(), 1);
    assert_eq!(descriptor.canonical_name(), "gradient");
    assert_eq!(descriptor.shape().dimensions(), &[2]);
    Ok(())
}

#[test]
fn should_preserve_the_refusal_kind_when_engine_metadata_cannot_be_borrowed() {
    // Given: the existing source distinguishes index refusal from metadata allocation failure.
    let source = Source;
    // When: both failures cross the exact consumer adapter, without reading any tensor.
    let out_of_range = source.descriptor(1);
    let allocation = source.descriptor(2);
    // Then: neither error becomes the other's refusal or a fabricated descriptor.
    assert_eq!(
        out_of_range,
        Err(OptimizerGradientSourceError::IndexOutOfRange)
    );
    assert_eq!(
        allocation,
        Err(OptimizerGradientSourceError::AllocationFailed)
    );
}
