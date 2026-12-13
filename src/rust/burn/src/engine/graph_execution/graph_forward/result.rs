//! Public prediction and private one-use authority for rust_burn graph forward.

use std::sync::Arc;

use kamerton_contracts::v1::{ElementDataType, TensorShape, is_valid_execution_identifier};

use super::super::projection::ProjectionContext;
use super::super::{BurnParameterGenerationId, BurnParameterRegistry};
use super::BurnGraphForwardError;
use super::graph::GraphDimensions;
use super::retained::RetainedGraph;

#[derive(Debug)]
pub(crate) struct PublishedForwardResult {
    parameter_generation_id: BurnParameterGenerationId,
    batch_identity: String,
    output_shape: TensorShape,
    fusion_enabled: bool,
}

/// Read-only identity of rust_burn's most recent unconsumed graph-forward cache.
#[derive(Debug)]
pub struct BurnActivationCache {
    publication: Arc<PublishedForwardResult>,
    invocation_identities: Box<[String]>,
}

/// Opaque producer identity for private immutable diagnostic joins; no device handle or authority
/// consumption is carried into the captured snapshot.
pub(crate) struct BurnForwardSnapshotAuthority {
    publication: std::sync::Weak<PublishedForwardResult>,
}

impl BurnForwardSnapshotAuthority {
    pub(crate) fn matches_forward(&self, forward: &BurnGraphForwardResult) -> bool {
        std::sync::Weak::ptr_eq(&self.publication, &Arc::downgrade(&forward.publication))
    }
}

impl BurnActivationCache {
    pub(crate) fn snapshot_authority(
        &self,
        forward: &BurnGraphForwardResult,
    ) -> Option<BurnForwardSnapshotAuthority> {
        Arc::ptr_eq(&self.publication, &forward.publication).then(|| BurnForwardSnapshotAuthority {
            publication: Arc::downgrade(&self.publication),
        })
    }

    /// Returns the exact parameter generation bound to this cache.
    #[must_use]
    pub fn parameter_generation_id(&self) -> &BurnParameterGenerationId {
        &self.publication.parameter_generation_id
    }

    /// Returns the caller-authenticated input-plus-target batch identity bound to this cache.
    #[must_use]
    pub fn batch_identity(&self) -> &str {
        &self.publication.batch_identity
    }

    /// Returns the number of ordered logical forward invocations retained for reverse.
    #[must_use]
    pub fn logical_record_count(&self) -> usize {
        self.invocation_identities.len()
    }
}

#[derive(Debug)]
pub(in crate::engine) struct RetainedForwardState {
    graph: RetainedGraph,
    cache: BurnActivationCache,
}

impl RetainedForwardState {
    pub(super) const fn new(graph: RetainedGraph, cache: BurnActivationCache) -> Self {
        Self { graph, cache }
    }

    pub(in crate::engine) fn validate(
        &self,
        parameters: &BurnParameterRegistry,
        dimensions: GraphDimensions,
        output_bias: bool,
    ) -> Result<(), BurnGraphForwardError> {
        if let Some(detail) = self.matmul_failures().detail() {
            return Err(BurnGraphForwardError::MatmulSetup { detail });
        }
        self.graph.validate(parameters, dimensions)?;
        if self.cache.parameter_generation_id() != parameters.generation_id()
            || !is_valid_execution_identifier(self.cache.batch_identity())
            || self.cache.logical_record_count()
                != dimensions.logical_cache_record_count(output_bias)?
            || self.cache.publication.output_shape.dimensions()
                != [
                    u64::try_from(dimensions.batch_size)
                        .map_err(|_error| BurnGraphForwardError::RetainedStateMismatch)?,
                    u64::try_from(dimensions.output_width)
                        .map_err(|_error| BurnGraphForwardError::RetainedStateMismatch)?,
                ]
        {
            return Err(BurnGraphForwardError::RetainedStateMismatch);
        }
        Ok(())
    }

    pub(in crate::engine) const fn cache(&self) -> &BurnActivationCache {
        &self.cache
    }

    pub(in crate::engine) const fn matmul_failures(&self) -> &ProjectionContext {
        self.graph.matmul_failures()
    }

    pub(in crate::engine) fn matches_publication(&self, result: &impl ForwardAuthority) -> bool {
        Arc::ptr_eq(&self.cache.publication, result.publication())
    }

    pub(in crate::engine) fn into_graph(self) -> RetainedGraph {
        self.graph
    }

    pub(crate) fn diagnostic_tape(&self) -> Option<&super::super::diagnostic_tape::DiagnosticTape> {
        self.graph.diagnostic_tape()
    }

    pub(super) fn cache_tape(&self) -> Option<&super::super::activation_cache_tape::CacheTape> {
        self.graph.cache_tape()
    }

    pub(super) fn prediction(&self) -> &burn::tensor::Tensor<2> {
        self.graph.prediction()
    }
}

/// One successful complete-graph prediction bound to the engine's private forward authority.
#[derive(Clone, Debug)]
pub struct BurnGraphForwardResult {
    pub(in crate::engine) publication: Arc<PublishedForwardResult>,
    pub(in crate::engine) output_values: Vec<f32>,
    pub(in crate::engine) storage_data_type: ElementDataType,
}

/// Private resident forward identity has no host prediction payload to publish or fabricate.
#[derive(Debug)]
pub(crate) struct BurnResidentForwardResult {
    pub(in crate::engine) publication: Arc<PublishedForwardResult>,
}

pub(crate) trait ForwardAuthority {
    fn publication(&self) -> &Arc<PublishedForwardResult>;
    fn output_shape(&self) -> &TensorShape {
        &self.publication().output_shape
    }
}

impl ForwardAuthority for BurnGraphForwardResult {
    fn publication(&self) -> &Arc<PublishedForwardResult> {
        &self.publication
    }
}

impl ForwardAuthority for BurnResidentForwardResult {
    fn publication(&self) -> &Arc<PublishedForwardResult> {
        &self.publication
    }
}

impl BurnGraphForwardResult {
    /// Returns the fresh canonical `[batch,output_width]` prediction shape.
    #[must_use]
    pub fn output_shape(&self) -> &TensorShape {
        &self.publication.output_shape
    }

    /// Returns the stored bfloat16 prediction in canonical row-major order.
    #[must_use]
    pub fn output_values(&self) -> &[f32] {
        &self.output_values
    }

    /// Returns the exact parameter generation consumed by this forward execution.
    #[must_use]
    pub fn parameter_generation_id(&self) -> &BurnParameterGenerationId {
        &self.publication.parameter_generation_id
    }

    /// Returns the caller-authenticated input-plus-target batch identity for this prediction.
    #[must_use]
    pub fn batch_identity(&self) -> &str {
        &self.publication.batch_identity
    }

    /// Returns the prediction and activation storage dtype.
    #[must_use]
    pub const fn activation_data_type(&self) -> ElementDataType {
        self.storage_data_type
    }

    /// Returns whether Burn fusion was compiled into the executed ROCm backend arm.
    #[must_use]
    pub fn fusion_enabled(&self) -> bool {
        self.publication.fusion_enabled
    }
}

pub(super) fn publication(
    parameter_generation_id: BurnParameterGenerationId,
    batch_identity: String,
    output_shape: TensorShape,
    fusion_enabled: bool,
) -> Arc<PublishedForwardResult> {
    Arc::new(PublishedForwardResult {
        parameter_generation_id,
        batch_identity,
        output_shape,
        fusion_enabled,
    })
}

pub(super) fn activation_cache(
    publication: Arc<PublishedForwardResult>,
    invocation_identities: Box<[String]>,
) -> BurnActivationCache {
    BurnActivationCache {
        publication,
        invocation_identities,
    }
}

#[cfg(test)]
mod when_forward_snapshot_authority_is_retained_tests {
    use super::*;

    #[test]
    fn should_bind_exact_producer_when_adjacent_forward_claims_are_equal()
    -> Result<(), Box<dyn std::error::Error>> {
        // Given: independent publications with identical generation, batch and shape claims.
        let publication = || -> Result<_, Box<dyn std::error::Error>> {
            Ok(publication(
                BurnParameterGenerationId::parse(&"a".repeat(64)).ok_or("invalid generation")?,
                "same-batch".into(),
                TensorShape::new(&[1, 1])?,
                false,
            ))
        };
        let first = publication()?;
        let second = publication()?;
        let cache = activation_cache(first.clone(), Box::new([]));
        let forward = |publication| BurnGraphForwardResult {
            publication,
            output_values: vec![0.0],
            storage_data_type: ElementDataType::BFloat16,
        };
        let matching = forward(first);
        let foreign = forward(second);
        // When: the actual cache creates one opaque producer receipt before reverse consumption.
        let authority = cache
            .snapshot_authority(&matching)
            .ok_or("missing authority")?;
        assert!(cache.snapshot_authority(&foreign).is_none());
        drop(cache);
        // Then: equality of adjacent claims cannot substitute another physical publication.
        assert!(authority.matches_forward(&matching));
        assert!(!authority.matches_forward(&foreign));
        Ok(())
    }
}
