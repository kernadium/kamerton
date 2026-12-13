//! Exact rust_optimized native cache bytes and external producer-authority join.

use super::cache_codec::{metadata, require_metadata, stats};
use super::{Engine, EngineError};
use kamerton_contracts::v1::ArtifactReference;
use kamerton_tensorpack::{TensorPackResourceBudget, decode_tensorpack, encode_tensorpack};

/// Exact authorities authenticated by the composition owner from the original producer report.
///
/// Native transport never substitutes rounded input bytes or invents a producer build claim.
pub struct CacheAuthority<'authority> {
    /// Original cache payload extent from its authenticated producer reference.
    pub byte_count: u64,
    /// Original cache payload digest from its authenticated producer reference.
    pub sha256: &'authority str,
    /// Exact ordered producer batch identity.
    pub batch_identity: &'authority str,
    /// Raw pre-compute input reference authenticated by the original producer report.
    pub original_input: &'authority ArtifactReference,
}

impl Engine {
    /// Encodes actual retained logical stores and statistics without executing an operator.
    ///
    /// # Errors
    /// Refuses absent/stale authority or an encoding failure.
    pub fn dump_cache(&self) -> Result<Vec<u8>, EngineError> {
        let state = self.forward.as_ref().ok_or(EngineError::ForwardState)?;
        if state.generation != self.parameters.registry.generation_id() {
            return Err(EngineError::Authority);
        }
        let mut records = Vec::new();
        for (name, value) in [
            (
                "metadata.projection_contraction_route",
                state.projection_contraction_route.identity(),
            ),
            (
                "metadata.snapshot_type",
                "rust_optimized_activation_cache_v1",
            ),
            (
                "metadata.configuration_sha256",
                self.configuration.configuration_sha256(),
            ),
            (
                "metadata.parameter_generation_id",
                state.generation.as_str(),
            ),
            (
                "metadata.parameter_fingerprint_sha256",
                self.parameters.verified_fingerprint_sha256()?,
            ),
            ("metadata.batch_identity", state.batch_identity.as_str()),
            (
                "metadata.input_sha256",
                state.input_identity.sha256.as_str(),
            ),
            (
                "metadata.input_byte_count",
                &state.input_identity.byte_count.to_string(),
            ),
        ] {
            records.push(metadata(name, value.as_bytes())?);
        }
        records.push(state.input.record("input")?);
        records.push(state.streams[0].record("input_projection")?);
        for (index, block) in state.blocks.iter().enumerate() {
            let prefix = format!("blocks.{index:08}.");
            for (suffix, tensor) in [
                ("normalized", &block.normalized),
                ("up_projection", &block.up),
                ("gate_projection", &block.gate),
                ("gated_activation", &block.gated),
                ("down_projection", &block.down),
                ("residual", &state.streams[index + 1]),
            ] {
                records.push(tensor.record(&format!("{prefix}{suffix}"))?);
            }
            records.push(stats(&format!("{prefix}mean_square"), &block.mean_square)?);
            records.push(stats(&format!("{prefix}inverse_rms"), &block.reciprocal)?);
        }
        records.push(state.final_normalized.record("final.normalized")?);
        records.push(stats("final.mean_square", &state.final_mean_square)?);
        records.push(stats("final.inverse_rms", &state.final_reciprocal)?);
        records.push(state.output.record("output")?);
        Ok(encode_tensorpack(records)?)
    }

    /// Restores fresh one-use authority only from exact authenticated stored cache bytes.
    ///
    /// The caller first authenticates the original producer report, build/source, and references.
    /// No source input is supplied to numerical execution and no forward operator is called.
    ///
    /// # Errors
    /// Refuses occupied authority, producer-input joins, dtype/shape/domain, or unknown records.
    pub fn restore_cache(
        &mut self,
        payload: &[u8],
        authority: CacheAuthority<'_>,
    ) -> Result<(), EngineError> {
        if self.forward.is_some() {
            return Err(EngineError::ForwardState);
        }
        if payload.len() as u64 != authority.byte_count
            || authority.batch_identity.is_empty()
            || authority.original_input.name() != "input"
            || authority.original_input.contract_id() != kamerton_tensorpack::CONTRACT_ID
            || authority.original_input.media_type() != kamerton_tensorpack::MEDIA_TYPE
        {
            return Err(EngineError::Authority);
        }
        let record_count = (self.model().block_count() as u32)
            .checked_mul(8)
            .and_then(|count| count.checked_add(14))
            .ok_or(EngineError::Allocation)?;
        let records = decode_tensorpack(
            payload,
            authority.sha256,
            TensorPackResourceBudget::new(authority.byte_count, record_count, authority.byte_count),
        )?;
        let mut records = records
            .into_iter()
            .map(|record| (record.name().as_str().to_owned(), record))
            .collect();
        for (name, value) in [
            (
                "metadata.projection_contraction_route",
                super::ProjectionContractionRoute::AscendingK.identity(),
            ),
            (
                "metadata.snapshot_type",
                "rust_optimized_activation_cache_v1",
            ),
            (
                "metadata.configuration_sha256",
                self.configuration.configuration_sha256(),
            ),
            (
                "metadata.parameter_generation_id",
                self.parameters.registry.generation_id(),
            ),
            (
                "metadata.parameter_fingerprint_sha256",
                self.parameters.verified_fingerprint_sha256()?,
            ),
            ("metadata.batch_identity", authority.batch_identity),
            ("metadata.input_sha256", authority.original_input.sha256()),
            (
                "metadata.input_byte_count",
                authority.original_input.byte_count(),
            ),
        ] {
            require_metadata(&mut records, name, value.as_bytes())?;
        }
        let state = super::cache_restore::restore(self, &mut records, &authority)?;
        if !records.is_empty() {
            return Err(EngineError::Shape);
        }
        self.forward = Some(state);
        Ok(())
    }
}
