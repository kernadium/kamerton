//! Complete binary32 gradient artifacts and native adoption of independently authenticated phases.

use super::content_identity::ContentIdentity;
use super::{Engine, EngineError, Gradients};
use kamerton_configuration::ParameterShapePlan;
use kamerton_contracts::v1::{ArtifactReference, ElementDataType};
use kamerton_tensorpack::{
    TensorName, TensorPackResourceBudget, TensorRecord, decode_tensorpack, encode_tensorpack,
};

/// Phase identities independently authenticated by the composition owner from the original report.
///
/// This native transport is not a producer verifier; callers authenticate original source/build,
/// exact execution/configuration, payload inventory, and the original pre-compute input/target.
pub struct GradientAuthority<'phase> {
    /// Exact producing configuration digest.
    pub configuration_sha256: &'phase str,
    /// Opaque source master generation, not a digest inferred from current values.
    pub generation: &'phase str,
    /// Independently verified source parameter fingerprint.
    pub fingerprint: &'phase str,
    /// Exact independently authenticated gradient payload reference.
    pub payload: &'phase ArtifactReference,
    /// Original raw input content reference.
    pub input: &'phase ArtifactReference,
    /// Original raw target content reference.
    pub target: &'phase ArtifactReference,
    /// Original ordered batch identity.
    pub batch_identity: &'phase str,
}

impl Gradients {
    /// Encodes the complete actual binary32 gradient inventory without re-evaluating the graph.
    ///
    /// # Errors
    /// Refuses inventory, finite-value, name/shape, or TensorPack encoding failure.
    pub fn dump(&self) -> Result<Vec<u8>, EngineError> {
        let records = self
            .values
            .iter()
            .enumerate()
            .map(|(index, values)| {
                let descriptor = self.plan.descriptor(index as u64)?;
                if values.len() as u64 != descriptor.shape().element_count()
                    || values.iter().any(|value| !value.is_finite())
                {
                    return Err(EngineError::Shape);
                }
                Ok(TensorRecord::new(
                    TensorName::parse(descriptor.canonical_name())?,
                    ElementDataType::Binary32,
                    descriptor.shape().dimensions().to_vec(),
                    values
                        .iter()
                        .flat_map(|value| value.to_le_bytes())
                        .collect(),
                )?)
            })
            .collect::<Result<Vec<_>, EngineError>>()?;
        Ok(encode_tensorpack(records)?)
    }
}

impl Engine {
    /// Captures a complete saved gradient phase only under independently authenticated authority.
    ///
    /// # Errors
    /// Refuses source, generation, configuration, raw-content, payload, inventory or value mismatch.
    pub fn capture_gradients(
        &self,
        bytes: &[u8],
        authority: GradientAuthority<'_>,
    ) -> Result<Gradients, EngineError> {
        if authority.configuration_sha256 != self.configuration.configuration_sha256()
            || authority.generation != self.parameters.registry.generation_id()
            || authority.fingerprint != self.parameters.verified_fingerprint_sha256()?
            || authority.payload.name() != "gradient_snapshot"
            || authority.batch_identity.is_empty()
        {
            return Err(EngineError::Authority);
        }
        let input = original_content(authority.input, "input")?;
        let target = original_content(authority.target, "target")?;
        let plan = ParameterShapePlan::new(&self.model());
        let count = u32::try_from(plan.parameter_count()).map_err(|_| EngineError::Allocation)?;
        let extent = original_content(authority.payload, "gradient_snapshot")?.byte_count;
        if extent != bytes.len() as u64 {
            return Err(EngineError::Authority);
        }
        let records = decode_tensorpack(
            bytes,
            authority.payload.sha256(),
            TensorPackResourceBudget::new(extent, count, extent),
        )?;
        let values = capture_values(&plan, records)?;
        Ok(Gradients {
            configuration_sha256: authority.configuration_sha256.to_owned(),
            generation: authority.generation.to_owned(),
            batch_identity: authority.batch_identity.to_owned(),
            input,
            target,
            plan,
            values,
        })
    }
}

fn original_content(
    reference: &ArtifactReference,
    role: &str,
) -> Result<ContentIdentity, EngineError> {
    let byte_count = reference
        .byte_count()
        .parse::<u64>()
        .map_err(|_| EngineError::Authority)?;
    if reference.name() != role
        || reference.contract_id() != kamerton_tensorpack::CONTRACT_ID
        || reference.media_type() != kamerton_tensorpack::MEDIA_TYPE
        || byte_count == 0
        || byte_count.to_string() != reference.byte_count()
        || !kamerton_cryptography::is_lowercase_sha256_hex(reference.sha256())
    {
        return Err(EngineError::Authority);
    }
    Ok(ContentIdentity {
        byte_count,
        sha256: reference.sha256().to_owned(),
    })
}

fn capture_values(
    plan: &ParameterShapePlan,
    records: Vec<TensorRecord>,
) -> Result<Vec<Vec<f32>>, EngineError> {
    if records.len() as u64 != plan.parameter_count() {
        return Err(EngineError::Shape);
    }
    let mut records: std::collections::BTreeMap<_, _> = records
        .into_iter()
        .map(|record| (record.name().as_str().to_owned(), record))
        .collect();
    let mut values = Vec::new();
    for index in 0..plan.parameter_count() {
        let descriptor = plan.descriptor(index)?;
        let record = records
            .remove(descriptor.canonical_name())
            .ok_or(EngineError::Shape)?;
        if record.data_type() != ElementDataType::Binary32
            || record.dimensions() != descriptor.shape().dimensions()
        {
            return Err(EngineError::Shape);
        }
        let data: Vec<_> = record
            .payload()
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(f32::from_le_bytes)
            .collect();
        if data.iter().any(|value| !value.is_finite()) {
            return Err(EngineError::NonFinite);
        }
        values.push(data);
    }
    if !records.is_empty() {
        return Err(EngineError::Shape);
    }
    Ok(values)
}
