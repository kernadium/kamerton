//! rust_cubecl-owned device parameter entries, their freshness generation and content fingerprint.
//!
//! The generation is PROTOCOL-001's freshness identity and the fingerprint is the canonical digest
//! of the parameter content. They coincide only for an initial or graph-only capture; an optimizer
//! update receives its next generation from the runner's phase authority, and an authenticated
//! later state adopts its saved generation. Neither is ever inferred from the other.

use core::fmt;

use cubecl::prelude::*;
use cubecl::std::tensor::TensorHandle;
use kamerton_configuration::ParameterShapeDescriptor;
use kamerton_contracts::v1::TensorShape;
use kamerton_cryptography::is_lowercase_sha256_hex;
use kamerton_host_parameters::{
    parameter_entries_fingerprint_sha256, tensor_dimensions as host_dimensions,
};

pub(crate) use kamerton_host_parameters::ParameterRegistryEntry as HostParameter;

use super::CubeClParameterInitializationError;

/// One validated lowercase SHA-256 identity for a complete rust_cubecl parameter generation.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct CubeClParameterGenerationId(String);

impl CubeClParameterGenerationId {
    /// Admits one lowercase SHA-256 spelling supplied by an authenticated generation authority.
    #[must_use]
    pub fn parse(value: &str) -> Option<Self> {
        is_lowercase_sha256_hex(value).then(|| Self(value.to_owned()))
    }

    /// Returns the exact lowercase SHA-256 spelling.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for CubeClParameterGenerationId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// One immutable canonical parameter entry backed by an rust_cubecl runtime allocation.
pub struct CubeClParameterRegistryEntry {
    descriptor: ParameterShapeDescriptor,
    tensor: TensorHandle,
}

impl CubeClParameterRegistryEntry {
    pub(crate) const fn new(descriptor: ParameterShapeDescriptor, tensor: TensorHandle) -> Self {
        Self { descriptor, tensor }
    }

    /// Returns the exact canonical GRAPH-001 parameter name.
    #[must_use]
    pub fn canonical_name(&self) -> &str {
        self.descriptor.canonical_name()
    }

    /// Returns the immutable canonical logical shape.
    #[must_use]
    pub const fn shape(&self) -> &TensorShape {
        self.descriptor.shape()
    }

    #[cfg(test)]
    pub(crate) const fn descriptor(&self) -> &ParameterShapeDescriptor {
        &self.descriptor
    }

    /// Returns a read-only borrow of the engine-owned CubeCL tensor handle.
    #[must_use]
    pub const fn tensor(&self) -> &TensorHandle {
        &self.tensor
    }

    /// Returns whether this entry's declared and runtime metadata match a binary32 tensor of
    /// `expected_shape`.
    #[must_use]
    pub(crate) fn matches_binary32_shape(&self, expected_shape: &TensorShape) -> bool {
        self.shape() == expected_shape
            && self.tensor.dtype == f32::elem_type_native()
            && self.tensor.shape().len() == expected_shape.rank()
            && expected_shape
                .dimensions()
                .iter()
                .zip(self.tensor.shape().iter())
                .all(|(expected, actual)| usize::try_from(*expected) == Ok(*actual))
    }
}

/// One complete immutable rust_cubecl parameter generation in canonical GRAPH-001 order.
pub struct CubeClParameterRegistry {
    entries: Box<[CubeClParameterRegistryEntry]>,
    generation_id: CubeClParameterGenerationId,
    parameter_fingerprint: Option<CubeClParameterGenerationId>,
}

impl CubeClParameterRegistry {
    pub(crate) fn from_resident(
        entries: Vec<CubeClParameterRegistryEntry>,
        generation_id: CubeClParameterGenerationId,
        parameter_fingerprint: Option<CubeClParameterGenerationId>,
    ) -> Self {
        Self {
            entries: entries.into_boxed_slice(),
            generation_id,
            parameter_fingerprint,
        }
    }

    /// Uploads an initial or graph-only capture, whose generation is its content fingerprint.
    pub(super) fn upload(
        client: &Client,
        host_parameters: Vec<HostParameter>,
    ) -> Result<Self, CubeClParameterInitializationError> {
        let content = fingerprint(&host_parameters);
        Self::upload_with_generation(client, host_parameters, content)
    }

    /// Uploads an authenticated later state under its adopted generation; the content fingerprint
    /// is recomputed independently and retained beside it.
    pub(super) fn upload_with_generation(
        client: &Client,
        host_parameters: Vec<HostParameter>,
        generation_id: CubeClParameterGenerationId,
    ) -> Result<Self, CubeClParameterInitializationError> {
        let parameter_fingerprint = fingerprint(&host_parameters);
        let mut entries = Vec::new();
        entries
            .try_reserve_exact(host_parameters.len())
            .map_err(|_| CubeClParameterInitializationError::AllocationFailed)?;
        for parameter in host_parameters {
            let (descriptor, values) = parameter.into_parts();
            let tensor = upload_values(client, descriptor.shape(), &values)?;
            entries.push(CubeClParameterRegistryEntry::new(descriptor, tensor));
        }
        Ok(Self {
            entries: entries.into_boxed_slice(),
            generation_id,
            parameter_fingerprint: Some(parameter_fingerprint),
        })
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

    /// Returns all device entries in canonical GRAPH-001 order.
    #[must_use]
    pub fn entries(&self) -> &[CubeClParameterRegistryEntry] {
        &self.entries
    }

    /// Returns an entry by exact canonical name.
    #[must_use]
    pub fn get(&self, canonical_name: &str) -> Option<&CubeClParameterRegistryEntry> {
        self.entries
            .iter()
            .find(|entry| entry.canonical_name() == canonical_name)
    }

    /// Returns the freshness generation: the content fingerprint for an initial or graph-only
    /// capture, otherwise the generation supplied or adopted under PROTOCOL-001's authority.
    #[must_use]
    pub const fn generation_id(&self) -> &CubeClParameterGenerationId {
        &self.generation_id
    }

    /// Returns the authenticated content fingerprint, or `None` after a resident update.
    /// A deferred fingerprint must be recomputed from actual bytes at an external dump boundary;
    /// it is never the prior fingerprint or the freshness generation.
    #[must_use]
    pub const fn parameter_fingerprint(&self) -> Option<&CubeClParameterGenerationId> {
        self.parameter_fingerprint.as_ref()
    }
}

/// Uploads finite binary32 values into one fresh contiguous device tensor of `shape`.
pub(super) fn upload_values(
    client: &Client,
    shape: &TensorShape,
    values: &[f32],
) -> Result<TensorHandle, CubeClParameterInitializationError> {
    let dimensions = host_dimensions(shape)?;
    #[cfg(test)]
    crate::transfer_observation::host_upload();
    let handle = client.create_from_slice(f32::as_bytes(values));
    Ok(TensorHandle::new_contiguous(
        dimensions,
        handle,
        f32::elem_type_native(),
    ))
}

pub(crate) fn fingerprint(parameters: &[HostParameter]) -> CubeClParameterGenerationId {
    CubeClParameterGenerationId(parameter_entries_fingerprint_sha256(parameters))
}
