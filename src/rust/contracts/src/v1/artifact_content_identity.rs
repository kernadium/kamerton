//! Exact path-free artifact representation; consumers own role mapping and authority joins.

use super::{ArtifactReference, ProtocolJsonValue};
use kamerton_cryptography::sha256_hex;

#[cfg(test)]
mod when_observed_content_is_bound_tests;

/// One artifact projected to its five content members (PROTOCOL-001 `content_identity`).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ArtifactContentIdentity {
    /// Declared artifact role, compared separately when a consumer maps producer roles.
    pub name: Box<str>,
    /// Exact representation contract.
    pub contract_id: Box<str>,
    /// Exact representation media type.
    pub media_type: Box<str>,
    /// Declared decimal byte extent; content authentication is caller-owned.
    pub byte_count: Box<str>,
    /// Declared content digest; content authentication is caller-owned.
    pub sha256: Box<str>,
}

impl ArtifactContentIdentity {
    /// Identifies actual bytes under caller-selected semantic name and representation.
    /// Authentication of retained expected content remains the consumer's responsibility.
    #[must_use]
    pub fn for_bytes(name: &str, contract_id: &str, media_type: &str, bytes: &[u8]) -> Self {
        Self {
            name: name.into(),
            contract_id: contract_id.into(),
            media_type: media_type.into(),
            byte_count: bytes.len().to_string().into(),
            sha256: sha256_hex(bytes).into(),
        }
    }
    /// Projects one artifact reference by removing only its path.
    #[must_use]
    pub fn of(reference: &ArtifactReference) -> Self {
        Self {
            name: reference.name().into(),
            contract_id: reference.contract_id().into(),
            media_type: reference.media_type().into(),
            byte_count: reference.byte_count().into(),
            sha256: reference.sha256().into(),
        }
    }

    /// Returns whether both carry the same content under an explicitly mapped role name.
    #[must_use]
    pub fn same_content(&self, other: &Self) -> bool {
        self.contract_id == other.contract_id
            && self.media_type == other.media_type
            && self.byte_count == other.byte_count
            && self.sha256 == other.sha256
    }

    /// Decodes one closed five-member content identity.
    #[must_use]
    pub fn decode(value: &ProtocolJsonValue) -> Option<Self> {
        let members = value.object_members()?;
        if members.len() != 5 {
            return None;
        }
        let mut reference = members.to_vec();
        // This adapter path is never read; the existing reference parser validates all content.
        reference.push((
            "path".into(),
            ProtocolJsonValue::String("lineage-input".into()),
        ));
        super::request_schema::parse_artifact_reference(ProtocolJsonValue::Object(
            reference.into_boxed_slice(),
        ))
        .ok()
        .map(|reference| Self::of(&reference))
    }
}

/// Immutable actual output with separately retained expected and observed content identities.
/// This value has no wire codec, tolerance policy, device or numerical-verdict authority.
#[derive(Debug)]
pub struct ArtifactContentObservation {
    expected: ArtifactContentIdentity,
    observed: ArtifactContentIdentity,
    bytes: Vec<u8>,
}

impl ArtifactContentObservation {
    /// Binds actual bytes to the retained expected representation without repinning its answer.
    #[must_use]
    pub fn new(expected: ArtifactContentIdentity, bytes: Vec<u8>) -> Self {
        let observed = ArtifactContentIdentity::for_bytes(
            &expected.name,
            &expected.contract_id,
            &expected.media_type,
            &bytes,
        );
        Self {
            expected,
            observed,
            bytes,
        }
    }

    /// Returns the independent retained expected identity.
    #[must_use]
    pub const fn expected(&self) -> &ArtifactContentIdentity {
        &self.expected
    }

    /// Returns the identity computed over the actual returned bytes.
    #[must_use]
    pub const fn observed(&self) -> &ArtifactContentIdentity {
        &self.observed
    }

    /// Returns the actual returned bytes, never an expected replacement.
    #[must_use]
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// Tests exact bytes' content identity only; this is not a numerical tolerance verdict.
    #[must_use]
    pub fn is_exact(&self) -> bool {
        self.expected == self.observed
    }
}
