//! Authenticated checkpoint identity and projection wrappers shared across host parameter engines.

use kamerton_cryptography::is_lowercase_sha256_hex;
use kamerton_tensorpack::TensorPackError;

use super::super::ParameterGenerationId;
use super::EngineStateError;

/// Authenticated identity of one canonical engine-parameter checkpoint.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct EngineStateArtifact {
    pub(super) byte_count: u64,
    pub(super) sha256: String,
    pub(super) parameter_generation_id: ParameterGenerationId,
    pub(super) parameter_fingerprint_sha256: String,
}

impl EngineStateArtifact {
    /// Constructs a typed checkpoint identity from already authenticated native metadata.
    ///
    /// # Errors
    ///
    /// Returns [`EngineStateError::TensorPack`] when either digest is not lowercase SHA-256.
    pub fn new(
        byte_count: u64,
        sha256: impl Into<String>,
        parameter_generation_id: ParameterGenerationId,
        parameter_fingerprint_sha256: impl Into<String>,
    ) -> Result<Self, EngineStateError> {
        let sha256 = sha256.into();
        let parameter_fingerprint_sha256 = parameter_fingerprint_sha256.into();
        if !is_lowercase_sha256_hex(&sha256)
            || !is_lowercase_sha256_hex(&parameter_fingerprint_sha256)
        {
            return Err(TensorPackError::InvalidExpectedSha256.into());
        }
        Ok(Self {
            byte_count,
            sha256,
            parameter_generation_id,
            parameter_fingerprint_sha256,
        })
    }

    /// Returns the declared complete TensorPack extent.
    #[must_use]
    pub const fn byte_count(&self) -> u64 {
        self.byte_count
    }

    /// Returns the declared complete TensorPack SHA-256.
    #[must_use]
    pub fn sha256(&self) -> &str {
        &self.sha256
    }

    /// Returns the declared parameter-generation identity.
    #[must_use]
    pub const fn parameter_generation_id(&self) -> &ParameterGenerationId {
        &self.parameter_generation_id
    }

    /// Returns the declared content fingerprint, independently checked during load.
    #[must_use]
    pub fn parameter_fingerprint_sha256(&self) -> &str {
        &self.parameter_fingerprint_sha256
    }
}

/// One complete in-memory parameter-state projection and its authenticated artifact identity.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ParameterStateDump<Artifact> {
    bytes: Vec<u8>,
    artifact: Artifact,
}

impl<Artifact> ParameterStateDump<Artifact> {
    /// Constructs one dump from serialized canonical bytes and its authenticated artifact.
    #[must_use]
    pub const fn new(bytes: Vec<u8>, artifact: Artifact) -> Self {
        Self { bytes, artifact }
    }

    /// Returns the canonical TensorPack bytes.
    #[must_use]
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// Returns the identity authenticating the complete bytes and parameter generation.
    #[must_use]
    pub const fn artifact(&self) -> &Artifact {
        &self.artifact
    }

    /// Transfers ownership of the bytes and artifact without copying either value.
    #[must_use]
    pub fn into_parts(self) -> (Vec<u8>, Artifact) {
        (self.bytes, self.artifact)
    }
}

/// One complete in-memory state projection and its authenticated identity.
pub type EngineStateDump = ParameterStateDump<EngineStateArtifact>;

/// Defines a strongly typed checkpoint artifact wrapper for one engine generation identifier.
#[macro_export]
macro_rules! define_engine_state_artifact {
    (
        $(#[$doc:meta])*
        $artifact:ident,
        generation: $generation:ty,
        error: $error:ty,
        fingerprint_doc: $fingerprint_doc:literal
    ) => {
        $(#[$doc])*
        #[derive(Clone, Debug, Eq, PartialEq)]
        pub struct $artifact {
            byte_count: u64,
            sha256: String,
            parameter_generation_id: $generation,
            parameter_fingerprint: $generation,
        }

        impl $artifact {
            /// Constructs one checkpoint identity from already parsed metadata.
            ///
            /// # Errors
            ///
            /// Returns an invalid-digest refusal when `sha256` is not canonical lowercase SHA-256.
            pub fn new(
                byte_count: u64,
                sha256: impl Into<String>,
                parameter_generation_id: $generation,
                parameter_fingerprint: $generation,
            ) -> Result<Self, $error> {
                let sha256 = sha256.into();
                if !$crate::cryptography::is_lowercase_sha256_hex(&sha256) {
                    return Err($crate::tensorpack::TensorPackError::InvalidExpectedSha256.into());
                }
                Ok(Self {
                    byte_count,
                    sha256,
                    parameter_generation_id,
                    parameter_fingerprint,
                })
            }

            /// Returns the declared complete TensorPack extent.
            #[must_use]
            pub const fn byte_count(&self) -> u64 {
                self.byte_count
            }

            /// Returns the declared complete TensorPack SHA-256 identity.
            #[must_use]
            pub fn sha256(&self) -> &str {
                &self.sha256
            }

            /// Returns the declared parameter-generation identity.
            #[must_use]
            pub const fn parameter_generation_id(&self) -> &$generation {
                &self.parameter_generation_id
            }

            #[doc = $fingerprint_doc]
            #[must_use]
            pub const fn parameter_fingerprint(&self) -> &$generation {
                &self.parameter_fingerprint
            }
        }
    };
}
