//! Backend-free version-one request-envelope data transfer objects.

use kamerton_cryptography::is_lowercase_sha256_hex;

/// Exact version-one executable protocol identity.
pub const ENGINE_PROTOCOL_CONTRACT_ID: &str = "kamerton:engine_protocol:1.0";

/// Recipe exclusion; never a hardware-capability reason.
pub const FP16_NOT_IN_TRAINING_RECIPE: &str = "fp16_not_in_training_recipe";

/// One owned strict-JSON value retained inside a protocol envelope.
#[derive(Clone, Debug, PartialEq)]
pub enum ProtocolJsonValue {
    /// JSON null.
    Null,
    /// JSON boolean.
    Boolean(bool),
    /// A syntactically valid finite JSON number, retaining its input lexeme.
    Number(Box<str>),
    /// A decoded JSON string.
    String(Box<str>),
    /// An ordered JSON array.
    Array(Box<[Self]>),
    /// An ordered JSON object whose member names are decoded strings.
    Object(Box<[(Box<str>, Self)]>),
}

impl ProtocolJsonValue {
    /// Returns object members when this value is a JSON object.
    #[must_use]
    pub fn object_members(&self) -> Option<&[(Box<str>, Self)]> {
        match self {
            Self::Object(members) => Some(members),
            _ => None,
        }
    }

    /// Returns one named member value when this value is a JSON object.
    #[must_use]
    pub fn object_member(&self, name: &str) -> Option<&Self> {
        self.object_members()?
            .iter()
            .find(|(member, _)| member.as_ref() == name)
            .map(|(_, value)| value)
    }

    /// Returns one named string member when this value is a JSON object containing a string.
    #[must_use]
    pub fn string_member(&self, name: &str) -> Option<&str> {
        match self.object_member(name)? {
            Self::String(text) => Some(text),
            _ => None,
        }
    }

    /// Returns one named lowercase SHA-256 string member when present and canonical.
    #[must_use]
    pub fn sha256_member(&self, name: &str) -> Option<&str> {
        self.string_member(name)
            .filter(|text| is_lowercase_sha256_hex(text))
    }
}

/// Candidate fields used to construct one immutable requested execution identity.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ExecutionConfigurationValues {
    /// Requested engine identity.
    pub engine_id: Box<str>,
    /// Requested backend identity.
    pub backend_id: Box<str>,
    /// Requested numerical provider identity.
    pub provider_id: Box<str>,
    /// Requested immutable configuration identity.
    pub configuration_id: Box<str>,
    /// Requested execution target identity.
    pub target_id: Box<str>,
    /// Requested device identity.
    pub device_id: Box<str>,
    /// Requested primary-parameter data type.
    pub master_dtype: Box<str>,
    /// Requested graph-compute data type.
    pub compute_dtype: Box<str>,
    /// Requested accumulation data type.
    pub accumulation_dtype: Box<str>,
    /// Requested physical-storage data type.
    pub storage_dtype: Box<str>,
    /// Requested materialization policy.
    pub materialization_permission: Box<str>,
}

/// Explicit immutable engine, backend, provider, device, and data-type request.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ExecutionConfiguration {
    values: ExecutionConfigurationValues,
}

impl ExecutionConfiguration {
    /// Returns whether any explicit recipe dtype requests recognized IEEE binary16.
    #[must_use]
    pub fn requests_fp16(&self) -> bool {
        [
            self.master_dtype(),
            self.compute_dtype(),
            self.accumulation_dtype(),
            self.storage_dtype(),
        ]
        .contains(&"fp16")
    }

    /// Projects the existing closed execution identity without changing any field.
    #[must_use]
    pub fn to_protocol_json(&self) -> ProtocolJsonValue {
        super::report::execution_to_json(self)
    }

    /// Owns one already parsed closed execution-configuration record.
    #[must_use]
    pub const fn new(values: ExecutionConfigurationValues) -> Self {
        Self { values }
    }

    /// Returns the requested engine identity.
    #[must_use]
    pub fn engine_id(&self) -> &str {
        &self.values.engine_id
    }

    /// Returns the requested backend identity.
    #[must_use]
    pub fn backend_id(&self) -> &str {
        &self.values.backend_id
    }

    /// Returns the requested numerical provider identity.
    #[must_use]
    pub fn provider_id(&self) -> &str {
        &self.values.provider_id
    }

    /// Returns the requested immutable configuration identity.
    #[must_use]
    pub fn configuration_id(&self) -> &str {
        &self.values.configuration_id
    }

    /// Returns the requested target identity.
    #[must_use]
    pub fn target_id(&self) -> &str {
        &self.values.target_id
    }

    /// Returns the requested device identity.
    #[must_use]
    pub fn device_id(&self) -> &str {
        &self.values.device_id
    }

    /// Returns the requested primary-parameter data type.
    #[must_use]
    pub fn master_dtype(&self) -> &str {
        &self.values.master_dtype
    }

    /// Returns the requested graph-compute data type.
    #[must_use]
    pub fn compute_dtype(&self) -> &str {
        &self.values.compute_dtype
    }

    /// Returns the requested accumulation data type.
    #[must_use]
    pub fn accumulation_dtype(&self) -> &str {
        &self.values.accumulation_dtype
    }

    /// Returns the requested physical-storage data type.
    #[must_use]
    pub fn storage_dtype(&self) -> &str {
        &self.values.storage_dtype
    }

    /// Returns the requested materialization policy.
    #[must_use]
    pub fn materialization_permission(&self) -> &str {
        &self.values.materialization_permission
    }
}

/// Constructs the `rust_educational` CPU scalar FP32 execution fixture for tests.
#[cfg(any(test, feature = "test-support"))]
#[must_use]
pub fn educational_fp32_execution() -> ExecutionConfiguration {
    ExecutionConfiguration::new(ExecutionConfigurationValues {
        engine_id: "rust_educational".into(),
        backend_id: "cpu_scalar".into(),
        provider_id: "project_owned_scalar".into(),
        configuration_id: "rust_educational_cpu_scalar_fp32".into(),
        target_id: "cpu".into(),
        device_id: "host_cpu".into(),
        master_dtype: "fp32".into(),
        compute_dtype: "fp32".into(),
        accumulation_dtype: "fp32".into(),
        storage_dtype: "fp32".into(),
        materialization_permission: "forbid".into(),
    })
}

/// Shared immutable role, contract, media-type, and request-relative path fields.
#[derive(Clone, Debug, Eq, PartialEq)]
struct ArtifactDescriptor {
    name: Box<str>,
    contract_id: Box<str>,
    media_type: Box<str>,
    path: Box<str>,
}

impl ArtifactDescriptor {
    const fn new(
        name: Box<str>,
        contract_id: Box<str>,
        media_type: Box<str>,
        path: Box<str>,
    ) -> Self {
        Self {
            name,
            contract_id,
            media_type,
            path,
        }
    }

    fn name(&self) -> &str {
        &self.name
    }

    fn contract_id(&self) -> &str {
        &self.contract_id
    }

    fn media_type(&self) -> &str {
        &self.media_type
    }

    fn path(&self) -> &str {
        &self.path
    }
}

macro_rules! delegate_artifact_descriptor {
    ($target:ty, $contract_doc:literal, $path_doc:literal) => {
        impl $target {
            /// Returns the declared artifact role name.
            #[must_use]
            pub fn name(&self) -> &str {
                self.descriptor.name()
            }

            #[doc = $contract_doc]
            #[must_use]
            pub fn contract_id(&self) -> &str {
                self.descriptor.contract_id()
            }

            /// Returns the declared media type.
            #[must_use]
            pub fn media_type(&self) -> &str {
                self.descriptor.media_type()
            }

            #[doc = $path_doc]
            #[must_use]
            pub fn path(&self) -> &str {
                self.descriptor.path()
            }
        }
    };
}

/// One immutable parsed input-artifact declaration awaiting semantic authentication.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ArtifactReference {
    descriptor: ArtifactDescriptor,
    byte_count: Box<str>,
    sha256: Box<str>,
}

delegate_artifact_descriptor!(
    ArtifactReference,
    "Returns the artifact contract identity.",
    "Returns the request-relative artifact path."
);

impl ArtifactReference {
    /// Owns one already parsed closed input-artifact record.
    #[must_use]
    pub const fn new(
        name: Box<str>,
        contract_id: Box<str>,
        media_type: Box<str>,
        path: Box<str>,
        byte_count: Box<str>,
        sha256: Box<str>,
    ) -> Self {
        Self {
            descriptor: ArtifactDescriptor::new(name, contract_id, media_type, path),
            byte_count,
            sha256,
        }
    }

    /// Returns the presented byte-count string.
    #[must_use]
    pub fn byte_count(&self) -> &str {
        &self.byte_count
    }

    /// Returns the presented artifact digest string.
    #[must_use]
    pub fn sha256(&self) -> &str {
        &self.sha256
    }
}

/// One immutable expected-output declaration.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct OutputDeclaration {
    descriptor: ArtifactDescriptor,
}

delegate_artifact_descriptor!(
    OutputDeclaration,
    "Returns the output contract identity.",
    "Returns the declared output path."
);

impl OutputDeclaration {
    /// Owns one already parsed closed expected-output record.
    #[must_use]
    pub const fn new(
        name: Box<str>,
        contract_id: Box<str>,
        media_type: Box<str>,
        path: Box<str>,
    ) -> Self {
        Self {
            descriptor: ArtifactDescriptor::new(name, contract_id, media_type, path),
        }
    }
}

/// Candidate fields used to construct one immutable request envelope.
#[derive(Clone, Debug)]
pub struct EngineRequestValues {
    /// Versioned engine-protocol identity.
    pub contract_id: Box<str>,
    /// Caller-provided request identity.
    pub request_id: Box<str>,
    /// Requested ordinary protocol verb.
    pub verb: Box<str>,
    /// Declared root for every expected output.
    pub output_directory: Box<str>,
    /// Exact requested execution identity.
    pub requested_execution: ExecutionConfiguration,
    /// Whether execution-identity substitution is permitted.
    pub allow_substitution: bool,
    /// Verb-specific configuration JSON.
    pub configuration: ProtocolJsonValue,
    /// Parsed input declarations awaiting later semantic and byte authentication.
    pub inputs: Box<[ArtifactReference]>,
    /// Ordered expected-output declarations.
    pub expected_outputs: Box<[OutputDeclaration]>,
}

/// One immutable closed executable-protocol request envelope.
#[derive(Clone, Debug)]
pub struct EngineRequest {
    values: EngineRequestValues,
}

impl EngineRequest {
    /// Returns whether the explicit requested or configured training recipe names FP16.
    /// This recognizes the dtype only; it does not select or admit any engine route.
    #[must_use]
    pub fn requests_fp16(&self) -> bool {
        self.requested_execution().requests_fp16()
            || self.configuration().object_members().is_some_and(|members| {
                members.iter().any(|(name, value)| {
                    name.as_ref() == "execution_configuration"
                        && value.object_members().is_some_and(|fields| {
                            fields.iter().any(|(field_name, field_value)| {
                                ["master_dtype", "compute_dtype", "accumulation_dtype", "storage_dtype"].contains(&field_name.as_ref())
                                    && matches!(field_value, ProtocolJsonValue::String(dtype) if dtype.as_ref() == "fp16")
                            })
                        })
                })
            })
    }

    /// Owns one already parsed closed request-envelope record.
    #[must_use]
    pub const fn new(values: EngineRequestValues) -> Self {
        Self { values }
    }

    /// Returns the protocol contract identity.
    #[must_use]
    pub fn contract_id(&self) -> &str {
        &self.values.contract_id
    }

    /// Returns the request identity.
    #[must_use]
    pub fn request_id(&self) -> &str {
        &self.values.request_id
    }

    /// Returns the requested ordinary verb.
    #[must_use]
    pub fn verb(&self) -> &str {
        &self.values.verb
    }

    /// Returns the declared output root.
    #[must_use]
    pub fn output_directory(&self) -> &str {
        &self.values.output_directory
    }

    /// Returns the exact requested execution identity.
    #[must_use]
    pub const fn requested_execution(&self) -> &ExecutionConfiguration {
        &self.values.requested_execution
    }

    /// Returns whether execution substitution was explicitly permitted.
    #[must_use]
    pub const fn allow_substitution(&self) -> bool {
        self.values.allow_substitution
    }

    /// Returns the verb-specific configuration JSON.
    #[must_use]
    pub const fn configuration(&self) -> &ProtocolJsonValue {
        &self.values.configuration
    }

    /// Returns parsed input declarations in request order.
    #[must_use]
    pub fn inputs(&self) -> &[ArtifactReference] {
        &self.values.inputs
    }

    /// Returns expected-output declarations in request order.
    #[must_use]
    pub fn expected_outputs(&self) -> &[OutputDeclaration] {
        &self.values.expected_outputs
    }
}

/// Creates a process-unique temporary directory under `std::env::temp_dir()` for test fixtures.
///
/// # Errors
/// Returns any filesystem error reported by [`std::fs::create_dir`].
#[cfg(all(any(test, feature = "test-support"), not(target_family = "wasm")))]
pub fn create_unique_temp_dir(prefix: &str) -> std::io::Result<std::path::PathBuf> {
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let path = std::env::temp_dir().join(format!(
        "{prefix}-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir(&path)?;
    Ok(path)
}
