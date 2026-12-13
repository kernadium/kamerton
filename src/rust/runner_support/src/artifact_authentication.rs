//! Exact pre-execution authentication for declared input artifacts and producer bytes.

use std::{
    collections::BTreeMap,
    fs::{self, File},
    io::{self, Read},
    path::Path,
};

use kamerton_contracts::v1::{ArtifactReference, EngineRequest, canonicalize_protocol_json};
use kamerton_cryptography::{
    Sha256, is_lowercase_sha256_hex, sha256_hex, sha256_hex_eq_constant_time,
};

use super::{artifact_publication_path, artifact_report_binding};

// contract: the original whole-file capture bound for JSON controls and every input without an
// engine-admitted shape allowance; raising it would let any declared role allocate that much.
const MAXIMUM_CAPTURED_INPUT_BYTE_COUNT: u64 = 16 * 1024 * 1024;
const TENSORPACK_CONTRACT_ID: &str = "kamerton:tensorpack:1.0";
const TENSORPACK_MEDIA_TYPE: &str = "application/vnd.kamerton.tensorpack.v1";

/// An input or executing binary could not be authenticated exactly.
#[derive(Clone, Copy, Debug)]
pub struct ArtifactAuthenticationError;

/// Engine-admitted, shape-derived TensorPack allowances; every other capture stays bounded.
/// This is an internal composition value, never a request field or environment override.
#[derive(Default)]
pub struct InputCapturePolicy {
    configuration_sha256: Option<String>,
    verb: Option<String>,
    tensor_allowances: BTreeMap<String, u64>,
}

impl InputCapturePolicy {
    /// Binds a checked model-derived TensorPack allowance to this exact forward configuration.
    /// The caller first admits the engine route, current configuration and forward roles/control.
    /// # Errors
    /// Refuses another verb, missing/repeated parameters, wrong schema or a shape-budget overrun.
    pub fn forward_parameters(
        request: &EngineRequest,
        maximum_byte_count: u64,
    ) -> Result<Self, ArtifactAuthenticationError> {
        Self::forward_configuration(request)?.with_forward_tensor(
            request,
            "parameters",
            maximum_byte_count,
        )
    }

    /// Binds this exact forward configuration without granting any allowance yet.
    /// # Errors
    /// Refuses another verb or a configuration without canonical protocol JSON.
    pub fn forward_configuration(
        request: &EngineRequest,
    ) -> Result<Self, ArtifactAuthenticationError> {
        if request.verb() != "forward" {
            return Err(ArtifactAuthenticationError);
        }
        Self::request_configuration(request)
    }

    /// Binds this exact request configuration without granting any allowance yet.
    /// # Errors
    /// Refuses a configuration without canonical protocol JSON.
    pub fn request_configuration(
        request: &EngineRequest,
    ) -> Result<Self, ArtifactAuthenticationError> {
        let configuration = canonicalize_protocol_json(request.configuration())
            .map_err(|_| ArtifactAuthenticationError)?;
        Ok(Self {
            configuration_sha256: Some(sha256_hex(&configuration)),
            verb: Some(request.verb().to_owned()),
            tensor_allowances: BTreeMap::new(),
        })
    }

    /// Admits one TensorPack role up to the extent its declared shape implies.
    /// The caller derives the extent from the admitted model, workload batch and element type.
    /// # Errors
    /// Refuses an unbound policy, a repeated allowance, a missing/repeated or non-TensorPack
    /// declaration, and a declared byte count above the allowance.
    pub fn with_tensor(
        mut self,
        request: &EngineRequest,
        role: &str,
        maximum_byte_count: u64,
    ) -> Result<Self, ArtifactAuthenticationError> {
        let mut declared = request.inputs().iter().filter(|input| input.name() == role);
        let (Some(declared), None) = (declared.next(), declared.next()) else {
            return Err(ArtifactAuthenticationError);
        };
        if self.configuration_sha256.is_none() || !is_tensorpack(declared) {
            return Err(ArtifactAuthenticationError);
        }
        // Small captures retain their original law and downstream TensorPack failure classes.
        let maximum = maximum_byte_count.max(MAXIMUM_CAPTURED_INPUT_BYTE_COUNT);
        if declared_extent(declared)? > maximum
            || self
                .tensor_allowances
                .insert(role.to_owned(), maximum)
                .is_some()
        {
            return Err(ArtifactAuthenticationError);
        }
        Ok(self)
    }

    /// Admits one forward TensorPack role up to the extent its declared shape implies.
    /// The caller derives the extent from the admitted model, workload batch and element type.
    /// # Errors
    /// Refuses an unbound policy, a repeated allowance, a missing/repeated or non-TensorPack
    /// declaration, and a declared byte count above the allowance.
    pub fn with_forward_tensor(
        self,
        request: &EngineRequest,
        role: &str,
        maximum_byte_count: u64,
    ) -> Result<Self, ArtifactAuthenticationError> {
        self.with_tensor(request, role, maximum_byte_count)
    }

    fn validate(&self, request: &EngineRequest) -> Result<(), ArtifactAuthenticationError> {
        if let Some(configuration_digest) = &self.configuration_sha256 {
            let configuration = canonicalize_protocol_json(request.configuration())
                .map_err(|_| ArtifactAuthenticationError)?;
            if let Some(expected_verb) = &self.verb
                && request.verb() != expected_verb
            {
                return Err(ArtifactAuthenticationError);
            }
            if !sha256_hex_eq_constant_time(configuration_digest, &sha256_hex(&configuration)) {
                return Err(ArtifactAuthenticationError);
            }
        }
        Ok(())
    }

    /// Returns the maximum allowed byte count for this input reference under the policy.
    #[must_use]
    pub fn maximum(&self, input: &ArtifactReference) -> u64 {
        if is_tensorpack(input)
            && let Some(maximum) = self.tensor_allowances.get(input.name())
        {
            return *maximum;
        }
        MAXIMUM_CAPTURED_INPUT_BYTE_COUNT
    }
}

fn is_tensorpack(input: &ArtifactReference) -> bool {
    input.contract_id() == TENSORPACK_CONTRACT_ID && input.media_type() == TENSORPACK_MEDIA_TYPE
}

/// Immutable captured bytes of the explicitly requested input roles.
pub struct AuthenticatedInputs {
    values: Vec<AuthenticatedInput>,
}

impl AuthenticatedInputs {
    /// Returns authenticated captured bytes of one role, if it was requested.
    #[must_use]
    pub fn bytes(&self, name: &str) -> Option<&[u8]> {
        self.values
            .iter()
            .find(|value| value.name == name)
            .map(|value| value.bytes.as_slice())
    }
}

struct AuthenticatedInput {
    name: String,
    bytes: Vec<u8>,
}

/// Authenticates every declared input and captures only the requested roles.
///
/// # Errors
/// Refuses unsafe paths, wrong extents/digests, missing roles or an exceeded capture bound.
pub fn authenticate_inputs(
    request_path: &Path,
    request: &EngineRequest,
    capture_names: &[&str],
) -> Result<AuthenticatedInputs, ArtifactAuthenticationError> {
    authenticate_inputs_with_policy(
        request_path,
        request,
        capture_names,
        &InputCapturePolicy::default(),
    )
}

/// Captures declared files under the engine's already admitted per-request parameter policy.
/// # Errors
/// Preserves all ordinary path, extent, digest and capture checks; a stale policy also refuses.
pub fn authenticate_inputs_with_policy(
    request_path: &Path,
    request: &EngineRequest,
    capture_names: &[&str],
    policy: &InputCapturePolicy,
) -> Result<AuthenticatedInputs, ArtifactAuthenticationError> {
    policy.validate(request)?;
    let request_directory = artifact_publication_path::request_directory(request_path)
        .map_err(|_| ArtifactAuthenticationError)?;
    let mut captured = Vec::new();
    for input in request.inputs() {
        let capture = capture_names.contains(&input.name());
        let bytes =
            authenticate_reference(&request_directory, input, capture, policy.maximum(input))?;
        if let Some(bytes) = bytes {
            captured.push(AuthenticatedInput {
                name: input.name().to_owned(),
                bytes,
            });
        }
    }
    if captured.len() != capture_names.len() {
        return Err(ArtifactAuthenticationError);
    }
    Ok(AuthenticatedInputs { values: captured })
}

/// Authenticates every declared input against caller-supplied bytes and captures the requested roles.
///
/// This is the file route's extent, digest and capture law for hosts without a file system:
/// no path is resolved and no file is opened. The supplied set must name every
/// declared input exactly once and nothing else, so no undeclared byte is ever admitted.
///
/// # Errors
/// Refuses missing, repeated or undeclared supplied roles, wrong extents or digests, missing
/// capture roles or an exceeded capture bound.
pub fn authenticate_memory_inputs(
    request: &EngineRequest,
    supplied: &[(&str, &[u8])],
    capture_names: &[&str],
) -> Result<AuthenticatedInputs, ArtifactAuthenticationError> {
    authenticate_memory_inputs_with_policy(
        request,
        supplied,
        capture_names,
        &InputCapturePolicy::default(),
    )
}

/// Applies the identical admitted parameter policy to hosts without filesystem services.
/// # Errors
/// Preserves exact supplied-role, extent, digest and default capture bounds, including stale policy refusal.
pub fn authenticate_memory_inputs_with_policy(
    request: &EngineRequest,
    supplied: &[(&str, &[u8])],
    capture_names: &[&str],
    policy: &InputCapturePolicy,
) -> Result<AuthenticatedInputs, ArtifactAuthenticationError> {
    policy.validate(request)?;
    if supplied.len() != request.inputs().len() {
        return Err(ArtifactAuthenticationError);
    }
    let mut captured = Vec::new();
    for input in request.inputs() {
        let mut matching = supplied.iter().filter(|(name, _)| *name == input.name());
        let (Some((_, bytes)), None) = (matching.next(), matching.next()) else {
            return Err(ArtifactAuthenticationError);
        };
        let capture = capture_names.contains(&input.name());
        authenticate_memory_reference(input, bytes, capture.then(|| policy.maximum(input)))?;
        if capture {
            let mut owned = Vec::new();
            owned
                .try_reserve_exact(bytes.len())
                .map_err(|_| ArtifactAuthenticationError)?;
            owned.extend_from_slice(bytes);
            captured.push(AuthenticatedInput {
                name: input.name().to_owned(),
                bytes: owned,
            });
        }
    }
    if captured.len() != capture_names.len() {
        return Err(ArtifactAuthenticationError);
    }
    Ok(AuthenticatedInputs { values: captured })
}

/// Authenticates one borrowed memory control before any other supplied bytes are consumed.
/// # Errors
/// Preserves the single-control file route's declared extent, digest and 16 MiB bound.
pub fn authenticate_memory_input(
    input: &ArtifactReference,
    bytes: &[u8],
) -> Result<(), ArtifactAuthenticationError> {
    authenticate_memory_reference(input, bytes, Some(MAXIMUM_CAPTURED_INPUT_BYTE_COUNT))
}

fn authenticate_memory_reference(
    input: &ArtifactReference,
    bytes: &[u8],
    maximum: Option<u64>,
) -> Result<(), ArtifactAuthenticationError> {
    let expected_count = declared_extent(input)?;
    if u64::try_from(bytes.len()).map_err(|_| ArtifactAuthenticationError)? != expected_count
        || maximum.is_some_and(|maximum| expected_count > maximum)
        || !sha256_hex_eq_constant_time(input.sha256(), &sha256_hex(bytes))
    {
        return Err(ArtifactAuthenticationError);
    }
    Ok(())
}

/// Authenticates one declared control without reading any other input file.
///
/// # Errors
/// Uses the same path, byte-count, digest and capture guards as complete input authentication.
pub fn authenticate_input(
    request_path: &Path,
    input: &ArtifactReference,
) -> Result<Vec<u8>, ArtifactAuthenticationError> {
    let directory = artifact_publication_path::request_directory(request_path)
        .map_err(|_| ArtifactAuthenticationError)?;
    authenticate_reference(&directory, input, true, MAXIMUM_CAPTURED_INPUT_BYTE_COUNT)?
        .ok_or(ArtifactAuthenticationError)
}

fn authenticate_reference(
    directory: &Path,
    input: &ArtifactReference,
    capture: bool,
    maximum_byte_count: u64,
) -> Result<Option<Vec<u8>>, ArtifactAuthenticationError> {
    let expected_count = declared_extent(input)?;
    let path = artifact_publication_path::resolve_declared_path(directory, input.path())
        .map_err(|_| ArtifactAuthenticationError)?;
    artifact_publication_path::reject_symlink_ancestors(&path)
        .map_err(|_| ArtifactAuthenticationError)?;
    let metadata = fs::symlink_metadata(&path).map_err(|_| ArtifactAuthenticationError)?;
    if !metadata.is_file() || metadata.file_type().is_symlink() || metadata.len() != expected_count
    {
        return Err(ArtifactAuthenticationError);
    }
    let (observed, bytes) =
        authenticate_exact_file(&path, expected_count, capture, maximum_byte_count)?;
    if !sha256_hex_eq_constant_time(input.sha256(), &observed) {
        return Err(ArtifactAuthenticationError);
    }
    Ok(bytes)
}

/// Returns the declared byte count after both declared identity fields are well formed.
fn declared_extent(input: &ArtifactReference) -> Result<u64, ArtifactAuthenticationError> {
    let expected_count = artifact_report_binding::parse_byte_count(input.byte_count())
        .ok_or(ArtifactAuthenticationError)?;
    if !is_lowercase_sha256_hex(input.sha256()) {
        return Err(ArtifactAuthenticationError);
    }
    Ok(expected_count)
}

/// Authenticates the exact bytes of the current executable.
///
/// # Errors
/// Refuses missing, empty or unreadable executable bytes.
pub fn producer_identity() -> Result<String, ArtifactAuthenticationError> {
    let path = std::env::current_exe().map_err(|_| ArtifactAuthenticationError)?;
    let metadata = fs::metadata(&path).map_err(|_| ArtifactAuthenticationError)?;
    if !metadata.is_file() || metadata.len() == 0 {
        return Err(ArtifactAuthenticationError);
    }
    digest_exact_file(&path, metadata.len())
}

fn digest_exact_file(
    path: &Path,
    expected_count: u64,
) -> Result<String, ArtifactAuthenticationError> {
    authenticate_exact_file(
        path,
        expected_count,
        false,
        MAXIMUM_CAPTURED_INPUT_BYTE_COUNT,
    )
    .map(|(digest, _)| digest)
}

fn authenticate_exact_file(
    path: &Path,
    expected_count: u64,
    capture: bool,
    maximum_byte_count: u64,
) -> Result<(String, Option<Vec<u8>>), ArtifactAuthenticationError> {
    let mut file = File::open(path).map_err(|_| ArtifactAuthenticationError)?;
    let mut digest = Sha256::new();
    let mut observed_count = 0_u64;
    let mut bytes = if capture {
        if expected_count > maximum_byte_count {
            return Err(ArtifactAuthenticationError);
        }
        let capacity = usize::try_from(expected_count).map_err(|_| ArtifactAuthenticationError)?;
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(capacity)
            .map_err(|_| ArtifactAuthenticationError)?;
        Some(bytes)
    } else {
        None
    };
    let mut buffer = [0_u8; 16 * 1024];
    loop {
        let count = read_retry(&mut file, &mut buffer)?;
        if count == 0 {
            break;
        }
        observed_count = observed_count
            .checked_add(u64::try_from(count).map_err(|_| ArtifactAuthenticationError)?)
            .ok_or(ArtifactAuthenticationError)?;
        if observed_count > expected_count {
            return Err(ArtifactAuthenticationError);
        }
        digest.update(&buffer[..count]);
        if let Some(bytes) = &mut bytes {
            bytes.extend_from_slice(&buffer[..count]);
        }
    }
    if observed_count != expected_count {
        return Err(ArtifactAuthenticationError);
    }
    Ok((digest.finalize_hex(), bytes))
}

fn read_retry(file: &mut File, buffer: &mut [u8]) -> Result<usize, ArtifactAuthenticationError> {
    loop {
        match file.read(buffer) {
            Ok(count) => return Ok(count),
            Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
            Err(_) => return Err(ArtifactAuthenticationError),
        }
    }
}
