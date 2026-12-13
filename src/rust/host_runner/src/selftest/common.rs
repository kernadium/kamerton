//! Actual family primitives and caller-owned initialization for authenticated common observations.
//! No route selection, numerical limit, complete-eight-row success or public report shape.

use kamerton_configuration::{AdmittedConfiguration, AuthenticatedInitializationInput};
use kamerton_contracts::v1::{
    CommonSelftestFixture, ProtocolJsonValue, decode_common_selftest_rows,
};
use kamerton_cryptography::sha256_hex;
use kamerton_determinism::{
    StrictNormalMath, convert_normal_word_pair as convert_word_pair, philox4x32_10,
};
use kamerton_dtypes::{
    direct_round_binary64_to_bfloat16_bits, direct_round_binary64_to_binary32_bits,
};

use kamerton_runner_support::RetainedCas;

use super::fixtures::{FixtureInventory, array, field, json, text};

/// Engine-supplied actual initializer; no route selection or expected answer is supplied.
pub type Initializer =
    fn(&AdmittedConfiguration, &AuthenticatedInitializationInput) -> Result<Vec<u8>, String>;

/// Failure from executing or verifying common selftest fixtures while preserving failure class.
#[derive(Debug, Eq, PartialEq)]
pub enum CommonExecutionError<EngineError> {
    /// Retained fixture lookup, container decoding, or admission failure.
    Io(String),
    /// Governed primitive evaluation or observation byte-identity failure.
    Failed(String),
    /// Engine-supplied parameter initializer failure.
    Engine(EngineError),
}

impl<EngineError: std::fmt::Display> std::fmt::Display for CommonExecutionError<EngineError> {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(message) | Self::Failed(message) => formatter.write_str(message),
            Self::Engine(error) => std::fmt::Display::fmt(error, formatter),
        }
    }
}

impl<EngineError: std::error::Error + 'static> std::error::Error
    for CommonExecutionError<EngineError>
{
}

impl<EngineError> From<String> for CommonExecutionError<EngineError> {
    fn from(message: String) -> Self {
        Self::Io(message)
    }
}

fn io_error<EngineError>(error: impl std::fmt::Display) -> CommonExecutionError<EngineError> {
    CommonExecutionError::Io(error.to_string())
}

/// Complete actual and independently retained primitive observation.
pub struct CommonObservation {
    /// Exact authenticated common row declaration.
    pub declaration: CommonSelftestFixture,
    /// Independently retained expected bytes.
    pub expected: Vec<u8>,
    /// Actual bytes returned by production primitives.
    pub observed: Vec<u8>,
}

/// Executes the four retained primitive KATs using the engine-supplied initialization operation.
///
/// # Errors
/// Refuses retained source identity/closure or an actual product operation failure.
pub fn execute(
    inventory: &FixtureInventory,
    initialize_parameters: Initializer,
) -> Result<Vec<CommonObservation>, String> {
    execute_with(
        &inventory.document,
        &inventory.artifacts,
        true,
        initialize_parameters,
    )
    .map_err(|error| error.to_string())
}

/// Executes the four retained primitive KATs against caller-owned CAS bytes and initializer.
///
/// # Errors
/// Refuses retained source identity/closure or an actual product operation failure.
pub fn execute_with<EngineError>(
    document: &ProtocolJsonValue,
    artifacts: &RetainedCas,
    strip_workload: bool,
    mut initialize_parameters: impl FnMut(
        &AdmittedConfiguration,
        &AuthenticatedInitializationInput,
    ) -> Result<Vec<u8>, EngineError>,
) -> Result<Vec<CommonObservation>, CommonExecutionError<EngineError>> {
    let rows = decode_common_selftest_rows(field(document, "common_rows")?).map_err(io_error)?;
    rows.into_iter()
        .map(|row| {
            let observed =
                execute_row_with(artifacts, &row, strip_workload, &mut initialize_parameters)?;
            let expected = artifacts.bytes(row.expected_sha256())?.to_vec();
            Ok(CommonObservation {
                declaration: row,
                expected,
                observed,
            })
        })
        .collect()
}

/// Executes one declared common selftest fixture against caller-owned CAS bytes and initializer.
///
/// # Errors
/// Refuses retained source identity/closure or an actual product operation failure.
pub fn execute_row_with<EngineError>(
    artifacts: &RetainedCas,
    row: &CommonSelftestFixture,
    strip_workload: bool,
    initialize_parameters: impl FnOnce(
        &AdmittedConfiguration,
        &AuthenticatedInitializationInput,
    ) -> Result<Vec<u8>, EngineError>,
) -> Result<Vec<u8>, CommonExecutionError<EngineError>> {
    let input = json(artifacts.bytes(row.input_sha256())?)?;
    match row.fixture_id() {
        "dtype_scalar_conversion_kat" => scalar(&input),
        "initialization_kat" => initialize(
            artifacts,
            &input,
            row.expected_sha256(),
            strip_workload,
            initialize_parameters,
        ),
        "normal_random_numbers_kat" => normal(artifacts, &input),
        "random_permutation_kat" => permutation(&input),
        _ => Err(CommonExecutionError::Io(
            "common fixture purpose is unregistered".into(),
        )),
    }
}

/// Compares one observed byte stream against its retained expected bytes and SHA-256 identity.
///
/// # Errors
/// Refuses empty or mismatched bytes as [`CommonExecutionError::Failed`].
pub fn compare_observation<EngineError>(
    fixture_id: &str,
    expected: &[u8],
    observed: &[u8],
    expected_sha256: &str,
) -> Result<(), CommonExecutionError<EngineError>> {
    if observed.is_empty() || expected != observed || sha256_hex(observed) != expected_sha256 {
        return Err(CommonExecutionError::Failed(format!(
            "common fixture {fixture_id} differs"
        )));
    }
    Ok(())
}

/// Requires every authenticated independent retained byte stream to match completely.
///
/// # Errors
/// Refuses missing or modified actual observations without altering expected bytes.
pub fn require_exact(
    inventory: &FixtureInventory,
    rows: &[CommonObservation],
) -> Result<(), String> {
    let declared = decode_common_selftest_rows(field(&inventory.document, "common_rows")?)
        .map_err(|error| error.to_string())?;
    require_exact_observations(rows, declared.len())?;
    for (row, expected) in rows.iter().zip(&declared) {
        if row.declaration.fixture_id() != expected.fixture_id()
            || row.declaration.input_sha256() != expected.input_sha256()
            || row.declaration.expected_sha256() != expected.expected_sha256()
        {
            return Err(format!(
                "common fixture {} differs",
                row.declaration.fixture_id()
            ));
        }
    }
    Ok(())
}

/// Requires an exact count of common observations to match their retained bytes and digests.
///
/// # Errors
/// Refuses wrong observation counts, empty bytes, or expected-answer mismatches.
pub fn require_exact_observations(
    rows: &[CommonObservation],
    expected_count: usize,
) -> Result<(), String> {
    if rows.len() != expected_count {
        return Err("common observation closure differs".into());
    }
    for row in rows {
        compare_observation::<std::convert::Infallible>(
            row.declaration.fixture_id(),
            &row.expected,
            &row.observed,
            row.declaration.expected_sha256(),
        )
        .map_err(|error| error.to_string())?;
    }
    Ok(())
}

fn scalar<EngineError>(
    input: &ProtocolJsonValue,
) -> Result<Vec<u8>, CommonExecutionError<EngineError>> {
    let mut routes = field(input, "routes")?
        .object_members()
        .ok_or_else(|| CommonExecutionError::Io("scalar fixture routes absent".into()))?
        .iter()
        .collect::<Vec<_>>();
    routes.sort_by(|left, right| left.0.cmp(&right.0));
    let mut observed = Vec::new();
    for (route, definition) in routes {
        for vector in array(field(definition, "vectors")?)? {
            let bits =
                u64::from_str_radix(text(field(vector, "source_bits")?)?, 16).map_err(io_error)?;
            let source = f64::from_bits(bits);
            match route.as_ref() {
                "fp64_to_bf16_direct_rne_v1" => observed.extend_from_slice(
                    &direct_round_binary64_to_bfloat16_bits(source).to_le_bytes(),
                ),
                "fp64_to_fp32_direct_rne_v1" => observed.extend_from_slice(
                    &direct_round_binary64_to_binary32_bits(source).to_le_bytes(),
                ),
                _ => {
                    return Err(CommonExecutionError::Io(
                        "scalar fixture route is unregistered".into(),
                    ));
                }
            }
        }
    }
    Ok(observed)
}

fn normal<EngineError>(
    artifacts: &RetainedCas,
    input: &ProtocolJsonValue,
) -> Result<Vec<u8>, CommonExecutionError<EngineError>> {
    artifacts.bytes(text(field(input, "strict_math_sha256")?)?)?;
    let mut math = StrictNormalMath::admit()
        .map_err(|error| CommonExecutionError::Failed(error.to_string()))?;
    let mut observed = Vec::new();
    for vector in array(field(input, "vectors")?)? {
        let value = convert_word_pair(
            word(field(vector, "first_word_bits")?)?,
            word(field(vector, "second_word_bits")?)?,
            &mut math,
        )
        .map_err(|error| CommonExecutionError::Failed(error.to_string()))?
        .ok_or_else(|| CommonExecutionError::Io("governed normal pair is not accepted".into()))?;
        observed.extend_from_slice(&value.to_bits().to_le_bytes());
    }
    Ok(observed)
}

fn permutation<EngineError>(
    input: &ProtocolJsonValue,
) -> Result<Vec<u8>, CommonExecutionError<EngineError>> {
    let mut observed = Vec::new();
    for vector in array(field(input, "vectors")?)? {
        let counter = words(field(vector, "counter_words")?)?;
        let key = words(field(vector, "key_words")?)?;
        for value in philox4x32_10(counter, key) {
            observed.extend_from_slice(&value.to_le_bytes());
        }
    }
    Ok(observed)
}

fn words<EngineError, const COUNT: usize>(
    value: &ProtocolJsonValue,
) -> Result<[u32; COUNT], CommonExecutionError<EngineError>> {
    array(value)?
        .iter()
        .map(word)
        .collect::<Result<Vec<_>, _>>()?
        .try_into()
        .map_err(|_| CommonExecutionError::Io("Philox fixture word count differs".into()))
}

fn word<EngineError>(value: &ProtocolJsonValue) -> Result<u32, CommonExecutionError<EngineError>> {
    u32::from_str_radix(text(value)?, 16).map_err(io_error)
}

fn initialize<EngineError>(
    artifacts: &RetainedCas,
    input: &ProtocolJsonValue,
    expected: &str,
    strip_workload: bool,
    initialize_parameters: impl FnOnce(
        &AdmittedConfiguration,
        &AuthenticatedInitializationInput,
    ) -> Result<Vec<u8>, EngineError>,
) -> Result<Vec<u8>, CommonExecutionError<EngineError>> {
    let bytes = artifacts.reference_bytes(field(input, "configuration")?)?;
    let configuration = initialization_configuration(bytes, strip_workload)?;
    let seed = artifacts.reference_bytes(field(input, "initialization_input")?)?;
    let seed = AuthenticatedInitializationInput::admit(
        seed,
        u64::try_from(seed.len()).map_err(io_error)?,
        &sha256_hex(seed),
    )
    .map_err(io_error)?;
    join_initialization_sources(artifacts, input, expected)?;
    initialize_parameters(&configuration, &seed).map_err(CommonExecutionError::Engine)
}

fn initialization_configuration<EngineError>(
    bytes: &[u8],
    strip_workload: bool,
) -> Result<AdmittedConfiguration, CommonExecutionError<EngineError>> {
    let original = AdmittedConfiguration::admit(
        bytes,
        u64::try_from(bytes.len()).map_err(io_error)?,
        &sha256_hex(bytes),
    )
    .map_err(io_error)?;
    if !strip_workload {
        return Ok(original);
    }
    // The retained case configuration is authenticated in full. The caller's initializer correctly
    // has no workload; remove only this request-owned batch/loss record, not model/optimizer,
    // execution or seed semantics. No expected values enter this production initialization.
    let value = json(&original.serialize().map_err(io_error)?)?;
    let mut members = value
        .object_members()
        .ok_or_else(|| CommonExecutionError::Io("initialization configuration absent".into()))?
        .to_vec();
    for (name, value) in &mut members {
        if name.as_ref() == "workload_configuration" {
            *value = ProtocolJsonValue::Null;
        }
    }
    let bytes = kamerton_contracts::v1::canonicalize_protocol_json(&ProtocolJsonValue::Object(
        members.into(),
    ))
    .map_err(io_error)?;
    AdmittedConfiguration::admit(
        &bytes,
        u64::try_from(bytes.len()).map_err(io_error)?,
        &sha256_hex(&bytes),
    )
    .map_err(io_error)
}

fn join_initialization_sources<EngineError>(
    artifacts: &RetainedCas,
    input: &ProtocolJsonValue,
    expected_parameters: &str,
) -> Result<(), CommonExecutionError<EngineError>> {
    let record = field(input, "source_initialization_record")?;
    artifacts.reference_bytes(record)?;
    let record_digest = text(field(record, "sha256")?)?;
    let manifests = array(field(input, "source_case_manifests")?)?;
    if manifests.len() != 2 {
        return Err(CommonExecutionError::Io(
            "initialization requires both retained numeric-mode manifests".into(),
        ));
    }
    for (reference, mode) in manifests.iter().zip(["bf16", "fp32"]) {
        let manifest = json(artifacts.reference_bytes(reference)?)?;
        if text(field(&manifest, "numeric_mode")?)? != mode {
            return Err(CommonExecutionError::Io(
                "initialization manifest numeric-mode order differs".into(),
            ));
        }
        let artifacts_list = array(field(&manifest, "artifacts")?)?;
        for (role, digest) in [
            ("initial_parameters", expected_parameters),
            ("initialization_record", record_digest),
        ] {
            let matching = artifacts_list
                .iter()
                .filter(|artifact| {
                    field(artifact, "role")
                        .and_then(text)
                        .is_ok_and(|actual| actual == role)
                })
                .collect::<Vec<_>>();
            if matching.len() != 1 || text(field(matching[0], "sha256")?)? != digest {
                return Err(CommonExecutionError::Io(
                    "initialization manifests disagree with common identities".into(),
                ));
            }
            artifacts.reference_bytes(matching[0])?;
        }
    }
    Ok(())
}
