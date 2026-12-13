//! Exact ordinary initialization record decoder; noncanonical or foreign shapes refuse.

use super::admission::parse_parameter_seed;
use super::canonical_json::CanonicalCursor;
use super::initialization_record::{
    INITIALIZATION_CONTRACT_ID, require_sha256, validate_reference,
};
use super::{ConfigurationError, InitializationRecord};
use kamerton_contracts::v1::ArtifactReference;

pub(super) fn decode(bytes: &[u8]) -> Result<InitializationRecord, ConfigurationError> {
    let versions = kamerton_contracts::v1::consumed_versions::for_record(
        kamerton_contracts::v1::consumed_versions::RecordMeaning::Initialization,
    )
    .and_then(|versions| versions.canonical_maps())
    .map_err(|_| ConfigurationError::Semantic("initialization meanings are unavailable"))?;
    let mut cursor = CanonicalCursor::new(bytes)?;
    cursor.expect(b"{\"contract_id\":")?;
    require_string(&mut cursor, INITIALIZATION_CONTRACT_ID)?;
    cursor.expect(b",\"file_format_versions\":")?;
    cursor.expect(&versions[1])?;
    cursor.expect(b",\"initial_state_tensorpack_or_null\":")?;
    let initial_state_tensorpack = if cursor.starts_with(b"null") {
        cursor.expect(b"null")?;
        None
    } else {
        Some(reference(
            &mut cursor,
            "initial_optimizer_state_tensorpack",
        )?)
    };
    cursor.expect(b",\"initializer_algorithm_id\":")?;
    require_string(
        &mut cursor,
        kamerton_contracts::v1::consumed_versions::spec_identity("initialization")
            .map_err(|_| ConfigurationError::Semantic("initialization meaning is unavailable"))?,
    )?;
    cursor.expect(b",\"model_sha256\":")?;
    let model_sha256 = cursor.string_value()?;
    require_sha256(&model_sha256)?;
    cursor.expect(b",\"parameter_generation_id\":")?;
    let parameter_generation_id = cursor.string_value()?;
    require_sha256(&parameter_generation_id)?;
    cursor.expect(b",\"parameter_seed\":")?;
    let parameter_seed = parse_parameter_seed(&cursor.string_value()?)?;
    cursor.expect(b",\"parameter_tensorpack\":")?;
    let parameter_tensorpack = reference(&mut cursor, "initial_parameters")?;
    cursor.expect(b",\"protocol_versions\":")?;
    cursor.expect(&versions[2])?;
    cursor.expect(b",\"spec_versions\":")?;
    cursor.expect(&versions[0])?;
    cursor.expect(b"}")?;
    if !cursor.finished() {
        return Err(ConfigurationError::Syntax(
            "initialization record has trailing bytes",
        ));
    }
    Ok(InitializationRecord {
        model_sha256,
        parameter_seed,
        parameter_tensorpack,
        parameter_generation_id,
        initial_state_tensorpack,
    })
}

fn require_string(
    cursor: &mut CanonicalCursor<'_>,
    expected: &str,
) -> Result<(), ConfigurationError> {
    if cursor.string_value()? != expected {
        return Err(ConfigurationError::Semantic(
            "initialization record identity is unsupported",
        ));
    }
    Ok(())
}

fn reference(
    cursor: &mut CanonicalCursor<'_>,
    expected_name: &str,
) -> Result<ArtifactReference, ConfigurationError> {
    cursor.expect(b"{\"byte_count\":")?;
    let byte_count = cursor.string_value()?;
    cursor.expect(b",\"contract_id\":")?;
    let contract_id = cursor.string_value()?;
    cursor.expect(b",\"media_type\":")?;
    let media_type = cursor.string_value()?;
    cursor.expect(b",\"name\":")?;
    let name = cursor.string_value()?;
    cursor.expect(b",\"path\":")?;
    let path = cursor.string_value()?;
    cursor.expect(b",\"sha256\":")?;
    let sha256 = cursor.string_value()?;
    cursor.expect(b"}")?;
    let reference = ArtifactReference::new(
        name.into(),
        contract_id.into(),
        media_type.into(),
        path.into(),
        byte_count.into(),
        sha256.into(),
    );
    validate_reference(&reference, expected_name)?;
    Ok(reference)
}
