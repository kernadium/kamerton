//! Generator inputs and consumer-owned semantic admission.

use super::{ProtocolJsonValue, snapshot_json::field};

/// Validates generator metadata after artifact-byte authentication.
///
/// # Errors
/// Refuses malformed generator/input names or incompatible consumed meanings.
pub fn verify_generation_identity(
    generation: &ProtocolJsonValue,
    engine: &str,
) -> Result<(), String> {
    let fields = [
        "canonical_numerics_id",
        "generator_id",
        "input_files",
        "spec_versions",
        "file_format_versions",
        "protocol_versions",
    ];
    if generation.object_members().map(<[_]>::len) != Some(fields.len())
        || fields.iter().any(|name| field(generation, name).is_none())
    {
        return Err("generation identity fields differ; Why: the current provenance schema is closed; Fix: regenerate the artifact with the current generator and required fields Non-waivable: do not forge provenance or bypass admission; regenerate valid metadata from the actual inputs.".into());
    }
    super::consumed_versions::verify_generation(generation, engine).map_err(|error| {
        format!("{error}; Why: producer meanings must agree with the consumer's used meanings; Fix: use compatible generated artifacts, not edited version tags. Non-waivable: do not forge provenance or bypass semantic admission")
    })?;
    for name in ["canonical_numerics_id", "generator_id"] {
        let Some(ProtocolJsonValue::String(value)) = field(generation, name) else {
            return Err("generation identifier malformed; Why: generator and numerics IDs must be lowercase semantic names; Fix: regenerate provenance with valid generator_id and canonical_numerics_id values Non-waivable: do not forge provenance or bypass admission; regenerate valid metadata from the actual inputs.".into());
        };
        if !value.as_bytes().first().is_some_and(u8::is_ascii_lowercase)
            && !value.as_bytes().first().is_some_and(u8::is_ascii_digit)
            || !value.bytes().all(|byte| {
                byte.is_ascii_lowercase() || byte.is_ascii_digit() || b"_.-".contains(&byte)
            })
        {
            return Err("generation identifier malformed; Why: generator and numerics IDs must be lowercase semantic names; Fix: regenerate provenance with valid generator_id and canonical_numerics_id values Non-waivable: do not forge provenance or bypass admission; regenerate valid metadata from the actual inputs.".into());
        }
    }
    validate_input_files(field(generation, "input_files").as_ref())
}

pub(crate) fn validate_input_files(value: Option<&ProtocolJsonValue>) -> Result<(), String> {
    let Some(ProtocolJsonValue::Array(inputs)) = value else {
        return Err("generator input files must be an array; Why: input_files records the actual generator inputs; Fix: regenerate provenance with a nonempty array of relative filenames Non-waivable: do not forge provenance or bypass admission; regenerate valid metadata from the actual inputs.".into());
    };
    if inputs.is_empty() {
        return Err("generator input files must not be empty; Why: provenance must identify the actual generator inputs; Fix: regenerate the artifact from its recorded ordinary input files Non-waivable: do not forge provenance or bypass admission; regenerate valid metadata from the actual inputs.".into());
    }
    let mut previous: Option<&str> = None;
    for input in inputs {
        let ProtocolJsonValue::String(value) = input else {
            return Err("generator input filename malformed; Why: every input_files entry must be a relative text filename; Fix: regenerate provenance without nontext or malformed input entries Non-waivable: do not forge provenance or bypass admission; regenerate valid metadata from the actual inputs.".into());
        };
        if value.contains(['\\', '\0'])
            || value
                .split('/')
                .any(|part| part.is_empty() || part == "." || part == "..")
            || previous.is_some_and(|before| before >= value.as_ref())
        {
            return Err(
                "generator input files must be canonical relative paths, sorted and unique; Why: ambiguous or repeated names cannot identify actual inputs; Fix: regenerate provenance using canonical relative filenames in unique sorted order Non-waivable: do not forge provenance or bypass admission; regenerate valid metadata from the actual inputs.".into(),
            );
        }
        previous = Some(value);
    }
    Ok(())
}

#[cfg(test)]
#[path = "when_current_generation_is_admitted_tests.rs"]
mod when_current_generation_is_admitted_tests;
