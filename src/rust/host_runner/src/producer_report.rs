//! Shared authenticated producer-report envelope and state evidence joins.

use super::operation_error::OperationFailure;
use super::report_value::{array, closed, digest, field, reference, text};
use kamerton_contracts::v1::{ArtifactReference, EngineRequest, ProtocolJsonValue};

/// Admits the exact successful ordinary report envelope and optional exact consumer execution.
pub fn report_envelope(
    report: &ProtocolJsonValue,
    request: Option<&EngineRequest>,
) -> Result<(), OperationFailure> {
    closed(
        report,
        &[
            "contract_id",
            "request_id",
            "request_sha256",
            "verb",
            "status",
            "exit_code",
            "requested_execution",
            "resolved_execution",
            "inputs",
            "outputs",
            "refusal",
            "error",
            "capabilities",
            "provenance",
        ],
    )?;
    let contract = text(field(report, "contract_id")?)?;
    if contract != kamerton_contracts::v1::ENGINE_PROTOCOL_CONTRACT_ID {
        return Err(OperationFailure::io(
            "producer report contract version is unsupported",
        ));
    }
    let status = text(field(report, "status")?)?;
    let ProtocolJsonValue::Number(exit_code) = field(report, "exit_code")? else {
        return Err(OperationFailure::io("producer exit code is not numeric"));
    };
    let exit_code = exit_code.parse::<i32>().map_err(OperationFailure::io)?;
    if status != "success"
        || exit_code != 0
        || ["refusal", "error", "capabilities"]
            .iter()
            .any(|name| field(report, name).is_ok_and(|value| value != &ProtocolJsonValue::Null))
    {
        return Err(OperationFailure::usage("producer report is not successful"));
    }
    validate_request_identity(report)?;
    for name in ["requested_execution", "resolved_execution"] {
        let execution =
            kamerton_contracts::v1::request_schema::parse_execution(field(report, name)?.clone())
                .map_err(OperationFailure::io)?;
        if request.is_some_and(|request| &execution != request.requested_execution()) {
            return Err(OperationFailure::usage(
                "gradient producer execution differs",
            ));
        }
    }
    Ok(())
}

fn validate_request_identity(report: &ProtocolJsonValue) -> Result<(), OperationFailure> {
    let identity = text(field(report, "request_id")?)?;
    if identity.is_empty()
        || !identity
            .bytes()
            .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || b"_-".contains(&byte))
    {
        return Err(OperationFailure::io("producer request identity invalid"));
    }
    digest(field(report, "request_sha256")?)?;
    Ok(())
}

/// Authenticates the unchanged closed update content/count/ordered-chain evidence.
pub fn validate_update(
    provenance: &ProtocolJsonValue,
    verb: &str,
    inputs: &[ArtifactReference],
    outputs: &[ArtifactReference],
) -> Result<(), OperationFailure> {
    let update = field(provenance, "update_evidence")?;
    let source = field(provenance, "source_state_configuration_sha256")?;
    if !["train-step", "train", "apply-optimizer"].contains(&verb) {
        if update != &ProtocolJsonValue::Null || source != &ProtocolJsonValue::Null {
            return Err(OperationFailure::io(
                "backward producer carries update provenance",
            ));
        }
        return Ok(());
    }
    digest(source)?;
    closed(
        update,
        &["before", "after", "freeze_selection_artifact_identity"],
    )?;
    super::report_value::require_content(
        field(update, "freeze_selection_artifact_identity")?,
        find(inputs, "freeze_selection")?,
        "producer freeze provenance differs",
    )?;
    let before = validate_state_side(field(update, "before")?, inputs, false)?;
    let after = validate_state_side(field(update, "after")?, outputs, true)?;
    if digest(field(field(update, "before")?, "parameter_generation_id")?)?
        == digest(field(field(update, "after")?, "parameter_generation_id")?)?
    {
        return Err(OperationFailure::usage(
            "producer generation did not advance",
        ));
    }
    let steps = array(field(provenance, "train_steps")?)?;
    let advance = if verb == "train" {
        super::producer_train::validate(steps, update, inputs)?
    } else {
        if !steps.is_empty() {
            return Err(OperationFailure::io("non-train producer has step evidence"));
        }
        1
    };
    if before.checked_add(advance) != Some(after) {
        return Err(OperationFailure::usage(
            "producer update count does not match executed steps",
        ));
    }
    Ok(())
}

fn validate_state_side(
    value: &ProtocolJsonValue,
    artifacts: &[ArtifactReference],
    next: bool,
) -> Result<u64, OperationFailure> {
    closed(
        value,
        &[
            "parameters",
            "optimizer_state",
            "optimizer_state_tensorpack",
            "neuron_reset_ledger",
            "parameter_generation_id",
            "update_count",
        ],
    )?;
    digest(field(value, "parameter_generation_id")?)?;
    for role in [
        "parameters",
        "optimizer_state",
        "optimizer_state_tensorpack",
        "neuron_reset_ledger",
    ] {
        let name = if next {
            format!("next_{role}")
        } else {
            role.to_owned()
        };
        super::report_value::require_content(
            field(value, role)?,
            find(artifacts, &name)?,
            "producer update artifact differs",
        )?;
    }
    parse_count(field(value, "update_count")?)
}

fn parse_count(value: &ProtocolJsonValue) -> Result<u64, OperationFailure> {
    let count = text(value)?;
    let parsed = count.parse::<u64>().map_err(OperationFailure::io)?;
    if parsed.to_string() != count {
        return Err(OperationFailure::io("producer count is not canonical"));
    }
    Ok(parsed)
}

/// Decodes a complete canonical artifact list and refuses duplicate logical roles.
pub fn artifacts(value: &ProtocolJsonValue) -> Result<Vec<ArtifactReference>, OperationFailure> {
    let values = array(value)?
        .iter()
        .map(reference)
        .collect::<Result<Vec<_>, _>>()?;
    for (index, value) in values.iter().enumerate() {
        if values[..index]
            .iter()
            .any(|earlier| earlier.name() == value.name())
        {
            return Err(OperationFailure::io("duplicate producer artifact role"));
        }
    }
    Ok(values)
}

/// Borrows one required artifact role.
pub fn find<'artifact>(
    values: &'artifact [ArtifactReference],
    name: &str,
) -> Result<&'artifact ArtifactReference, OperationFailure> {
    values
        .iter()
        .find(|value| value.name() == name)
        .ok_or_else(|| OperationFailure::usage("producer artifact role absent"))
}

/// Engine-owned expectations for validating a Rust snapshot producer-identity object.
#[derive(Clone, Copy, Debug)]
pub struct RustProducerIdentityExpectation<'a> {
    /// Expected `family_id` string.
    pub family_id: &'a str,
    /// Expected `engine_id` string.
    pub engine_id: &'a str,
    /// Expected `registered` boolean.
    pub registered: bool,
    /// Required crate `Cargo.toml` path present in `source.roots`.
    pub manifest_path: &'a str,
    /// Expected executable name in `build_artifacts`.
    pub binary_artifact_name: &'a str,
}

/// Validates a closed Rust snapshot producer-identity JSON object against engine expectations.
///
/// # Errors
/// Returns usage or I/O [`OperationFailure`] on any missing, extra, or mismatched identity field.
pub fn validate_rust_producer_identity(
    value: &ProtocolJsonValue,
    expected: RustProducerIdentityExpectation<'_>,
) -> Result<(), OperationFailure> {
    use kamerton_contracts::v1::{
        canonicalize_protocol_json,
        snapshot_json::{object, string},
    };
    closed(
        value,
        &[
            "implementation",
            "source",
            "toolchain",
            "dependency_locks",
            "build_artifacts",
        ],
    )?;
    let expected_impl = object(vec![
        ("projection_id", string("rust")),
        ("family_id", string(expected.family_id)),
        ("engine_id", string(expected.engine_id)),
        (
            "registered",
            ProtocolJsonValue::Boolean(expected.registered),
        ),
    ]);
    let actual_bytes = canonicalize_protocol_json(field(value, "implementation")?)
        .map_err(OperationFailure::io)?;
    let expected_bytes =
        canonicalize_protocol_json(&expected_impl).map_err(OperationFailure::io)?;
    if actual_bytes != expected_bytes {
        return Err(OperationFailure::usage(
            "producer implementation differs from expected Rust execution",
        ));
    }
    let source = field(value, "source")?;
    closed(source, &["commit", "tree", "roots"])?;
    if !kamerton_runner_support::is_source_record(source)
        || !array(field(source, "roots")?)?
            .iter()
            .any(|path| path == &string(expected.manifest_path))
    {
        return Err(OperationFailure::usage(
            "producer configured source paths differ",
        ));
    }
    validate_rustc_toolchain(field(value, "toolchain")?)?;
    validate_producer_file(field(value, "dependency_locks")?, "src/rust/Cargo.lock")?;
    validate_producer_file(
        field(value, "build_artifacts")?,
        expected.binary_artifact_name,
    )
}

fn validate_rustc_toolchain(value: &ProtocolJsonValue) -> Result<(), OperationFailure> {
    let entries = array(value)?;
    if entries.len() != 1 {
        return Err(OperationFailure::io(
            "one compiler toolchain identity required",
        ));
    }
    closed(&entries[0], &["name", "version"])?;
    if text(field(&entries[0], "name")?)? != "rustc"
        || text(field(&entries[0], "version")?)?.is_empty()
    {
        return Err(OperationFailure::io("producer compiler identity invalid"));
    }
    Ok(())
}

fn validate_producer_file(
    value: &ProtocolJsonValue,
    expected_path: &str,
) -> Result<(), OperationFailure> {
    closed(value, &["files", "absence_reason"])?;
    let entries = array(field(value, "files")?)?;
    if entries.len() != 1 || field(value, "absence_reason")? != &ProtocolJsonValue::Null {
        return Err(OperationFailure::io("producer file identity absent"));
    }
    closed(&entries[0], &["path", "sha256"])?;
    if text(field(&entries[0], "path")?)? != expected_path {
        return Err(OperationFailure::io("producer file identity path invalid"));
    }
    digest(field(&entries[0], "sha256")?)?;
    Ok(())
}
