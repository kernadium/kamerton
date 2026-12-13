//! Exact request, outcome, and output-evidence binding before byte publication.

use kamerton_contracts::v1::{
    ArtifactReference, CAPABILITY_REFUSED_EXIT_CODE, CAPABILITY_REFUSED_STATUS, CapabilitiesResult,
    CapabilityEvidenceReference, CapabilityFactSlot, EngineReport, FAILED_EXIT_CODE, FAILED_STATUS,
    IO_OR_FORMAT_ERROR_EXIT_CODE, IO_OR_FORMAT_ERROR_STATUS, NON_FINITE_EXIT_CODE,
    NON_FINITE_STATUS, OPERATION_NOT_IMPLEMENTED_REASON_CODE, SUCCESS_EXIT_CODE, SUCCESS_STATUS,
    USAGE_OR_CONFIGURATION_ERROR_EXIT_CODE, USAGE_OR_CONFIGURATION_ERROR_STATUS,
};

use super::{
    ArtifactPublicationError, ArtifactPublicationErrorCode, ArtifactPublicationPlan,
    ArtifactPublicationSource, PublicationEngineBinding,
};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum ReportClassification {
    Success,
    Failed,
    UsageOrConfigurationError,
    NonFinite,
    IoOrFormatError,
    CapabilityRefused,
}

pub(super) fn validate_report(
    plan: &ArtifactPublicationPlan,
    report: &EngineReport,
    sources: &[ArtifactPublicationSource<'_>],
    engine: PublicationEngineBinding<'_>,
) -> Result<ReportClassification, ArtifactPublicationError> {
    let classification = classify(report)?;
    validate_request_binding(plan, report, classification, engine.1)?;
    validate_primary_payload(report, classification)?;
    validate_operation_failure(report, classification, engine.0)?;
    validate_output_set(plan, report, sources, classification)?;
    validate_capability_payload(report, classification)?;
    Ok(classification)
}

fn validate_request_binding(
    plan: &ArtifactPublicationPlan,
    report: &EngineReport,
    classification: ReportClassification,
    admits_execution: fn(&kamerton_contracts::v1::ExecutionConfiguration) -> bool,
) -> Result<(), ArtifactPublicationError> {
    let inputs_match = report.inputs() == plan.inputs()
        || (matches!(
            classification,
            ReportClassification::UsageOrConfigurationError | ReportClassification::IoOrFormatError
        ) && report.inputs().is_empty());
    if !report_identity_matches(plan, report) || !inputs_match {
        return Err(mismatch(
            "report identity does not match its authenticated request plan",
        ));
    }
    if !admits_execution(report.resolved_execution()) {
        return Err(mismatch("report resolved execution is not registered"));
    }
    if classification != ReportClassification::UsageOrConfigurationError
        && report.resolved_execution() != plan.requested_execution()
    {
        return Err(mismatch(
            "report resolved execution substitutes its authenticated request",
        ));
    }
    Ok(())
}

fn report_identity_matches(plan: &ArtifactPublicationPlan, report: &EngineReport) -> bool {
    report.contract_id() == plan.contract_id()
        && report.request_id() == plan.request_id()
        && report.request_sha256() == plan.request_sha256()
        && report.verb() == plan.verb()
        && report.requested_execution() == plan.requested_execution()
}

fn classify(report: &EngineReport) -> Result<ReportClassification, ArtifactPublicationError> {
    match (report.status(), report.exit_code()) {
        (SUCCESS_STATUS, SUCCESS_EXIT_CODE) => Ok(ReportClassification::Success),
        (FAILED_STATUS, FAILED_EXIT_CODE) => Ok(ReportClassification::Failed),
        (USAGE_OR_CONFIGURATION_ERROR_STATUS, USAGE_OR_CONFIGURATION_ERROR_EXIT_CODE) => {
            Ok(ReportClassification::UsageOrConfigurationError)
        }
        (NON_FINITE_STATUS, NON_FINITE_EXIT_CODE) => Ok(ReportClassification::NonFinite),
        (IO_OR_FORMAT_ERROR_STATUS, IO_OR_FORMAT_ERROR_EXIT_CODE) => {
            Ok(ReportClassification::IoOrFormatError)
        }
        (CAPABILITY_REFUSED_STATUS, CAPABILITY_REFUSED_EXIT_CODE) => {
            Ok(ReportClassification::CapabilityRefused)
        }
        _ => Err(mismatch(
            "report status and exit code are outside the closed taxonomy",
        )),
    }
}

fn validate_primary_payload(
    report: &EngineReport,
    classification: ReportClassification,
) -> Result<(), ArtifactPublicationError> {
    let valid = match classification {
        ReportClassification::Success => report.refusal().is_none() && report.error().is_none(),
        ReportClassification::CapabilityRefused => {
            report.refusal().is_some() && report.error().is_none()
        }
        ReportClassification::Failed
        | ReportClassification::UsageOrConfigurationError
        | ReportClassification::NonFinite
        | ReportClassification::IoOrFormatError => {
            report.refusal().is_none() && report.error().is_some()
        }
    };
    if valid {
        Ok(())
    } else {
        Err(mismatch(
            "report outcome payload does not match its classification",
        ))
    }
}

fn validate_operation_failure(
    report: &EngineReport,
    classification: ReportClassification,
    engine_id: &str,
) -> Result<(), ArtifactPublicationError> {
    let Some(error) = report.error() else {
        return Ok(());
    };
    let operation_not_implemented = error.reason_code() == OPERATION_NOT_IMPLEMENTED_REASON_CODE;
    if !operation_not_implemented {
        return Ok(());
    }
    let expected_route = format!("{engine_id}.{}", report.verb());
    if classification != ReportClassification::Failed
        || error.reached_route() != Some(expected_route.as_str())
    {
        return Err(mismatch(
            "operation_not_implemented does not name the exact reached route",
        ));
    }
    Ok(())
}

fn validate_output_set(
    plan: &ArtifactPublicationPlan,
    report: &EngineReport,
    sources: &[ArtifactPublicationSource<'_>],
    classification: ReportClassification,
) -> Result<(), ArtifactPublicationError> {
    if classification != ReportClassification::Success {
        return if sources.is_empty() && report.outputs().is_empty() {
            Ok(())
        } else {
            Err(mismatch(
                "a non-success report cannot publish result artifacts",
            ))
        };
    }
    let targets = plan.expected_outputs();
    let references = report.outputs();
    if sources.len() != targets.len() || references.len() != targets.len() {
        return Err(mismatch("the successful output set is incomplete"));
    }
    for ((source, target), reference) in sources.iter().zip(targets).zip(references) {
        validate_success_output(source, target.declaration(), reference)?;
    }
    Ok(())
}

fn validate_success_output(
    source: &ArtifactPublicationSource<'_>,
    declaration: &kamerton_contracts::v1::OutputDeclaration,
    reference: &ArtifactReference,
) -> Result<(), ArtifactPublicationError> {
    let identity_matches = source.name.as_ref() == declaration.name()
        && reference.name() == declaration.name()
        && reference.contract_id() == declaration.contract_id()
        && reference.media_type() == declaration.media_type()
        && reference.path() == declaration.path();
    let byte_identity_is_canonical = parse_byte_count(reference.byte_count()).is_some()
        && kamerton_cryptography::is_lowercase_sha256_hex(reference.sha256());
    if identity_matches && byte_identity_is_canonical {
        Ok(())
    } else {
        Err(mismatch(
            "report output evidence does not match the ordered request declarations",
        ))
    }
}

fn validate_capability_payload(
    report: &EngineReport,
    classification: ReportClassification,
) -> Result<(), ArtifactPublicationError> {
    let successful_capabilities =
        classification == ReportClassification::Success && report.verb() == "capabilities";
    if successful_capabilities {
        if report.capabilities().is_none()
            || !capability_output_envelope_is_valid(report)
            || !capability_references_are_bound(report)
        {
            return Err(mismatch(
                "a successful capabilities report requires bound capability evidence",
            ));
        }
    } else if report.capabilities().is_some() {
        return Err(mismatch(
            "capabilities payload is reserved for a successful capabilities report",
        ));
    }
    Ok(())
}

fn capability_references_are_bound(report: &EngineReport) -> bool {
    let Some(capabilities) = report.capabilities() else {
        return false;
    };
    let output = &report.outputs()[0];
    !capabilities.device_rows().is_empty()
        && predicate_evidence_is_bound(capabilities, output)
        && device_evidence_is_bound(capabilities, output)
}

fn predicate_evidence_is_bound(
    capabilities: &CapabilitiesResult,
    output: &ArtifactReference,
) -> bool {
    capabilities.predicate_rows().iter().all(|row| {
        row.evidence_reference().map_or_else(
            || {
                row.predicate_value() == kamerton_contracts::v1::CapabilityAnswer::NotClaimed
                    && row
                        .missing_proof()
                        .is_some_and(|proof| !proof.trim().is_empty())
            },
            |reference| evidence_matches(reference, output),
        )
    })
}

fn device_evidence_is_bound(capabilities: &CapabilitiesResult, output: &ArtifactReference) -> bool {
    capabilities.device_rows().iter().all(|device| {
        let topology = device.topology();
        slot_matches(topology.compute_unit_count(), output)
            && slot_matches(topology.wave_width(), output)
            && slot_matches(topology.shared_memory_size(), output)
            && cache_level_matches(topology.cache_hierarchy().l1(), output)
            && cache_level_matches(topology.cache_hierarchy().l2(), output)
            && cache_level_matches(topology.cache_hierarchy().llc(), output)
            && device
                .instruction_routes()
                .iter()
                .all(|route| slot_matches(route.native_matrix_tile_shapes(), output))
    })
}

fn cache_level_matches(
    level: &kamerton_contracts::v1::CacheLevel,
    output: &ArtifactReference,
) -> bool {
    slot_matches(level.capacity(), output) && slot_matches(level.line_size(), output)
}

fn slot_matches<T>(slot: &CapabilityFactSlot<T>, output: &ArtifactReference) -> bool {
    slot.provenance()
        .into_iter()
        .chain(slot.non_exposure_evidence())
        .all(|evidence| evidence_matches(evidence, output))
}

fn evidence_matches(evidence: &CapabilityEvidenceReference, output: &ArtifactReference) -> bool {
    evidence.evidence_path() == output.path()
        && evidence.evidence_media_type() == output.media_type()
        && evidence.evidence_byte_count() == output.byte_count()
        && evidence.evidence_sha256() == output.sha256()
}

fn capability_output_envelope_is_valid(report: &EngineReport) -> bool {
    let outputs = report.outputs();
    outputs.len() == 1
        && outputs[0].name() == "capability_evidence"
        && outputs[0].contract_id() == kamerton_contracts::v1::ENGINE_PROTOCOL_CONTRACT_ID
        && outputs[0].media_type() == "application/json"
}

/// Parses a canonical unsigned decimal byte count without leading zeroes.
#[must_use]
pub fn parse_byte_count(value: &str) -> Option<u64> {
    if value.is_empty() || (value.len() > 1 && value.starts_with('0')) {
        return None;
    }
    value.parse().ok()
}

fn mismatch(message: &'static str) -> ArtifactPublicationError {
    ArtifactPublicationError::new(ArtifactPublicationErrorCode::OutputSetMismatch, message)
}
