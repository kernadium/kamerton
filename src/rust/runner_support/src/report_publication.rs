//! Exact ordinary success-report projection and ordered publication of engine-owned bytes.

use crate::{
    ArtifactPublicationError, ArtifactPublicationErrorCode, ArtifactPublicationPlan,
    ArtifactPublicationReceipt, ArtifactPublicationSource, ProcessFailure,
    PublicationEngineBinding,
};
use kamerton_contracts::v1::{
    ArtifactReference, CAPABILITY_REFUSED_EXIT_CODE, CAPABILITY_REFUSED_STATUS, CapabilityRefusal,
    ENGINE_PROTOCOL_CONTRACT_ID, EngineReport, EngineReportValues, EngineRequest,
    ExecutionConfiguration, OutputDeclaration, ProtocolError, ProtocolJsonValue, SUCCESS_EXIT_CODE,
    SUCCESS_STATUS, USAGE_OR_CONFIGURATION_ERROR_EXIT_CODE, USAGE_OR_CONFIGURATION_ERROR_STATUS,
};
use kamerton_cryptography::sha256_hex;
use std::io::Cursor;

/// Closed compiler-selection capability evidence fields shared by native compiler-backed engines.
#[derive(Clone, Copy, Debug)]
pub struct CompilerSelectionEvidence<'a> {
    /// Requested compiler route identifier.
    pub requested: &'a str,
    /// Observed resolved compiler route identifier.
    pub resolved: &'a str,
    /// Provenance source describing how the compiler route was observed.
    pub resolution_source: &'a str,
    /// Explicit technical rationale for selecting this compiler route.
    pub selection_reason: &'a str,
}

/// Projects closed six-member compiler-selection capability evidence JSON.
#[must_use]
pub fn compiler_selection_evidence(values: CompilerSelectionEvidence<'_>) -> ProtocolJsonValue {
    ProtocolJsonValue::Object(
        vec![
            (
                "requested".into(),
                ProtocolJsonValue::String(values.requested.into()),
            ),
            (
                "resolved".into(),
                ProtocolJsonValue::String(values.resolved.into()),
            ),
            (
                "resolution_source".into(),
                ProtocolJsonValue::String(values.resolution_source.into()),
            ),
            (
                "selection_reason".into(),
                ProtocolJsonValue::String(values.selection_reason.into()),
            ),
            (
                "executed_contraction".into(),
                ProtocolJsonValue::String("not_observed".into()),
            ),
            (
                "denormal_mode".into(),
                ProtocolJsonValue::String(
                    "executed_route_mode_not_observed_subnormal_acceptance_required".into(),
                ),
            ),
        ]
        .into_boxed_slice(),
    )
}

/// Projects the standard HIP C++ compiler-selection evidence object for one resolved HIP compiler.
#[must_use]
pub fn hip_compiler_selection_evidence(resolved: &str) -> ProtocolJsonValue {
    compiler_selection_evidence(CompilerSelectionEvidence {
        requested: "hip_cpp",
        resolved,
        resolution_source: "public_HipBackend_default_used_by_pinned_runtime_JIT",
        selection_reason: "library_default_llvm_cannot_compile_declared_bf16_explicit_upstream_cpp",
    })
}

/// Publishes one usage refusal report for an admitted execution or recognized FP16 recipe refusal.
///
/// If the requested execution is unadmitted and not an FP16 refusal (or no reporter is offered),
/// returns `Ok(USAGE_OR_CONFIGURATION_ERROR_EXIT_CODE)` without publishing a report.
///
/// # Errors
/// Returns [`ProcessFailure::IoOrFormat`] if report serialization or create-once publication fails.
pub fn publish_usage_refusal(
    ordinary: crate::OrdinaryRequest<'_>,
    message: String,
    resolved_reporter: Option<ExecutionConfiguration>,
    engine: PublicationEngineBinding<'_>,
) -> Result<i32, ProcessFailure> {
    let Some(resolved_execution) = resolved_reporter else {
        return Ok(USAGE_OR_CONFIGURATION_ERROR_EXIT_CODE);
    };
    let error = ProtocolError::configuration_usage(ordinary.request, message)
        .map_err(|_| ProcessFailure::IoOrFormat)?;
    let report = non_result_error_report(
        ordinary.request,
        ordinary.request_sha256,
        NonResultErrorOutcome {
            status: USAGE_OR_CONFIGURATION_ERROR_STATUS,
            exit_code: USAGE_OR_CONFIGURATION_ERROR_EXIT_CODE,
            error,
            inputs: Box::new([]),
            resolved_execution,
        },
        failure_provenance(None),
    );
    let _receipt = crate::publish_artifacts(ordinary.plan, &report, Vec::new(), engine)
        .map_err(|_| ProcessFailure::IoOrFormat)?;
    Ok(USAGE_OR_CONFIGURATION_ERROR_EXIT_CODE)
}

/// Engine-selected non-result error fields; this DTO admits or executes no route.
pub struct NonResultErrorOutcome<'a> {
    /// Existing closed outcome classification selected by the engine.
    pub status: &'a str,
    /// Existing exit classification selected by the engine.
    pub exit_code: i32,
    /// Exact engine-owned reason and optional reached operation.
    pub error: ProtocolError,
    /// Authenticated input inventory, empty for pre-admission usage failures.
    pub inputs: Box<[ArtifactReference]>,
    /// Engine-selected admitted reporter identity, not an execution or fallback assertion.
    pub resolved_execution: ExecutionConfiguration,
}

/// Returns the closed five-member provenance envelope with no snapshots, train steps, selftest
/// rows, or update evidence, optionally retaining an authenticated source configuration digest.
#[must_use]
pub fn failure_provenance(source_state_configuration_sha256: Option<&str>) -> ProtocolJsonValue {
    ProtocolJsonValue::Object(
        vec![
            ("selftest".into(), ProtocolJsonValue::Null),
            ("snapshots".into(), ProtocolJsonValue::Array(Box::new([]))),
            (
                "source_state_configuration_sha256".into(),
                source_state_configuration_sha256.map_or(ProtocolJsonValue::Null, |value| {
                    ProtocolJsonValue::String(value.into())
                }),
            ),
            ("train_steps".into(), ProtocolJsonValue::Array(Box::new([]))),
            ("update_evidence".into(), ProtocolJsonValue::Null),
        ]
        .into_boxed_slice(),
    )
}

/// Projects engine-owned error fields into the unchanged request-bound, no-output envelope.
#[must_use]
pub fn non_result_error_report(
    request: &EngineRequest,
    request_sha256: &str,
    outcome: NonResultErrorOutcome<'_>,
    provenance: ProtocolJsonValue,
) -> EngineReport {
    EngineReport::new(EngineReportValues {
        contract_id: ENGINE_PROTOCOL_CONTRACT_ID.into(),
        request_id: request.request_id().into(),
        request_sha256: request_sha256.into(),
        verb: request.verb().into(),
        status: outcome.status.into(),
        exit_code: outcome.exit_code,
        requested_execution: request.requested_execution().clone(),
        resolved_execution: outcome.resolved_execution,
        inputs: outcome.inputs,
        outputs: Box::new([]),
        refusal: None,
        error: Some(outcome.error),
        capabilities: None,
        provenance,
    })
}

/// Projects an engine-owned capability refusal into the request-bound, no-output envelope.
///
/// The report carries the refused status and exit code, the refusal and no error, and echoes the
/// requested execution as resolved; the engine owns the predicate, its evaluation and provenance.
#[must_use]
pub fn capability_refusal_report(
    request: &EngineRequest,
    request_sha256: &str,
    refusal: CapabilityRefusal,
    provenance: ProtocolJsonValue,
) -> EngineReport {
    EngineReport::new(EngineReportValues {
        contract_id: ENGINE_PROTOCOL_CONTRACT_ID.into(),
        request_id: request.request_id().into(),
        request_sha256: request_sha256.into(),
        verb: request.verb().into(),
        status: CAPABILITY_REFUSED_STATUS.into(),
        exit_code: CAPABILITY_REFUSED_EXIT_CODE,
        requested_execution: request.requested_execution().clone(),
        resolved_execution: request.requested_execution().clone(),
        inputs: request.inputs().into(),
        outputs: Box::new([]),
        refusal: Some(refusal),
        error: None,
        capabilities: None,
        provenance,
    })
}

/// One complete engine-owned output payload and an optional pre-computed lowercase SHA-256 digest
/// derived from the exact same immutable byte buffer in memory.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PublishedMember<'a> {
    name: &'a str,
    bytes: Vec<u8>,
    sha256: Option<String>,
}

impl<'a> PublishedMember<'a> {
    /// Captures one complete output member whose SHA-256 will be computed at projection time.
    #[must_use]
    pub const fn new(name: &'a str, bytes: Vec<u8>) -> Self {
        Self {
            name,
            bytes,
            sha256: None,
        }
    }

    /// Captures one complete output member together with the SHA-256 already computed over the
    /// exact same immutable `bytes` buffer in memory; publication still streams and verifies
    /// `bytes` against the declared report digest.
    #[must_use]
    pub const fn with_sha256(name: &'a str, bytes: Vec<u8>, sha256: String) -> Self {
        Self {
            name,
            bytes,
            sha256: Some(sha256),
        }
    }

    /// Returns the declared output role name.
    #[must_use]
    pub const fn name(&self) -> &'a str {
        self.name
    }

    /// Returns the exact immutable payload bytes.
    #[must_use]
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// Returns the pre-computed SHA-256 digest when already computed from these exact bytes.
    #[must_use]
    pub fn sha256(&self) -> Option<&str> {
        self.sha256.as_deref()
    }

    /// Consumes the member and returns its owned payload bytes.
    #[must_use]
    pub fn into_bytes(self) -> Vec<u8> {
        self.bytes
    }
}

impl<'a> From<(&'a str, Vec<u8>)> for PublishedMember<'a> {
    fn from((name, bytes): (&'a str, Vec<u8>)) -> Self {
        Self::new(name, bytes)
    }
}

/// Publishes complete engine-owned result bytes with their exact request-bound success report.
///
/// This performs no execution, capability, numerical verdict, or provenance selection.
///
/// # Errors
/// Refuses missing/extra roles, invalid typed report, byte joins, or create-once publication.
pub fn publish_success_members(
    request: &EngineRequest,
    request_sha256: &str,
    plan: &ArtifactPublicationPlan,
    members: Vec<(&str, Vec<u8>)>,
    provenance: ProtocolJsonValue,
    engine: PublicationEngineBinding<'_>,
) -> Result<ArtifactPublicationReceipt, ArtifactPublicationError> {
    let members = members.into_iter().map(PublishedMember::from).collect();
    publish_success_hashed_members(request, request_sha256, plan, members, provenance, engine)
}

/// Publishes complete engine-owned result bytes, reusing any caller-supplied SHA-256 digest
/// computed from the exact same immutable byte buffer in memory.
///
/// Publication still streams every member through [`crate::publish_artifacts`] and refuses
/// publication before linking any output if the streamed digest disagrees with the report.
///
/// # Errors
/// Refuses missing/extra roles, invalid typed report, byte joins, or create-once publication.
pub fn publish_success_hashed_members(
    request: &EngineRequest,
    request_sha256: &str,
    plan: &ArtifactPublicationPlan,
    members: Vec<PublishedMember<'_>>,
    provenance: ProtocolJsonValue,
    engine: PublicationEngineBinding<'_>,
) -> Result<ArtifactPublicationReceipt, ArtifactPublicationError> {
    let outputs = request
        .expected_outputs()
        .iter()
        .map(|declaration| {
            let member = members
                .iter()
                .find(|member| member.name == declaration.name())
                .ok_or_else(|| {
                    ArtifactPublicationError::new(
                        ArtifactPublicationErrorCode::OutputSetMismatch,
                        "declared result role absent",
                    )
                })?;
            Ok(match member.sha256() {
                Some(sha256) => {
                    member_reference_with_sha256(declaration, member.bytes.len(), sha256)
                }
                None => member_reference(declaration, &member.bytes),
            })
        })
        .collect::<Result<Vec<_>, ArtifactPublicationError>>()?;
    let report = success_report(
        request,
        request_sha256,
        outputs.into_boxed_slice(),
        None,
        provenance,
    );
    let mut streams = members
        .into_iter()
        .map(|member| (member.name, Cursor::new(member.bytes)))
        .collect::<Vec<_>>();
    streams.sort_by_key(|(name, _)| {
        request
            .expected_outputs()
            .iter()
            .position(|output| output.name() == *name)
    });
    let sources = streams
        .iter_mut()
        .map(|(name, bytes)| ArtifactPublicationSource::new(*name, bytes))
        .collect();
    crate::publish_artifacts(plan, &report, sources, engine)
}

/// Builds the ordinary request-bound success envelope, without changing its evidence.
#[must_use]
pub fn success_report(
    request: &EngineRequest,
    request_sha256: &str,
    outputs: Box<[ArtifactReference]>,
    capabilities: Option<kamerton_contracts::v1::CapabilitiesResult>,
    provenance: ProtocolJsonValue,
) -> EngineReport {
    EngineReport::new(EngineReportValues {
        contract_id: ENGINE_PROTOCOL_CONTRACT_ID.into(),
        request_id: request.request_id().into(),
        request_sha256: request_sha256.into(),
        verb: request.verb().into(),
        status: SUCCESS_STATUS.into(),
        exit_code: SUCCESS_EXIT_CODE,
        requested_execution: request.requested_execution().clone(),
        resolved_execution: request.requested_execution().clone(),
        inputs: request.inputs().into(),
        outputs,
        refusal: None,
        error: None,
        capabilities,
        provenance,
    })
}

/// Projects exact request-declared identities from existing engine-owned bytes.
/// # Errors
/// Refuses an absent declared role; publication still checks the complete output set.
pub fn member_references<'bytes>(
    request: &EngineRequest,
    member: impl Fn(&str) -> Option<&'bytes [u8]>,
) -> Result<Vec<ArtifactReference>, ArtifactPublicationError> {
    request
        .expected_outputs()
        .iter()
        .map(|declaration| {
            let bytes = member(declaration.name()).ok_or_else(|| {
                ArtifactPublicationError::new(
                    ArtifactPublicationErrorCode::OutputSetMismatch,
                    "declared result role absent",
                )
            })?;
            Ok(member_reference(declaration, bytes))
        })
        .collect()
}

/// Binds existing engine-owned bytes to one already-selected output declaration.
#[must_use]
pub fn member_reference(declaration: &OutputDeclaration, bytes: &[u8]) -> ArtifactReference {
    member_reference_with_sha256(declaration, bytes.len(), &sha256_hex(bytes))
}

/// Binds an already-computed SHA-256 and byte count for immutable engine-owned bytes to one
/// already-selected output declaration.
#[must_use]
pub fn member_reference_with_sha256(
    declaration: &OutputDeclaration,
    byte_count: usize,
    sha256: &str,
) -> ArtifactReference {
    ArtifactReference::new(
        declaration.name().into(),
        declaration.contract_id().into(),
        declaration.media_type().into(),
        declaration.path().into(),
        byte_count.to_string().into(),
        sha256.into(),
    )
}

/// Finds one exact declared role and binds its existing bytes; absence remains caller-classified.
#[must_use]
pub fn declared_member_reference(
    outputs: &[OutputDeclaration],
    role: &str,
    bytes: &[u8],
) -> Option<ArtifactReference> {
    outputs
        .iter()
        .find(|output| output.name() == role)
        .map(|declaration| member_reference(declaration, bytes))
}

/// Finds one exact declared role and binds its pre-computed immutable byte count and SHA-256;
/// absence remains caller-classified.
#[must_use]
pub fn declared_member_reference_with_sha256(
    outputs: &[OutputDeclaration],
    role: &str,
    byte_count: usize,
    sha256: &str,
) -> Option<ArtifactReference> {
    outputs
        .iter()
        .find(|output| output.name() == role)
        .map(|declaration| member_reference_with_sha256(declaration, byte_count, sha256))
}

#[cfg(test)]
mod when_declared_member_is_projected_tests;
