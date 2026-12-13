//! Production-composed capability evidence and the re-authentication and mutation helpers shared
//! by the capability evidence verification tests.

use std::{error::Error, io};

use kamerton_contracts::v1::{
    ArtifactReference, CapabilitiesResult, CapabilityEvidenceReference, CapabilityEvidenceValues,
    ENGINE_PROTOCOL_CONTRACT_ID,
};
use kamerton_cryptography::sha256_hex;

use super::{
    super::publication::artifact_publication_typed_test_support::{given_execution, given_output},
    capability_evidence_verification::verify,
    capability_result::{self, CapabilityProduct},
};
use crate::{engine::query_capabilities, kernels::EducationalExecutionProfile};

pub(in crate::runner) const PRODUCER_SHA256: &str =
    "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
pub(in crate::runner) type TestResult<T = ()> = Result<T, Box<dyn Error>>;

pub(in crate::runner) fn given_product() -> TestResult<CapabilityProduct> {
    Ok(require_ok(
        capability_result::construct(
            EducationalExecutionProfile::Binary32Diagnostic,
            &given_execution(),
            &given_output(
                "capability_evidence",
                ENGINE_PROTOCOL_CONTRACT_ID,
                "application/json",
                "outputs/capability.json",
            ),
            capability_result::ProducerMetadata {
                argv: producer_argv(),
                identity_sha256: PRODUCER_SHA256,
                selftest_fixture_roster_sha256: PRODUCER_SHA256, // Explicit test-only roster identity.
            },
            require_ok(
                super::resident_observation::observe(),
                "executed resident observation",
            )?,
        ),
        "production capability fixture",
    )?)
}

pub(in crate::runner) fn producer_argv() -> Box<[Box<str>]> {
    vec!["capabilities".into()].into_boxed_slice()
}

pub(in crate::runner) fn verify_evidence(
    evidence: &[u8],
    artifact: &ArtifactReference,
    result: &CapabilitiesResult,
) -> bool {
    verify(
        evidence,
        artifact,
        result,
        PRODUCER_SHA256,
        &producer_argv(),
        &query_capabilities(EducationalExecutionProfile::Binary32Diagnostic),
    )
}

pub(in crate::runner) fn reauthenticate(
    product: &CapabilityProduct,
    evidence_bytes: &[u8],
) -> TestResult<(ArtifactReference, CapabilitiesResult)> {
    let artifact = artifact_for_bytes(&product.evidence_reference, evidence_bytes);
    let registry = require_ok(capability_result::registry(), "production registry")?;
    let result = require_ok(
        capability_result::compose_result(
            &query_capabilities(EducationalExecutionProfile::Binary32Diagnostic),
            product.result.device_rows()[0].device_key().clone(),
            &artifact,
            capability_result::ProducerMetadata {
                argv: producer_argv(),
                identity_sha256: PRODUCER_SHA256,
                selftest_fixture_roster_sha256: product.result.selftest_fixture_roster_sha256(),
            },
            &registry,
        ),
        "re-authenticated fixture rows",
    )?;
    // Keep the product's executed resident observation, so each test fails only on its own change.
    let result = match product.result.resident_forward_sequence() {
        Some(observed) => require_ok(
            result.with_resident_forward_sequence(observed.clone()),
            "re-authenticated resident observation",
        )?,
        None => result,
    };
    Ok((artifact, result))
}

pub(in crate::runner) fn artifact_for_bytes(
    reference: &ArtifactReference,
    bytes: &[u8],
) -> ArtifactReference {
    ArtifactReference::new(
        reference.name().into(),
        reference.contract_id().into(),
        reference.media_type().into(),
        reference.path().into(),
        bytes.len().to_string().into_boxed_str(),
        sha256_hex(bytes).into_boxed_str(),
    )
}

/// Copies one retained reference, pointing it at `pointer` and keeping its producer argv.
pub(in crate::runner) fn evidence_values(
    reference: &CapabilityEvidenceReference,
    pointer: &str,
) -> CapabilityEvidenceValues {
    CapabilityEvidenceValues {
        evidence_path: reference.evidence_path().into(),
        evidence_media_type: reference.evidence_media_type().into(),
        evidence_byte_count: reference.evidence_byte_count().into(),
        evidence_sha256: reference.evidence_sha256().into(),
        evidence_json_pointer: pointer.into(),
        producer_argv: reference.producer_argv().into(),
        producer_identity_sha256: reference.producer_identity_sha256().into(),
    }
}

pub(in crate::runner) fn replace_first(
    source: &[u8],
    before: &str,
    after: &str,
) -> Result<Vec<u8>, std::str::Utf8Error> {
    let text = str::from_utf8(source)?;
    assert!(text.contains(before), "mutation target must exist");
    Ok(text.replacen(before, after, 1).into_bytes())
}

#[track_caller]
pub(in crate::runner) fn require_ok<T, E: core::fmt::Debug>(
    value: Result<T, E>,
    context: &str,
) -> io::Result<T> {
    value.map_err(|error| io::Error::other(format!("{context}: {error:?}")))
}

#[track_caller]
pub(in crate::runner) fn require_some<T>(value: Option<T>, context: &str) -> io::Result<T> {
    value.ok_or_else(|| io::Error::other(format!("{context} is absent")))
}
