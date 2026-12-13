//! rust_burn-owned complete original-producer joins before adopting native cache authority.

use kamerton_configuration::AdmittedConfiguration;
use kamerton_contracts::v1::{
    ArtifactContentIdentity, ArtifactReference, EngineRequest, ProtocolJsonValue,
    SuccessfulProducerReport, canonicalize_protocol_json, snapshot_json::field,
    validate_snapshot_header,
};
use kamerton_runner_support::AuthenticatedInputs;
use kamerton_tensorpack::{TensorPackResourceBudget, TensorRecord, decode_tensorpack};

use super::{
    graph,
    parameter_authority::{Failure, classify},
    snapshot,
};

pub(super) struct CacheEvidence {
    pub(super) generation: String,
    pub(super) fingerprint: String,
    pub(super) configuration_sha256: String,
    pub(super) input: ArtifactReference,
    pub(super) record: ProtocolJsonValue,
}

pub(super) fn admit(
    request: &EngineRequest,
    authenticated: &AuthenticatedInputs,
    configuration: &AdmittedConfiguration,
    producer: ProtocolJsonValue,
) -> Result<CacheEvidence, Failure> {
    let report = SuccessfulProducerReport::decode(bytes(authenticated, "activation_cache_report")?)
        .map_err(classify)?;
    let record = admit_report(&report, request)?;
    let cache = graph::declared(request, "activation_cache")?;
    let published = report
        .output("activation_cache")
        .ok_or_else(|| (2, "producer cache output absent".into()))?;
    if !ArtifactContentIdentity::of(cache).same_content(&ArtifactContentIdentity::of(published)) {
        return Err((2, "cache differs from producer publication".into()));
    }
    let source_producer = field(record, "producer_identity")
        .ok_or_else(|| (4, "cache producer identity absent".into()))?;
    snapshot::validate_producer(&source_producer, request.requested_execution().backend_id())?;
    if canonicalize_protocol_json(&source_producer).map_err(malformed)?
        != canonicalize_protocol_json(&producer).map_err(malformed)?
    {
        return Err((
            2,
            "cache was produced by another implementation/build/route".into(),
        ));
    }
    let input = report
        .input("input")
        .ok_or_else(|| (4, "original cache input absent".into()))?
        .clone();
    if input.contract_id() != kamerton_tensorpack::CONTRACT_ID
        || input.media_type() != kamerton_tensorpack::MEDIA_TYPE
    {
        return Err((4, "original cache input representation differs".into()));
    }
    let evidence = CacheEvidence {
        generation: text(record, "parameter_generation_id")?,
        fingerprint: text(record, "parameter_fingerprint_sha256")?,
        configuration_sha256: text(record, "configuration_sha256")?,
        input,
        record: record.clone(),
    };
    require_explicit_parameters(&report, request, configuration, &evidence)?;
    let expected = snapshot::project_cache(
        request,
        configuration,
        snapshot::CacheBinding {
            identities: (&evidence.generation, &evidence.fingerprint),
            configuration_sha256: &evidence.configuration_sha256,
            payload: bytes(authenticated, "activation_cache")?,
            artifact: cache,
            input: &evidence.input,
            producer,
        },
    )?;
    if canonicalize_protocol_json(record).map_err(malformed)?
        != canonicalize_protocol_json(&expected).map_err(malformed)?
    {
        return Err((
            2,
            "cache snapshot differs from complete current projection".into(),
        ));
    }
    Ok(evidence)
}

pub(super) fn records(
    request: &EngineRequest,
    authenticated: &AuthenticatedInputs,
) -> Result<Vec<TensorRecord>, Failure> {
    let bytes = bytes(authenticated, "activation_cache")?;
    let budget = TensorPackResourceBudget::new(
        bytes.len() as u64,
        u32::try_from(bytes.len()).unwrap_or(u32::MAX),
        bytes.len() as u64,
    );
    decode_tensorpack(
        bytes,
        graph::declared(request, "activation_cache")?.sha256(),
        budget,
    )
    .map_err(malformed)
}

pub(super) fn bytes<'storage>(
    authenticated: &'storage AuthenticatedInputs,
    name: &str,
) -> Result<&'storage [u8], Failure> {
    authenticated
        .bytes(name)
        .ok_or_else(|| (4, "cache input bytes absent".into()))
}

fn text(value: &ProtocolJsonValue, name: &str) -> Result<String, Failure> {
    match field(value, name) {
        Some(ProtocolJsonValue::String(value)) => Ok(value.to_string()),
        _ => Err((4, "cache identity field absent".into())),
    }
}

fn malformed(reason: impl core::fmt::Display) -> Failure {
    (4, reason.to_string())
}
fn admit_report<'report>(
    report: &'report SuccessfulProducerReport,
    request: &EngineRequest,
) -> Result<&'report ProtocolJsonValue, Failure> {
    if report.verb() != "forward"
        || report.requested_execution() != request.requested_execution()
        || report.resolved_execution() != request.requested_execution()
    {
        return Err((2, "cache producer verb or execution differs".into()));
    }
    let Some(ProtocolJsonValue::Array(records)) = report.provenance("snapshots") else {
        return Err((4, "cache producer snapshots absent".into()));
    };
    let [record] = records.as_ref() else {
        return Err((2, "one complete cache snapshot required".into()));
    };
    validate_snapshot_header(record).map_err(classify)?;
    admit_unrelated_provenance(report)?;
    Ok(record)
}

fn admit_unrelated_provenance(report: &SuccessfulProducerReport) -> Result<(), Failure> {
    for name in [
        "update_evidence",
        "source_state_configuration_sha256",
        "selftest",
    ] {
        if report.provenance(name) != Some(&ProtocolJsonValue::Null) {
            return Err((4, "cache producer carries unrelated provenance".into()));
        }
    }
    if report.provenance("train_steps") != Some(&ProtocolJsonValue::Array(Box::new([]))) {
        return Err((4, "cache producer carries training steps".into()));
    }
    Ok(())
}
fn require_explicit_parameters(
    report: &SuccessfulProducerReport,
    request: &EngineRequest,
    configuration: &AdmittedConfiguration,
    evidence: &CacheEvidence,
) -> Result<(), Failure> {
    if request.verb() != "dump-activations" {
        if evidence.configuration_sha256 != configuration.configuration_sha256() {
            return Err((2, "cache complete configuration differs".into()));
        }
        let parameters = graph::declared(request, "parameters")?;
        let source = report
            .input("parameters")
            .ok_or_else(|| (4, "producer parameters absent".into()))?;
        if !ArtifactContentIdentity::of(parameters)
            .same_content(&ArtifactContentIdentity::of(source))
        {
            return Err((
                2,
                "cache producer parameters differ from explicit parameters".into(),
            ));
        }
    }
    Ok(())
}
