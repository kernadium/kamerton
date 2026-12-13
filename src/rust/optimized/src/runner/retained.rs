//! Original producer/build/content joins before consuming saved numerical authority.

mod source;
use source::{SourceJoin, source_join};

use super::{
    publication::{Product, provenance},
    snapshots::{self, Phase},
    state, tensors,
};
use crate::engine::Engine;
use kamerton_configuration::AdmittedConfiguration;
use kamerton_contracts::v1::{
    ArtifactReference, EngineRequest, ProtocolJsonValue, canonicalize_protocol_json, parse_json,
    snapshot_json::{array as json_array, object, string},
};
use kamerton_host_runner::{
    operation_error::OperationFailure,
    producer_report::{artifacts, find, report_envelope, validate_update},
    report_value::{
        array, closed, digest, field, reference as value_reference, same_content, text,
    },
    training_state::{bytes, extent, reference},
};
use kamerton_runner_support::{AuthenticatedInputs, RunnerInvocation};

pub(super) struct Authority {
    pub(super) generation: String,
    pub(super) fingerprint: String,
    pub(super) input: ArtifactReference,
    pub(super) target: Option<ArtifactReference>,
    snapshot: ProtocolJsonValue,
}

pub(super) fn gradient_authority(
    request: &EngineRequest,
    inputs: &AuthenticatedInputs,
    engine: &Engine,
) -> Result<Authority, OperationFailure> {
    authority(request, inputs, engine.configuration(), false, None)
}

pub(super) fn prepare(
    invocation: &RunnerInvocation,
    request: &EngineRequest,
    inputs: &AuthenticatedInputs,
) -> Result<Product, OperationFailure> {
    let configuration = kamerton_configuration::admit_request_configuration(request)
        .map_err(OperationFailure::usage)?;
    let dumping = request.verb() == "dump-activations";
    if dumping {
        admit_dump(request, &configuration)?;
    }
    let authority = authority(
        request,
        inputs,
        &configuration,
        true,
        Some(snapshots::actual(invocation.source_context())?),
    )?;
    if dumping {
        let mut evidence = provenance();
        snapshots::set(&mut evidence, "snapshots", json_array([authority.snapshot]))?;
        return Ok(Product::ordinary(
            vec![(
                "activation_cache",
                bytes(inputs, "activation_cache")?.to_vec(),
            )],
            evidence,
        ));
    }
    let target = tensors::target(request, inputs, &configuration, "target")?;
    let mut engine = state::graph(request, inputs, configuration)?;
    if engine.parameters().registry().generation_id() != authority.generation
        || engine.parameters().verified_fingerprint_sha256()? != authority.fingerprint
    {
        return Err(OperationFailure::usage(
            "cache source generation/fingerprint differs",
        ));
    }
    let cache = reference(request, "activation_cache")?;
    engine.restore_cache(
        bytes(inputs, "activation_cache")?,
        crate::engine::CacheAuthority {
            byte_count: extent(cache)?,
            sha256: cache.sha256(),
            batch_identity: authority.input.sha256(),
            original_input: &authority.input,
        },
    )?;
    let backward = engine.backward(target.target(), authority.input.sha256())?;
    let members = vec![
        ("backward_output", tensors::backward(&backward)?),
        ("gradient_snapshot", backward.gradients().dump()?),
    ];
    let evidence = snapshots::attach(
        invocation,
        request,
        &engine,
        &members,
        Phase {
            generation: &authority.generation,
            fingerprint: &authority.fingerprint,
            input: &authority.input,
            target: Some(reference(request, "target")?),
        },
        false,
    )?;
    Ok(Product::ordinary(members, evidence))
}

fn authority(
    request: &EngineRequest,
    inputs: &AuthenticatedInputs,
    configuration: &AdmittedConfiguration,
    cache: bool,
    actual_producer: Option<ProtocolJsonValue>,
) -> Result<Authority, OperationFailure> {
    let role = if cache {
        "activation_cache"
    } else {
        "gradient_snapshot"
    };
    let report_role = if cache {
        "activation_cache_report"
    } else {
        "gradient_snapshot_report"
    };
    let saved = saved_report(request, inputs, report_role, cache)?;
    let verb = text(field(&saved.report, "verb")?)?;
    let evidence = field(&saved.report, "provenance")?;
    let original_inputs = &saved.original_inputs;
    let original_outputs = &saved.original_outputs;
    let snapshot = &saved.snapshot;
    let SourceJoin {
        input,
        target,
        generation,
        fingerprint,
    } = source_join(
        request,
        snapshot,
        evidence,
        original_inputs,
        original_outputs,
        verb,
        cache,
    )?;
    let producer = field(snapshot, "producer_identity")?;
    super::producer_authentication::validate(producer)?;
    if let Some(actual) = actual_producer {
        require_same_json(
            &actual,
            producer,
            "cache producing implementation/build differs",
        )?;
    }
    verify_projection(
        request,
        inputs,
        configuration,
        ProjectionCheck {
            cache,
            snapshot,
            producer: producer.clone(),
            verb,
            role,
        },
        Phase {
            generation: &generation,
            fingerprint: &fingerprint,
            input: &input,
            target: target.as_ref(),
        },
    )?;
    Ok(Authority {
        generation,
        fingerprint,
        input,
        target,
        snapshot: snapshot.clone(),
    })
}

pub(super) fn require_same_json(
    expected: &ProtocolJsonValue,
    actual: &ProtocolJsonValue,
    reason: &str,
) -> Result<(), OperationFailure> {
    if canonicalize_protocol_json(expected).map_err(OperationFailure::io)?
        != canonicalize_protocol_json(actual).map_err(OperationFailure::io)?
    {
        return Err(OperationFailure::usage(reason));
    }
    Ok(())
}

fn admit_dump(
    request: &EngineRequest,
    configuration: &AdmittedConfiguration,
) -> Result<(), OperationFailure> {
    let cache = reference(request, "activation_cache")?;
    let report = reference(request, "activation_cache_report")?;
    let (outputs_match, inputs_match) = dump_inventory(request, cache, report);
    if configuration.workload_configuration().is_some()
        || request.inputs().len() != 2
        || !outputs_match
        || !inputs_match
    {
        return Err(OperationFailure::usage(
            "dump null-workload/cache/report inventory differs",
        ));
    }
    Ok(())
}

struct SavedReport {
    report: ProtocolJsonValue,
    original_inputs: Vec<ArtifactReference>,
    original_outputs: Vec<ArtifactReference>,
    snapshot: ProtocolJsonValue,
}

fn saved_report(
    request: &EngineRequest,
    inputs: &AuthenticatedInputs,
    report_role: &str,
    cache: bool,
) -> Result<SavedReport, OperationFailure> {
    let report_bytes = bytes(inputs, report_role)?;
    let report = parse_json(report_bytes).map_err(OperationFailure::io)?;
    if canonicalize_protocol_json(&report).map_err(OperationFailure::io)? != report_bytes {
        return Err(OperationFailure::io(
            "producer report bytes are not canonical",
        ));
    }
    report_envelope(&report, Some(request))?;
    let verb = text(field(&report, "verb")?)?;
    if (cache && verb != "forward")
        || (!cache && !["backward", "backward-from-cache", "train-step"].contains(&verb))
    {
        return Err(OperationFailure::usage(
            "saved authority producer verb differs",
        ));
    }
    let original_inputs = artifacts(field(&report, "inputs")?)?;
    let original_outputs = artifacts(field(&report, "outputs")?)?;
    let evidence = field(&report, "provenance")?;
    closed(
        evidence,
        &[
            "snapshots",
            "train_steps",
            "selftest",
            "update_evidence",
            "source_state_configuration_sha256",
        ],
    )?;
    if !array(field(evidence, "train_steps")?)?.is_empty()
        || field(evidence, "selftest")? != &ProtocolJsonValue::Null
    {
        return Err(OperationFailure::usage("producer has unrelated evidence"));
    }
    validate_update(evidence, verb, &original_inputs, &original_outputs)?;
    let snapshots = array(field(evidence, "snapshots")?)?;
    if snapshots.len() != 1 {
        return Err(OperationFailure::usage("one original snapshot required"));
    }
    let snapshot = snapshots[0].clone();
    Ok(SavedReport {
        report,
        original_inputs,
        original_outputs,
        snapshot,
    })
}

fn verify_projection(
    request: &EngineRequest,
    inputs: &AuthenticatedInputs,
    configuration: &AdmittedConfiguration,
    check: ProjectionCheck<'_>,
    phase: Phase<'_>,
) -> Result<(), OperationFailure> {
    let ProjectionCheck {
        cache,
        snapshot,
        producer,
        verb,
        role,
    } = check;
    let mut expected = snapshots::project(
        request,
        configuration,
        phase,
        reference(request, role)?,
        bytes(inputs, role)?,
        producer,
        cache,
    )?;
    if !cache {
        snapshots::set(
            &mut expected,
            "snapshot_identity",
            object(vec![
                ("producer_verb", string(verb)),
                ("phase", string("backward")),
                ("type", string("gradient_snapshot_v1")),
                ("payload_artifact_name", string(role)),
            ]),
        )?;
    }
    if request.verb() == "dump-activations" {
        snapshots::set(
            &mut expected,
            "configuration_sha256",
            string(digest(field(snapshot, "configuration_sha256")?)?),
        )?;
    }
    require_same_json(
        &expected,
        snapshot,
        "complete snapshot source/configuration/execution/inventory join differs",
    )?;
    Ok(())
}

struct ProjectionCheck<'a> {
    cache: bool,
    snapshot: &'a ProtocolJsonValue,
    producer: ProtocolJsonValue,
    verb: &'a str,
    role: &'a str,
}

fn dump_inventory(
    request: &EngineRequest,
    cache: &ArtifactReference,
    report: &ArtifactReference,
) -> (bool, bool) {
    let output = request.expected_outputs();
    let outputs_match = output.len() == 1
        && output[0].name() == "activation_cache"
        && output[0].contract_id() == kamerton_tensorpack::CONTRACT_ID
        && output[0].media_type() == kamerton_tensorpack::MEDIA_TYPE;
    let inputs_match = cache.contract_id() == kamerton_tensorpack::CONTRACT_ID
        && cache.media_type() == kamerton_tensorpack::MEDIA_TYPE
        && report.contract_id() == kamerton_contracts::v1::ENGINE_PROTOCOL_CONTRACT_ID
        && report.media_type() == "application/json";
    (outputs_match, inputs_match)
}
