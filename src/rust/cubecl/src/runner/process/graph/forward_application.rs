//! Executable ordinary forward over authenticated graph-only parameters and exact sources.
//!
//! Ordinary forward serves predictions, paired optional scalar loss and optional cache
//! retention. No-cache publication releases every backward intermediate with its local owner.
use kamerton_configuration::AdmittedConfiguration;
use kamerton_contracts::v1::{EngineRequest, ProtocolJsonValue};

use crate::CubeClParameterGenerationId;
use crate::engine::CubeClRuntimeRoute;
use crate::{
    capture_parameters, capture_training_parameters, evaluate_loss, export_activation_cache,
    forward,
};

use super::{
    artifact_authentication::AuthenticatedInputs,
    capability_admission::{self, CapabilityRequirement},
    forward_request,
    gradient_snapshot::{self, GradientSnapshotBinding, SnapshotKind, SnapshotSources},
    graph_tensors::{self, GraphSources, HostTensor},
    operation_failure::OperationFailure,
    outcome_report, parameter_state, runtime_adapter,
    snapshot_json::{array, content, object},
    snapshot_producer::{self, SourceContext},
    verb_publication::{self, PreparedOutcome},
};

/// Prepares one admitted forward on its resolved runtime route; the dispatcher publishes it.
pub(super) fn prepare(
    request: &EngineRequest,
    authenticated: &AuthenticatedInputs,
    runtime_route: CubeClRuntimeRoute,
    source: Option<&SourceContext>,
) -> PreparedOutcome {
    let admission = match forward_request::admit(request).map_err(OperationFailure::usage)? {
        forward_request::ForwardAdmission::Single(admission) => admission,
        forward_request::ForwardAdmission::Sequence(configuration) => {
            return super::forward_sequence::prepare(
                request,
                authenticated,
                &configuration,
                runtime_route,
            );
        }
    };
    if let Some(role) = admission.unserved_role {
        return Err(OperationFailure::unimplemented(format!(
            "the forward {role} role is not served by the CubeCL engine yet"
        )));
    }
    let configuration = &admission.configuration;
    let adopted = parameter_state::adopt(request, authenticated)?;
    let sources =
        graph_tensors::sources(request, authenticated, configuration, admission.has_loss)?;
    let producer = admission
        .has_cache
        .then(|| snapshot_producer::actual(source, runtime_route))
        .transpose()?;
    let storage = request.requested_execution().storage_dtype();
    capability_admission::admit(runtime_route, CapabilityRequirement::Storage(storage))?;
    let product = runtime_adapter::run_on_route(runtime_route, "forward", |device| {
        run(
            device,
            configuration,
            &sources,
            admission.has_cache,
            adopted,
        )
    })?;
    publication(request, configuration, product, producer)
}

/// Encodes the completed product using only declared publication members.
fn publication(
    request: &EngineRequest,
    configuration: &AdmittedConfiguration,
    product: ForwardProduct,
    producer: Option<ProtocolJsonValue>,
) -> PreparedOutcome {
    let output = graph_tensors::activation_record(
        "output",
        &product.output.shape,
        &product.output.values,
        graph_tensors::stores_bfloat16(configuration),
    )?;
    let mut members = vec![kamerton_runner_support::PublishedMember::new(
        "output",
        graph_tensors::pack(vec![output])?,
    )];
    if let Some(loss) = product.loss {
        members.push(kamerton_runner_support::PublishedMember::new(
            "loss",
            graph_tensors::pack(vec![graph_tensors::loss_record(loss)?])?,
        ));
    }
    let (Some(cache), Some(producer)) = (product.cache, producer) else {
        return Ok((members, outcome_report::empty_provenance()));
    };
    let artifact = verb_publication::declared_output(request, "activation_cache", &cache.bytes)?;
    let snapshot = gradient_snapshot::project_record(
        request,
        configuration,
        (
            SnapshotKind::ActivationCache,
            GradientSnapshotBinding {
                generation: &cache.generation,
                fingerprint: &cache.fingerprint,
                payload: &cache.bytes,
                artifact: &artifact,
            },
            SnapshotSources {
                inputs: array([content(graph_tensors::declared(request, "input")?)]),
                target: ProtocolJsonValue::Null,
            },
        ),
        producer,
    )?;
    members.push(kamerton_runner_support::PublishedMember::with_sha256(
        "activation_cache",
        cache.bytes,
        artifact.sha256().to_owned(),
    ));
    Ok((members, cache_provenance(snapshot)))
}

/// Preserves the original numerical producer when a cache is first published or republished.
pub(super) fn cache_provenance(snapshot: ProtocolJsonValue) -> ProtocolJsonValue {
    object(vec![
        ("snapshots", array([snapshot])),
        ("train_steps", array([])),
        ("selftest", ProtocolJsonValue::Null),
        ("update_evidence", ProtocolJsonValue::Null),
        ("source_state_configuration_sha256", ProtocolJsonValue::Null),
    ])
}

/// The published prediction, the optional loss and the optional cache of one forward.
struct ForwardProduct {
    output: HostTensor<f32>,
    loss: Option<f32>,
    cache: Option<ExportedCache>,
}

/// One exported activation cache with the generation and fingerprint it is bound to.
struct ExportedCache {
    bytes: Vec<u8>,
    generation: String,
    fingerprint: String,
}

fn run(
    device: &cubecl::Device,
    configuration: &AdmittedConfiguration,
    sources: &GraphSources<'_>,
    with_cache: bool,
    adopted: Option<CubeClParameterGenerationId>,
) -> Result<ForwardProduct, OperationFailure> {
    let workload = *configuration
        .workload_configuration()
        .ok_or_else(|| OperationFailure::usage("forward requires a nonnull workload"))?;
    let parameters = &sources.parameters;
    let mut engine = if let Some(generation) = adopted {
        capture_training_parameters(
            device,
            configuration,
            (parameters.bytes, parameters.byte_count, parameters.sha256),
            generation,
        )?
    } else {
        capture_parameters(
            device,
            configuration,
            parameters.bytes,
            parameters.byte_count,
            parameters.sha256,
        )?
    };
    let result = forward(
        &mut engine,
        workload,
        &sources.input.shape,
        &sources.input.values,
        sources.batch_identity,
    )?;
    let loss = sources
        .target
        .as_ref()
        .map(|target| evaluate_loss(&engine, &result, &target.view(), sources.batch_identity))
        .transpose()?;
    let cache = if with_cache {
        let mut records =
            export_activation_cache(&engine, &result, configuration.configuration_sha256())
                .map_err(OperationFailure::failed)?;
        records.sort_by(|left, right| left.name().as_str().cmp(right.name().as_str()));
        Some(ExportedCache {
            bytes: graph_tensors::pack(records)?,
            generation: engine.parameter_generation_id().as_str().to_owned(),
            fingerprint: super::optimizer_transaction::source_fingerprint(&engine)?
                .as_str()
                .to_owned(),
        })
    } else {
        None
    };
    Ok(ForwardProduct {
        output: HostTensor {
            shape: result.output_shape().clone(),
            values: result.output_values().to_vec(),
        },
        loss,
        cache,
    })
}
