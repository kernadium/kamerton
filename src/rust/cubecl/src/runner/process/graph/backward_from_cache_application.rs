//! Executable `backward-from-cache` on the admitted HIP route (PROTOCOL-001
//! `phase_payload_bindings.backward-from-cache`, `phase_isolation.backward_from_cache`).
//!
//! Before any numerical work the forward producer report and the exact cache bytes are
//! authenticated and joined: one `activation_cache_v1` record bound to the supplied cache, the
//! complete configuration, the exact execution identities and rust_cubecl's own producer identity
//! (implementation, build and route). The explicit parameters must carry the snapshot's
//! fingerprint; the snapshot's generation is adopted. The cache is restored into a fresh forward
//! authority without running forward, and rust_cubecl's unchanged backward consumes it once. The gradient
//! snapshot names the cache's source input and the supplied target. The diagnostic-capture role
//! remains unimplemented.
use kamerton_configuration::AdmittedConfiguration;
use kamerton_contracts::v1::{EngineRequest, ProtocolJsonValue};
use kamerton_tensorpack::{TensorPackResourceBudget, TensorRecord, decode_tensorpack};

use crate::engine::CubeClRuntimeRoute;
use crate::{
    CubeClActivationCacheError, CubeClParameterGenerationId, backward, capture_training_parameters,
    restore_activation_cache,
};

use super::apply_inputs::{self, Input};
use super::capability_admission::{self, CapabilityRequirement};
use super::gradient_snapshot::{self, GradientSnapshotBinding, SnapshotKind, SnapshotSources};
use super::graph_tensors::{self, BackwardProduct, TargetTensor};
use super::producer_bindings::ActivationCacheEvidence;
use super::runtime_adapter;
use super::snapshot_json::content;
use super::snapshot_producer::{self, SourceContext};
use super::{
    artifact_authentication::AuthenticatedInputs, backward_from_cache_request,
    operation_failure::OperationFailure, verb_publication::PreparedOutcome,
};

/// Prepares one admitted backward-from-cache request; the dispatcher publishes it.
pub(super) fn prepare(
    request: &EngineRequest,
    authenticated: &AuthenticatedInputs,
    runtime_route: CubeClRuntimeRoute,
    source: Option<&SourceContext>,
) -> PreparedOutcome {
    let admission = backward_from_cache_request::admit(request).map_err(OperationFailure::usage)?;
    if let Some(role) = admission.unserved_role {
        return Err(OperationFailure::unimplemented(format!(
            "the backward-from-cache {role} role is not served by the CubeCL engine yet"
        )));
    }
    runtime_adapter::require_compiled_route(runtime_route)?;
    let configuration = &admission.configuration;
    let producer = snapshot_producer::actual(source, runtime_route)?;
    let input = |role: &str| apply_inputs::authenticated_input(request, authenticated, role);
    let cache = input("activation_cache")?;
    let evidence = super::cache_authority::admit(
        request,
        configuration,
        input("activation_cache_report")?.bytes,
        cache,
        &producer,
    )?;
    let storage = request.requested_execution().storage_dtype();
    capability_admission::admit(runtime_route, CapabilityRequirement::Storage(storage))?;
    let target = graph_tensors::target_tensor(request, authenticated, configuration, "target")?;
    let parameters = input("parameters")?;
    let product = runtime_adapter::run_on_route(runtime_route, "the operation", |device| {
        run(
            device,
            configuration,
            (parameters, cache),
            (&evidence, &target),
        )
    })?;
    publication(request, configuration, (&evidence, producer), product)
}

fn run(
    device: &cubecl::Device,
    configuration: &AdmittedConfiguration,
    (parameters, cache): (Input<'_>, Input<'_>),
    (evidence, target): (&ActivationCacheEvidence, &TargetTensor),
) -> Result<BackwardProduct, OperationFailure> {
    let workload = *configuration.workload_configuration().ok_or_else(|| {
        OperationFailure::usage("backward-from-cache requires a nonnull workload")
    })?;
    let generation = CubeClParameterGenerationId::parse(&evidence.parameter_generation_id)
        .ok_or_else(|| OperationFailure::io("cache generation is not a SHA-256"))?;
    let mut engine =
        capture_training_parameters(device, configuration, parameters.artifact(), generation)?;
    if super::optimizer_transaction::source_fingerprint(&engine)?.as_str()
        != evidence.parameter_fingerprint_sha256.as_ref()
    {
        return Err(OperationFailure::usage(
            "the parameters are not the ones the cache was produced from",
        ));
    }
    let records = cache_records(cache.bytes, cache.reference.sha256())?;
    let (forward, batch) = restore_activation_cache(
        &mut engine,
        workload,
        configuration.configuration_sha256(),
        records,
    )
    .map_err(restore_failure)?;
    if batch != evidence.input.sha256.as_ref() {
        return Err(OperationFailure::io(
            "the cache's batch is not its snapshot's source input",
        ));
    }
    let result = backward(&mut engine, &forward, &target.view(), &batch)?;
    BackwardProduct::from_result(&engine, &result)
}

/// Decodes the authenticated cache TensorPack; a malformed pack is a persisted-format error.
fn cache_records(bytes: &[u8], sha256: &str) -> Result<Vec<TensorRecord>, OperationFailure> {
    let byte_count = u64::try_from(bytes.len()).map_err(OperationFailure::io)?;
    let budget = TensorPackResourceBudget::new(byte_count, u32::MAX, byte_count);
    decode_tensorpack(bytes, sha256, budget).map_err(OperationFailure::io)
}

/// A malformed cache inventory or metadata is exit 4; another binding is a usage error.
fn restore_failure(error: CubeClActivationCacheError) -> OperationFailure {
    match error {
        CubeClActivationCacheError::Inventory | CubeClActivationCacheError::Metadata => {
            OperationFailure::io(error)
        }
        CubeClActivationCacheError::Binding => OperationFailure::usage(error),
        CubeClActivationCacheError::Forward(error) => error.into(),
        CubeClActivationCacheError::ForwardAuthority => OperationFailure::failed(error),
    }
}

fn publication(
    request: &EngineRequest,
    configuration: &AdmittedConfiguration,
    (evidence, producer): (&ActivationCacheEvidence, ProtocolJsonValue),
    product: BackwardProduct,
) -> PreparedOutcome {
    let outputs = graph_tensors::reverse_outputs(
        request,
        configuration,
        (&product.input_gradient, product.loss),
        product.gradients,
    )?;
    let snapshot = gradient_snapshot::project_record(
        request,
        configuration,
        (
            SnapshotKind::Gradient,
            GradientSnapshotBinding {
                generation: &product.generation,
                fingerprint: &product.fingerprint,
                payload: &outputs.gradient_snapshot,
                artifact: &outputs.snapshot_artifact,
            },
            SnapshotSources {
                inputs: evidence.inputs.clone(),
                target: content(graph_tensors::declared(request, "target")?),
            },
        ),
        producer,
    )?;
    graph_tensors::reverse_outcome(outputs, snapshot)
}
