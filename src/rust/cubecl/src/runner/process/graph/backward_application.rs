//! Executable ordinary backward over authenticated parameters and exact sources.
//!
//! Bare parameters are a graph-only capture whose generation is their fingerprint; with a valid
//! `parameter_state_report` the capture adopts the producer's generation instead, and an invalid
//! report is refused rather than falling back (PROTOCOL-001 `graph_consumers`).
use kamerton_configuration::AdmittedConfiguration;
use kamerton_contracts::v1::EngineRequest;

use crate::CubeClParameterGenerationId;
use crate::engine::CubeClRuntimeRoute;
use crate::{backward, capture_parameters, capture_training_parameters, forward};

use super::{
    artifact_authentication::AuthenticatedInputs,
    backward_request,
    capability_admission::{self, CapabilityRequirement},
    gradient_snapshot::{self, GradientSnapshotBinding},
    graph_tensors::{self, BackwardProduct, GraphSources},
    operation_failure::OperationFailure,
    parameter_state, runtime_adapter,
    snapshot_producer::{self, SourceContext},
    verb_publication::PreparedOutcome,
};

/// Prepares one admitted backward on its resolved runtime route; the dispatcher publishes it.
pub(super) fn prepare(
    request: &EngineRequest,
    authenticated: &AuthenticatedInputs,
    runtime_route: CubeClRuntimeRoute,
    source: Option<&SourceContext>,
) -> PreparedOutcome {
    let admission = backward_request::admit(request).map_err(OperationFailure::usage)?;
    if let Some(role) = admission.unserved_role {
        return Err(OperationFailure::unimplemented(format!(
            "the backward {role} role is not served by the CubeCL engine yet"
        )));
    }
    let configuration = &admission.configuration;
    let sources = graph_tensors::sources(request, authenticated, configuration, true)?;
    let adopted = parameter_state::adopt(request, authenticated)?;
    let producer = snapshot_producer::actual(source, runtime_route)?;
    let storage = request.requested_execution().storage_dtype();
    capability_admission::admit(runtime_route, CapabilityRequirement::Storage(storage))?;
    let product = runtime_adapter::run_on_route(runtime_route, "backward", |device| {
        run(device, configuration, &sources, adopted)
    })?;
    let outputs = graph_tensors::reverse_outputs(
        request,
        configuration,
        (&product.input_gradient, product.loss),
        product.gradients,
    )?;
    let snapshot = gradient_snapshot::project(
        request,
        configuration,
        GradientSnapshotBinding {
            generation: &product.generation,
            fingerprint: &product.fingerprint,
            payload: &outputs.gradient_snapshot,
            artifact: &outputs.snapshot_artifact,
        },
        producer,
    )?;
    graph_tensors::reverse_outcome(outputs, snapshot)
}

fn run(
    device: &cubecl::Device,
    configuration: &AdmittedConfiguration,
    sources: &GraphSources<'_>,
    adopted: Option<CubeClParameterGenerationId>,
) -> Result<BackwardProduct, OperationFailure> {
    let workload = *configuration
        .workload_configuration()
        .ok_or_else(|| OperationFailure::usage("backward requires a nonnull workload"))?;
    let target = sources
        .target
        .as_ref()
        .ok_or_else(|| OperationFailure::usage("backward requires a target"))?;
    let parameters = &sources.parameters;
    let artifact = (parameters.bytes, parameters.byte_count, parameters.sha256);
    let mut engine = match adopted {
        Some(generation) => {
            capture_training_parameters(device, configuration, artifact, generation)?
        }
        None => capture_parameters(device, configuration, artifact.0, artifact.1, artifact.2)?,
    };
    let prediction = forward(
        &mut engine,
        workload,
        &sources.input.shape,
        &sources.input.values,
        sources.batch_identity,
    )?;
    let result = backward(
        &mut engine,
        &prediction,
        &target.view(),
        sources.batch_identity,
    )?;
    BackwardProduct::from_result(&engine, &result)
}
