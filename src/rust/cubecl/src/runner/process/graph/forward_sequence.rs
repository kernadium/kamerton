//! One authenticated loaded prediction owner, shared by ordinary and framed requests.

use super::{
    artifact_authentication::AuthenticatedInputs, capability_admission, graph_tensors,
    operation_failure::OperationFailure, runtime_adapter,
};
use crate::engine::CubeClRuntimeRoute;
use kamerton_configuration::AdmittedConfiguration;
use kamerton_contracts::v1::{EngineRequest, ProtocolJsonValue};
use kamerton_host_runner::{ordinary_session::PreparedSession, request_roles::forward_sequence};
use kamerton_runner_support::ordinary_session::SessionWorkMode;

type Members = super::verb_publication::PublishedMembers;

pub(super) fn preflight(
    invocation: &kamerton_runner_support::RunnerInvocation,
    request: &EngineRequest,
) -> Result<(), OperationFailure> {
    forward_sequence::authenticate_control(invocation.request_path(), request)
        .map(|_| ())
        .map_err(OperationFailure::from_host)
}

pub(super) fn prepare(
    request: &EngineRequest,
    inputs: &AuthenticatedInputs,
    configuration: &AdmittedConfiguration,
    route: CubeClRuntimeRoute,
) -> Result<(Members, ProtocolJsonValue), OperationFailure> {
    let mut prepared = PreparedForward::new(
        request,
        inputs,
        configuration,
        route,
        SessionWorkMode::Exact,
    )?;
    prepared.run(prepared.work_limit())?;
    prepared.finish()
}

/// Native owner and host ingress retained between RUN frames; no borrowed request lifetime.
pub(super) struct PreparedForward {
    route: CubeClRuntimeRoute,
    tracker: forward_sequence::ForwardPrefixTracker,
    owner: crate::CubeClResidentPredictionOwner,
    batches: Vec<BoundInput>,
    output: Option<crate::CubeClResidentPredictionResult>,
    stores_bfloat16: bool,
}

struct BoundInput {
    tensor: graph_tensors::HostTensor<f32>,
    batch_identity: String,
}

struct ForwardCaptureContext<'a> {
    route: CubeClRuntimeRoute,
    request: &'a EngineRequest,
    inputs: &'a AuthenticatedInputs,
}

impl PreparedForward {
    pub(super) fn new(
        request: &EngineRequest,
        inputs: &AuthenticatedInputs,
        configuration: &AdmittedConfiguration,
        route: CubeClRuntimeRoute,
        mode: SessionWorkMode,
    ) -> Result<Self, OperationFailure> {
        let (batches, work, generation) =
            Self::decode_inputs(request, inputs, configuration, mode)?;
        runtime_adapter::require_compiled_route(route)?;
        capability_admission::admit(
            route,
            capability_admission::CapabilityRequirement::Storage(
                request.requested_execution().storage_dtype(),
            ),
        )?;
        runtime_adapter::run_on_route(route, "the operation", |device| {
            Self::capture(
                device,
                ForwardCaptureContext {
                    route,
                    request,
                    inputs,
                },
                configuration,
                batches,
                work,
                generation,
            )
        })
    }

    pub(super) const fn work_limit(&self) -> usize {
        self.tracker.work_limit()
    }

    #[cfg(test)]
    pub(super) fn set_completion_primitive(
        &mut self,
        primitive: std::sync::Arc<dyn crate::engine::completion::CubeClCompletionPrimitive>,
    ) {
        self.owner.set_completion_primitive(primitive);
    }

    #[cfg(test)]
    pub(super) fn new_on_device(
        device: &cubecl::Device,
        route: CubeClRuntimeRoute,
        request: &EngineRequest,
        inputs: &AuthenticatedInputs,
        configuration: &AdmittedConfiguration,
        mode: SessionWorkMode,
    ) -> Result<Self, OperationFailure> {
        let (batches, work, generation) =
            Self::decode_inputs(request, inputs, configuration, mode)?;
        Self::capture(
            device,
            ForwardCaptureContext {
                route,
                request,
                inputs,
            },
            configuration,
            batches,
            work,
            generation,
        )
    }

    fn decode_inputs<'a>(
        request: &'a EngineRequest,
        inputs: &'a AuthenticatedInputs,
        configuration: &AdmittedConfiguration,
        mode: SessionWorkMode,
    ) -> Result<
        (
            Vec<graph_tensors::StepBatch<'a>>,
            forward_sequence::ForwardWork,
            Option<crate::CubeClParameterGenerationId>,
        ),
        OperationFailure,
    > {
        let sources = forward_sequence::sources(request).map_err(OperationFailure::usage)?;
        let control = inputs
            .bytes(forward_sequence::CONTROL_ROLE)
            .ok_or_else(|| OperationFailure::io("forward control absent"))?;
        let work = forward_sequence::ForwardWork::decode(control, sources.len(), mode)
            .map_err(OperationFailure::usage)?;
        let batches = sources
            .iter()
            .map(|source| {
                graph_tensors::step_batch(request, inputs, configuration, (source.name(), None))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let generation = super::parameter_state::adopt(request, inputs)?;
        Ok((batches, work, generation))
    }

    fn capture(
        device: &cubecl::Device,
        context: ForwardCaptureContext<'_>,
        configuration: &AdmittedConfiguration,
        batches: Vec<graph_tensors::StepBatch<'_>>,
        work: forward_sequence::ForwardWork,
        generation: Option<crate::CubeClParameterGenerationId>,
    ) -> Result<Self, OperationFailure> {
        let parameters = graph_tensors::declared(context.request, "parameters")?;
        let bytes = context
            .inputs
            .bytes("parameters")
            .ok_or_else(|| OperationFailure::io("parameter bytes absent"))?;
        let byte_count = parameters
            .byte_count()
            .parse::<u64>()
            .map_err(OperationFailure::io)?;
        let engine = match generation {
            Some(generation) => crate::capture_training_parameters(
                device,
                configuration,
                (bytes, byte_count, parameters.sha256()),
                generation,
            ),
            None => crate::capture_parameters(
                device,
                configuration,
                bytes,
                byte_count,
                parameters.sha256(),
            ),
        }?;
        let workload = *configuration
            .workload_configuration()
            .ok_or_else(|| OperationFailure::usage("forward workload absent"))?;
        let owner = crate::CubeClResidentPredictionOwner::new(engine, workload)?;
        Ok(Self {
            route: context.route,
            tracker: forward_sequence::ForwardPrefixTracker::new(work),
            owner,
            batches: batches
                .into_iter()
                .map(|batch| BoundInput {
                    tensor: batch.input,
                    batch_identity: batch.batch_identity.to_owned(),
                })
                .collect(),
            output: None,
            stores_bfloat16: graph_tensors::stores_bfloat16(configuration),
        })
    }

    fn run_prefix(&mut self, count: usize) -> Result<u64, OperationFailure> {
        let mut numerical_failure = None;
        let (output, completed) = self
            .tracker
            .run_prefix(
                &mut self.owner,
                &self.batches,
                count,
                |owner, batch| {
                    owner
                        .predict(
                            &batch.tensor.shape,
                            &batch.tensor.values,
                            &batch.batch_identity,
                        )
                        .map_err(|error| {
                            numerical_failure = Some(OperationFailure::from(error));
                            kamerton_host_runner::operation_error::OperationFailure::failed(
                                "CubeCL resident execution failed",
                            )
                        })
                },
                crate::CubeClResidentPredictionOwner::completed_forward_count,
            )
            .map_err(|error| {
                numerical_failure.unwrap_or_else(|| OperationFailure::failed(error))
            })?;
        self.output = Some(output);
        Ok(completed)
    }
}

impl PreparedSession for PreparedForward {
    type Product = (Members, ProtocolJsonValue);
    type Failure = OperationFailure;

    fn run(&mut self, count: usize) -> Result<u64, OperationFailure> {
        runtime_adapter::contain_runtime_panic(self.route, "the operation", || {
            self.run_prefix(count)
        })
    }

    fn finish(mut self) -> Result<Self::Product, OperationFailure> {
        let route = self.route;
        runtime_adapter::contain_runtime_panic(route, "the operation", || {
            self.tracker
                .close_for_finish(self.owner.completed_forward_count())
                .map_err(OperationFailure::failed)?;
            let output = self
                .output
                .ok_or_else(|| OperationFailure::failed("prepared prediction output absent"))?;
            let record = graph_tensors::activation_record(
                "output",
                output.output_shape(),
                output.output_values(),
                self.stores_bfloat16,
            )?;
            Ok((
                vec![kamerton_runner_support::PublishedMember::new(
                    "output",
                    graph_tensors::pack(vec![record])?,
                )],
                super::outcome_report::empty_provenance(),
            ))
        })
    }
}

#[cfg(test)]
#[path = "when_sequences_are_admitted_tests.rs"]
mod when_sequences_are_admitted_tests;
