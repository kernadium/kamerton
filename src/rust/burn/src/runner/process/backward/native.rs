//! Actual retained Burn reverse and atomic two-artifact publication products.

use super::super::{PublishedPhase, graph, parameter_authority::Failure, snapshot};
use crate::engine::{BurnParameterGenerationId, backward};
use kamerton_configuration::AdmittedConfiguration;
use kamerton_contracts::v1::{
    ElementDataType, EngineRequest, ProtocolJsonValue,
    snapshot_json::{array, object},
};
use kamerton_runner_support::{AuthenticatedInputs, PublishedMember, RunnerInvocation};
use kamerton_tensorpack::{TensorName, TensorRecord, encode_tensorpack};

pub(in crate::process) fn prepare(
    invocation: &RunnerInvocation,
    request: &EngineRequest,
    authenticated: &AuthenticatedInputs,
    configuration: &AdmittedConfiguration,
    generation: Option<BurnParameterGenerationId>,
) -> Result<PublishedPhase, Failure> {
    let producer = snapshot::producer(
        invocation.source_context(),
        request.requested_execution().backend_id(),
    )?;
    let mut graph = graph::capture(request, authenticated, configuration, generation)?;
    let target = graph
        .target
        .as_ref()
        .ok_or_else(|| (2, "backward target absent".to_owned()))?;
    let result = backward(
        &mut graph.engine,
        &graph.prediction,
        &target.view(),
        &graph.batch_identity,
    )
    .map_err(super::super::outcome::execution_failure)?;
    let backward_output = backward_output(&result)?;
    let gradients = gradients(result.gradient_registry())?;
    let snapshot = snapshot::gradient(
        request,
        configuration,
        (
            result
                .gradient_registry()
                .source_parameter_generation_id()
                .as_str(),
            graph.fingerprint.as_str(),
        ),
        &gradients,
        producer,
    )?;
    let provenance = object(vec![
        ("snapshots", array([snapshot])),
        ("train_steps", array([])),
        ("selftest", ProtocolJsonValue::Null),
        ("update_evidence", ProtocolJsonValue::Null),
        ("source_state_configuration_sha256", ProtocolJsonValue::Null),
    ]);
    Ok((
        vec![
            PublishedMember::new("backward_output", backward_output),
            PublishedMember::new("gradient_snapshot", gradients),
        ],
        provenance,
    ))
}

pub(in crate::process) fn backward_output(
    result: &crate::engine::BurnGraphBackwardResult,
) -> Result<Vec<u8>, Failure> {
    let input = TensorRecord::new(
        TensorName::parse("input_gradient").map_err(failed)?,
        result.activation_data_type(),
        result.input_gradient_shape().dimensions().to_vec(),
        graph::stored_payload(
            result.input_gradient_values(),
            result.activation_data_type(),
        ),
    )
    .map_err(failed)?;
    let loss = TensorRecord::new(
        TensorName::parse("loss").map_err(failed)?,
        ElementDataType::Binary32,
        vec![],
        result.loss().to_le_bytes().to_vec(),
    )
    .map_err(failed)?;
    encode_tensorpack(vec![input, loss]).map_err(failed)
}

fn failed(error: impl core::fmt::Display) -> Failure {
    (1, error.to_string())
}

pub(in crate::process) fn gradients(
    registry: &crate::engine::BurnGradientRegistry,
) -> Result<Vec<u8>, Failure> {
    let gradients = registry
        .entries()
        .iter()
        .map(|entry| {
            TensorRecord::new(
                TensorName::parse(entry.canonical_name()).map_err(failed)?,
                ElementDataType::Binary32,
                entry.shape().dimensions().to_vec(),
                entry
                    .values()
                    .iter()
                    .flat_map(|value| value.to_le_bytes())
                    .collect(),
            )
            .map_err(failed)
        })
        .collect::<Result<Vec<_>, _>>()?;
    encode_tensorpack(gradients).map_err(failed)
}
