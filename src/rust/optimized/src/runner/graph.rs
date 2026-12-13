//! Ordinary native graph routes; cache/saved-gradient authority is independently joined.

use super::{
    publication::{Product, provenance},
    snapshots::{self, Phase},
    state, tensors,
};
use kamerton_contracts::v1::EngineRequest;
use kamerton_host_runner::{
    operation_error::OperationFailure,
    request_roles::{backward_request, forward_request},
    training_state::reference,
};
use kamerton_runner_support::{AuthenticatedInputs, RunnerInvocation};
use kamerton_tensorpack::encode_tensorpack;

pub(super) fn prepare(
    invocation: &RunnerInvocation,
    request: &EngineRequest,
    inputs: &AuthenticatedInputs,
) -> Result<Product, OperationFailure> {
    if request.verb() == "dump-activations" || request.verb() == "backward-from-cache" {
        return super::retained::prepare(invocation, request, inputs);
    }
    prepare_graph(Some(invocation), request, inputs)
}

pub(super) fn prepare_memory(
    request: &EngineRequest,
    inputs: &AuthenticatedInputs,
) -> Result<Product, OperationFailure> {
    prepare_graph(None, request, inputs)
}

fn prepare_graph(
    invocation: Option<&RunnerInvocation>,
    request: &EngineRequest,
    inputs: &AuthenticatedInputs,
) -> Result<Product, OperationFailure> {
    let forward = request.verb() == "forward";
    let configuration = if forward {
        forward_request::admit(request)
            .and_then(forward_request::ForwardAdmission::require_single)
            .map_err(OperationFailure::usage)?
            .configuration
    } else {
        let admission = backward_request::admit(request).map_err(OperationFailure::usage)?;
        if admission.unactivated_variant {
            return Err(OperationFailure::unimplemented(
                "diagnostic capture variant is not activated",
            ));
        }
        admission.configuration
    };
    let input = tensors::input(request, inputs, &configuration, "input")?;
    let batch = tensors::workload_batch(&configuration)?;
    let has_target = request
        .inputs()
        .iter()
        .any(|artifact| artifact.name() == "target");
    let target = has_target
        .then(|| tensors::target(request, inputs, &configuration, "target"))
        .transpose()?;
    let mut engine = state::graph(request, inputs, configuration)?;
    engine.forward(input, batch, reference(request, "input")?.sha256())?;
    let before_generation = engine.parameters().registry().generation_id().to_owned();
    let before_fingerprint = engine
        .parameters()
        .verified_fingerprint_sha256()?
        .to_owned();
    let members = capture_graph_members(request, &mut engine, target.as_ref(), forward)?;
    let evidence = if let Some(invocation) = invocation
        .filter(|_| !forward || members.iter().any(|(name, _)| *name == "activation_cache"))
    {
        snapshots::attach(
            invocation,
            request,
            &engine,
            &members,
            Phase {
                generation: &before_generation,
                fingerprint: &before_fingerprint,
                input: reference(request, "input")?,
                target: if forward {
                    None
                } else {
                    Some(reference(request, "target")?)
                },
            },
            forward,
        )?
    } else {
        provenance()
    };
    Ok(Product::ordinary(members, evidence))
}

fn capture_graph_members(
    request: &EngineRequest,
    engine: &mut crate::engine::Engine,
    target: Option<&tensors::TargetValues>,
    forward: bool,
) -> Result<super::publication::Members, OperationFailure> {
    let mut members = Vec::new();
    if forward {
        let output = engine
            .forward_state()
            .ok_or_else(|| OperationFailure::failed("forward state absent"))?
            .output()
            .record("output")?;
        members.push((
            "output",
            encode_tensorpack(vec![output]).map_err(OperationFailure::failed)?,
        ));
        if let Some(target) = target {
            members.push((
                "loss",
                encode_tensorpack(vec![tensors::loss_record(engine.loss(target.target())?)?])
                    .map_err(OperationFailure::failed)?,
            ));
        }
        if request
            .expected_outputs()
            .iter()
            .any(|output| output.name() == "activation_cache")
        {
            members.push(("activation_cache", engine.dump_cache()?));
        }
    } else {
        let target = target.ok_or_else(|| OperationFailure::usage("target absent"))?;
        let backward = engine.backward(target.target(), reference(request, "input")?.sha256())?;
        members.extend([
            ("backward_output", tensors::backward(&backward)?),
            ("gradient_snapshot", backward.gradients().dump()?),
        ]);
    }
    Ok(members)
}
