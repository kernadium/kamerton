//! Executable ordinary forward over authenticated bytes and existing native graph arithmetic.

use super::super::artifact_authentication::AuthenticatedInputs;
use super::super::operation_error::OperationFailure;
use super::super::publication::verb_publication::{
    PublishedMembers, empty_provenance, publish_outcome,
};
use super::{super::ArtifactPublicationPlan, forward_request, forward_tensors};
use crate::engine;
use crate::kernels::EducationalExecutionProfile;
use kamerton_contracts::v1::EngineRequest;
use kamerton_runner_support::ProcessFailure;

pub(in crate::runner) fn execute(
    request: &EngineRequest,
    request_sha256: &str,
    plan: &ArtifactPublicationPlan,
    authenticated: &AuthenticatedInputs,
    profile: EducationalExecutionProfile,
    source: Option<&super::super::snapshot::snapshot_producer::SourceContext>,
) -> Result<i32, ProcessFailure> {
    let outcome = if forward_request::admit(request).is_ok_and(|admission| admission.has_cache) {
        super::cache_forward::prepare(request, authenticated, profile, source)
    } else {
        prepare(request, authenticated, profile).map(|members| (members, empty_provenance()))
    };
    publish_outcome(request, request_sha256, plan, outcome)
}

pub(in crate::runner) fn prepare(
    request: &EngineRequest,
    authenticated: &AuthenticatedInputs,
    profile: EducationalExecutionProfile,
) -> Result<PublishedMembers, OperationFailure> {
    let admission = match forward_request::admit_any(request).map_err(OperationFailure::usage)? {
        forward_request::ForwardAdmission::Single(admission) => admission,
        forward_request::ForwardAdmission::Sequence(configuration) => {
            return super::forward_sequence::prepare(
                request,
                authenticated,
                &configuration,
                profile,
            );
        }
    };
    let configuration = &admission.configuration;
    let owner = super::super::parameter_state::capture(request, authenticated, configuration)?;
    let input = forward_tensors::input(request, authenticated, configuration)?;
    let target = admission
        .has_loss
        .then(|| forward_tensors::target(request, authenticated, configuration))
        .transpose()?;
    let target = target
        .as_ref()
        .map(forward_tensors::ForwardTarget::view)
        .transpose()?;
    let prediction = engine::predict(
        &owner,
        *configuration
            .workload_configuration()
            .ok_or_else(|| OperationFailure::usage("workload absent"))?,
        &input.view().map_err(OperationFailure::usage)?,
        target.as_ref(),
        profile,
    )?;
    let mut members = vec![("output", forward_tensors::output(prediction.output()?)?)];
    if let Some(loss) = prediction.loss() {
        members.push(("loss", forward_tensors::loss(loss)?));
    }
    Ok(members)
}
