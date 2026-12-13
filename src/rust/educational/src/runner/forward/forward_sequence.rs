//! Resident prediction over one loaded generation, shared by ordinary and framed requests.

use super::super::artifact_authentication::AuthenticatedInputs;
use super::super::operation_error::{OperationFailure, OperationFailureClass};
use super::super::publication::verb_publication::PublishedMembers;
use crate::configuration::AdmittedConfiguration;
use crate::engine::{
    GraphExecutionError, GraphPrediction, ResidentPredictionInput, ResidentPredictionOwner,
};
use crate::kernels::EducationalExecutionProfile;
use kamerton_contracts::v1::EngineRequest;
use kamerton_host_runner::{ordinary_session::PreparedSession, request_roles::forward_sequence};
use kamerton_runner_support::ordinary_session::SessionWorkMode;

pub(in crate::runner) fn prepare(
    request: &EngineRequest,
    authenticated: &AuthenticatedInputs,
    configuration: &AdmittedConfiguration,
    profile: EducationalExecutionProfile,
) -> Result<PublishedMembers, OperationFailure> {
    let mut prepared = PreparedForward::new(
        request,
        authenticated,
        configuration,
        profile,
        SessionWorkMode::Exact,
    )?;
    prepared.run(prepared.work_limit())?;
    prepared.finish()
}

/// The educational engine's loaded owner, bound inputs and last real prediction.
pub(in crate::runner) struct PreparedForward {
    owner: ResidentPredictionOwner,
    batches: Vec<ResidentPredictionInput>,
    last_prediction: Option<GraphPrediction>,
    tracker: forward_sequence::ForwardPrefixTracker,
}

impl PreparedForward {
    pub(in crate::runner) fn new(
        request: &EngineRequest,
        authenticated: &AuthenticatedInputs,
        configuration: &AdmittedConfiguration,
        profile: EducationalExecutionProfile,
        mode: SessionWorkMode,
    ) -> Result<Self, OperationFailure> {
        let sources = forward_sequence::sources(request).map_err(OperationFailure::usage)?;
        let control = authenticated
            .bytes(forward_sequence::CONTROL_ROLE)
            .ok_or_else(|| OperationFailure::io("forward control absent"))?;
        let work = forward_sequence::ForwardWork::decode(control, sources.len(), mode)
            .map_err(OperationFailure::usage)?;
        let workload = *configuration
            .workload_configuration()
            .ok_or_else(|| OperationFailure::usage("forward workload absent"))?;
        let engine = super::super::parameter_state::capture(request, authenticated, configuration)?;
        let owner = ResidentPredictionOwner::new(engine, workload, profile)?;
        let bound_inputs = sources
            .iter()
            .map(|source| {
                let input = super::forward_tensors::input_role(
                    request,
                    authenticated,
                    configuration,
                    source.name(),
                )?;
                owner
                    .bind_input(&input.view().map_err(OperationFailure::usage)?)
                    .map_err(OperationFailure::from)
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self {
            owner,
            batches: bound_inputs,
            last_prediction: None,
            tracker: forward_sequence::ForwardPrefixTracker::new(work),
        })
    }

    pub(in crate::runner) const fn work_limit(&self) -> usize {
        self.tracker.work_limit()
    }
}

impl PreparedSession for PreparedForward {
    type Product = PublishedMembers;
    type Failure = OperationFailure;

    fn run(&mut self, count: usize) -> Result<u64, OperationFailure> {
        let (prediction, completed) = self.tracker.run_prefix(
            &mut self.owner,
            &self.batches,
            count,
            |owner, input| owner.predict(input).map_err(prediction_failure),
            ResidentPredictionOwner::completed_forward_count,
        )?;
        self.last_prediction = Some(prediction);
        Ok(completed)
    }

    fn finish(mut self) -> Result<PublishedMembers, OperationFailure> {
        self.tracker
            .close_for_finish(self.owner.completed_forward_count())?;
        let prediction = self
            .last_prediction
            .ok_or_else(|| OperationFailure::failed("prepared prediction output absent"))?;
        Ok(vec![(
            "output",
            super::forward_tensors::output(prediction.output()?)?,
        )])
    }
}

/// Every source is admitted and bound before the first forward, so a later failure is never the
/// caller's usage error: a nonfinite result stays numerical, and anything else is a failure.
fn prediction_failure(error: GraphExecutionError) -> OperationFailure {
    let failure = OperationFailure::from(error);
    if matches!(failure.class, OperationFailureClass::NonFinite) {
        failure
    } else {
        OperationFailure::failed(failure)
    }
}

#[cfg(test)]
mod when_bound_prediction_fails_tests {
    use super::*;
    use crate::kernels::OperatorError;

    #[rstest::rstest]
    #[case::numerical(OperatorError::NonFiniteValue, true)]
    #[case::internal_shape(OperatorError::UnsupportedViewOrDType, false)]
    #[case::counter_overflow(OperatorError::ExtentOverflow, false)]
    fn should_keep_numerical_failures_and_not_report_native_defects_as_usage_when_a_bound_forward_fails(
        #[case] error: OperatorError,
        #[case] numerical: bool,
    ) {
        // Given: every source of the sequence was already admitted and bound.
        // When: the actual sequence boundary maps a native error.
        let failure = prediction_failure(error.into());
        // Then: a nonfinite result stays numerical; an internal defect is a reached failure.
        assert!(match failure.class {
            OperationFailureClass::NonFinite => numerical,
            OperationFailureClass::Failed => !numerical,
            _ => false,
        });
    }
}
