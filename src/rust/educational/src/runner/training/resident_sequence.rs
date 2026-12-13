//! Educational ordinary train retains one native state across finite contiguous or cyclic chunks.

use super::{
    train_sequence::{PreparedStep, TrainProgress, TrainResult},
    training_state::TrainingState,
};
use crate::runner::{
    artifact_authentication::AuthenticatedInputs, operation_error::OperationFailure,
};
use crate::{
    configuration::{AdmittedConfiguration, ParameterShapePlan},
    optimizer::OptimizerFreezeSelection,
};
use kamerton_contracts::v1::EngineRequest;
use kamerton_host_runner::request_roles::{
    train_request::TrainAdmission,
    train_sequence::{self, TrainAdmissionSurface, TrainWork},
};

pub(in crate::runner) struct PreparedTrain {
    state: Option<TrainingState>,
    configuration: AdmittedConfiguration,
    freeze: OptimizerFreezeSelection,
    steps: Vec<PreparedStep>,
    progress: TrainProgress,
}

impl PreparedTrain {
    /// Admits and prepares a non-cyclic one-shot or session training owner.
    pub(in crate::runner) fn new(
        request: &EngineRequest,
        authenticated: &AuthenticatedInputs,
        admitted_source_configuration: &mut Option<String>,
    ) -> Result<Self, OperationFailure> {
        let admission = super::train_request::admit(request).map_err(OperationFailure::usage)?;
        let work = TrainWork::exact(admission.steps.len());
        Self::from_admission(
            request,
            authenticated,
            admitted_source_configuration,
            admission,
            work,
        )
    }

    /// Admits and prepares either a non-cyclic or cyclic `--session` training owner.
    pub(in crate::runner) fn new_session(
        request: &EngineRequest,
        authenticated: &AuthenticatedInputs,
        admitted_source_configuration: &mut Option<String>,
    ) -> Result<Self, OperationFailure> {
        let admission = train_sequence::admit_for_surface(request, TrainAdmissionSurface::Session)
            .map_err(OperationFailure::usage)?;
        let work = TrainWork::for_session(request, authenticated, admission.steps.len())?;
        Self::from_admission(
            request,
            authenticated,
            admitted_source_configuration,
            admission,
            work,
        )
    }

    fn from_admission(
        request: &EngineRequest,
        authenticated: &AuthenticatedInputs,
        admitted_source_configuration: &mut Option<String>,
        admission: TrainAdmission<'_>,
        work: TrainWork,
    ) -> Result<Self, OperationFailure> {
        let configuration = admission.configuration;
        let plan = ParameterShapePlan::new(configuration.model_configuration());
        let freeze = super::training_freeze::admit(
            super::training_state::bytes(authenticated, "freeze_selection")?,
            &plan,
        )?;
        let state = super::training_state::load(request, authenticated, &configuration)?;
        let source_configuration = state.source_configuration()?.to_owned();
        *admitted_source_configuration = Some(source_configuration.clone());
        let steps = super::train_sequence::prepare(
            request,
            authenticated,
            &configuration,
            admission.steps,
        )?;
        let progress = TrainProgress::for_work(&state, source_configuration, work, steps.len());
        Ok(Self {
            state: Some(state),
            configuration,
            freeze,
            steps,
            progress,
        })
    }

    pub(in crate::runner) fn source_configuration(&self) -> &str {
        self.progress.source_configuration()
    }

    pub(in crate::runner) const fn work_limit(&self) -> usize {
        self.progress.work_limit()
    }

    pub(in crate::runner) fn run(&mut self, count: usize) -> Result<u64, OperationFailure> {
        self.progress.run_prefix(
            &mut self.state,
            count,
            &self.configuration,
            &self.steps,
            &self.freeze,
        )
    }

    pub(in crate::runner) fn finish(mut self) -> Result<TrainResult, OperationFailure> {
        let (_state, result) =
            self.progress
                .finish(&mut self.state, &self.configuration, &self.steps)?;
        Ok(result)
    }
}
