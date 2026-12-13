//! Protocol failure classes for rust_cubecl graph operations; numerical failures stay distinct.

use crate::{
    CubeClEngineStateError, CubeClExecutionError, CubeClGraphBackwardError, CubeClGraphError,
    CubeClGraphForwardError, CubeClParameterInitializationError,
};

use super::capability_refusal::CapabilityDenial;

/// The report outcome class a graph-operation refusal maps to.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum OperationFailureClass {
    /// Caller request, configuration, or tensor semantics: exit 2.
    Usage,
    /// Authenticated bytes that are not a canonical container: exit 4.
    Io,
    /// A nonfinite input or result: exit 3.
    NonFinite,
    /// Execution refused after admission: exit 1.
    Failed,
    /// A recognized role or route this executable does not serve yet: exit 1 at the reached route.
    Unimplemented,
}

/// One classified refusal with its report message.
#[derive(Debug)]
pub(super) struct OperationFailure {
    pub(super) class: OperationFailureClass,
    pub(super) message: String,
    /// A capability denial publishes as an exit-5 refusal in place of the class's error report.
    pub(super) denial: Option<CapabilityDenial>,
    /// Authenticated producing configuration of a consumed state, even on refusal.
    pub(super) source_configuration: Option<String>,
}

impl OperationFailure {
    /// Classifies one refusal under an explicitly chosen outcome class.
    pub(super) fn classified(class: OperationFailureClass, message: impl ToString) -> Self {
        Self::new(class, message)
    }

    fn new(class: OperationFailureClass, message: impl ToString) -> Self {
        Self {
            class,
            message: message.to_string(),
            denial: None,
            source_configuration: None,
        }
    }

    /// Carries one evaluated-false registered predicate to the capability refusal report.
    pub(super) fn refused(denial: CapabilityDenial) -> Self {
        Self {
            denial: Some(denial),
            ..Self::new(
                OperationFailureClass::Failed,
                "capability predicate evaluated false",
            )
        }
    }

    pub(super) fn usage(message: impl ToString) -> Self {
        Self::new(OperationFailureClass::Usage, message)
    }

    pub(super) fn io(message: impl ToString) -> Self {
        Self::new(OperationFailureClass::Io, message)
    }

    pub(super) fn failed(message: impl ToString) -> Self {
        Self::new(OperationFailureClass::Failed, message)
    }

    pub(super) fn unimplemented(message: impl ToString) -> Self {
        Self::new(OperationFailureClass::Unimplemented, message)
    }

    pub(super) fn from_host(
        failure: kamerton_host_runner::operation_error::OperationFailure,
    ) -> Self {
        use kamerton_host_runner::operation_error::OperationFailureClass as HostClass;
        let class = match failure.class {
            HostClass::Usage => OperationFailureClass::Usage,
            HostClass::Io => OperationFailureClass::Io,
            HostClass::NonFinite => OperationFailureClass::NonFinite,
            HostClass::Failed => OperationFailureClass::Failed,
            HostClass::Unimplemented => OperationFailureClass::Unimplemented,
        };
        Self::new(class, failure.message)
    }
}

impl From<CubeClEngineStateError> for OperationFailure {
    fn from(value: CubeClEngineStateError) -> Self {
        let class = match &value {
            CubeClEngineStateError::ParameterMaterialization(
                CubeClParameterInitializationError::NonFiniteValue,
            ) => OperationFailureClass::NonFinite,
            CubeClEngineStateError::TensorPack(_)
            | CubeClEngineStateError::ArtifactByteCountMismatch { .. } => OperationFailureClass::Io,
            CubeClEngineStateError::ParameterInventoryMismatch
            | CubeClEngineStateError::Configuration(_) => OperationFailureClass::Usage,
            _ => OperationFailureClass::Failed,
        };
        Self::new(class, value)
    }
}

impl From<CubeClGraphForwardError> for OperationFailure {
    fn from(value: CubeClGraphForwardError) -> Self {
        let class = match &value {
            CubeClGraphForwardError::MissingWorkload
            | CubeClGraphForwardError::InputShapeMismatch { .. } => OperationFailureClass::Usage,
            CubeClGraphForwardError::Graph(error) => graph_class(error),
            CubeClGraphForwardError::Dense(error) => execution_class(error),
            _ => OperationFailureClass::Failed,
        };
        Self::new(class, value)
    }
}

impl From<CubeClGraphBackwardError> for OperationFailure {
    fn from(value: CubeClGraphBackwardError) -> Self {
        let class = match &value {
            CubeClGraphBackwardError::TargetLossMismatch
            | CubeClGraphBackwardError::TargetShapeMismatch => OperationFailureClass::Usage,
            CubeClGraphBackwardError::Graph(error) => graph_class(error),
            CubeClGraphBackwardError::Dense(error) => execution_class(error),
            _ => OperationFailureClass::Failed,
        };
        Self::new(class, value)
    }
}

/// Nonfinite values are numerical failures and an out-of-range class is caller semantics.
fn graph_class(error: &CubeClGraphError) -> OperationFailureClass {
    match error {
        CubeClGraphError::NonFiniteHostInput { .. }
        | CubeClGraphError::NonFiniteMaterialized { .. } => OperationFailureClass::NonFinite,
        CubeClGraphError::ClassIndexOutOfRange { .. } => OperationFailureClass::Usage,
        _ => OperationFailureClass::Failed,
    }
}

fn execution_class(error: &CubeClExecutionError) -> OperationFailureClass {
    match error {
        CubeClExecutionError::NonFiniteHostInput { .. }
        | CubeClExecutionError::NonFiniteProjection { .. }
        | CubeClExecutionError::NonFiniteResult { .. } => OperationFailureClass::NonFinite,
        _ => OperationFailureClass::Failed,
    }
}
