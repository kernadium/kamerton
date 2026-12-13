//! Protocol failure classification for rust_cubecl engine, graph, and dense error conversions.

use std::error::Error;

use kamerton_configuration::ConfigurationError;
use kamerton_contracts::v1::DenseTensorRole;

use super::capability_refusal::CapabilityDenial;
use super::capability_registry::TARGET_IDENTITY;
use super::operation_failure::{OperationFailure, OperationFailureClass};
use crate::engine::CubeClRuntimeRoute;
use crate::{
    CubeClEngineStateError, CubeClExecutionError, CubeClGraphBackwardError, CubeClGraphError,
    CubeClGraphForwardError, CubeClGraphStage, CubeClGraphTensorRole,
    CubeClParameterInitializationError,
};

#[test]
fn should_classify_explicit_constructors_and_engine_state_errors_preserving_failure_classes()
-> Result<(), Box<dyn Error>> {
    // Given: explicit failure helpers, a capability denial, and typed engine-state refusals.
    let denial = CapabilityDenial::new(
        CubeClRuntimeRoute::HipAccelerator,
        None,
        TARGET_IDENTITY,
        "HIP target unavailable",
    );
    let refused = OperationFailure::refused(denial);
    let runtime_init = CubeClParameterInitializationError::Runtime {
        detail: "runtime compilation input absent".to_owned(),
    };
    let state_cases = [
        (
            CubeClEngineStateError::ParameterMaterialization(
                CubeClParameterInitializationError::NonFiniteValue,
            ),
            OperationFailureClass::NonFinite,
        ),
        (
            CubeClEngineStateError::ArtifactByteCountMismatch {
                declared: 16,
                actual: 8,
            },
            OperationFailureClass::Io,
        ),
        (
            CubeClEngineStateError::ParameterInventoryMismatch,
            OperationFailureClass::Usage,
        ),
        (
            CubeClEngineStateError::Configuration(ConfigurationError::Semantic(
                "invalid configuration",
            )),
            OperationFailureClass::Usage,
        ),
        (
            CubeClEngineStateError::ParameterMaterialization(runtime_init),
            OperationFailureClass::Failed,
        ),
    ];
    // When: construct explicit failures and convert each engine-state error.
    let explicit = [
        OperationFailure::classified(OperationFailureClass::NonFinite, "nan").class,
        OperationFailure::usage("bad role").class,
        OperationFailure::io("bad json").class,
        OperationFailure::failed("failed").class,
        OperationFailure::unimplemented("unserved").class,
    ];
    let converted: Vec<_> = state_cases
        .into_iter()
        .map(|(err, expected)| (OperationFailure::from(err), expected))
        .collect();
    // Then: every constructor, capability denial, and engine-state conversion preserves its class.
    assert_eq!(
        explicit,
        [
            OperationFailureClass::NonFinite,
            OperationFailureClass::Usage,
            OperationFailureClass::Io,
            OperationFailureClass::Failed,
            OperationFailureClass::Unimplemented,
        ]
    );
    assert_eq!(refused.class, OperationFailureClass::Failed);
    assert!(refused.denial.is_some());
    for (failure, expected) in &converted {
        assert_eq!(failure.class, *expected);
    }
    assert!(
        converted[4]
            .0
            .message
            .contains("runtime compilation input absent")
    );
    Ok(())
}

#[test]
fn should_classify_forward_graph_and_dense_errors_keeping_nonfinite_distinct() {
    // Given: forward refusals covering usage, nonfinite graph/dense, and runtime failure paths.
    let cases = [
        (
            CubeClGraphForwardError::MissingWorkload,
            OperationFailureClass::Usage,
        ),
        (
            CubeClGraphForwardError::InputShapeMismatch {
                expected_batch_size: 1,
                expected_input_width: 2,
                actual_batch_size: 1,
                actual_input_width: 3,
            },
            OperationFailureClass::Usage,
        ),
        (
            CubeClGraphForwardError::Graph(CubeClGraphError::NonFiniteHostInput {
                role: CubeClGraphTensorRole::ResidualStream,
                index: 0,
            }),
            OperationFailureClass::NonFinite,
        ),
        (
            CubeClGraphForwardError::Graph(CubeClGraphError::ClassIndexOutOfRange {
                batch_index: 0,
                class_index: 9,
                output_width: 2,
            }),
            OperationFailureClass::Usage,
        ),
        (
            CubeClGraphForwardError::Graph(CubeClGraphError::StaleOrMissingSoftmaxProbability),
            OperationFailureClass::Failed,
        ),
        (
            CubeClGraphForwardError::Dense(CubeClExecutionError::NonFiniteProjection { index: 1 }),
            OperationFailureClass::NonFinite,
        ),
        (
            CubeClGraphForwardError::Dense(CubeClExecutionError::NativeBinary32Unavailable),
            OperationFailureClass::Failed,
        ),
        (
            CubeClGraphForwardError::AllocationFailed,
            OperationFailureClass::Failed,
        ),
    ];
    // When: convert every forward refusal through OperationFailure::from.
    let observed: Vec<_> = cases
        .iter()
        .map(|(err, _)| OperationFailure::from(err.clone()).class)
        .collect();
    // Then: only nonfinite causes map to NonFinite, shape/class map to Usage, and rest Failed.
    let expected: Vec<_> = cases.iter().map(|(_, class)| *class).collect();
    assert_eq!(observed, expected);
}

#[test]
fn should_classify_backward_graph_and_dense_errors_keeping_nonfinite_distinct() {
    // Given: backward refusals covering target mismatch, nonfinite graph/dense, and stale state.
    let cases = [
        (
            CubeClGraphBackwardError::TargetLossMismatch,
            OperationFailureClass::Usage,
        ),
        (
            CubeClGraphBackwardError::TargetShapeMismatch,
            OperationFailureClass::Usage,
        ),
        (
            CubeClGraphBackwardError::Graph(CubeClGraphError::NonFiniteMaterialized {
                stage: CubeClGraphStage::Prediction,
                index: 2,
            }),
            OperationFailureClass::NonFinite,
        ),
        (
            CubeClGraphBackwardError::Dense(CubeClExecutionError::NonFiniteHostInput {
                role: DenseTensorRole::Input,
                index: 0,
            }),
            OperationFailureClass::NonFinite,
        ),
        (
            CubeClGraphBackwardError::Dense(CubeClExecutionError::NonFiniteResult { index: 3 }),
            OperationFailureClass::NonFinite,
        ),
        (
            CubeClGraphBackwardError::StaleOrMissingForwardAuthority,
            OperationFailureClass::Failed,
        ),
    ];
    // When: convert every backward refusal through OperationFailure::from.
    let observed: Vec<_> = cases
        .iter()
        .map(|(err, _)| OperationFailure::from(err.clone()).class)
        .collect();
    // Then: target mismatches map to Usage, nonfinite causes map to NonFinite, and stale Failed.
    let expected: Vec<_> = cases.iter().map(|(_, class)| *class).collect();
    assert_eq!(observed, expected);
}
