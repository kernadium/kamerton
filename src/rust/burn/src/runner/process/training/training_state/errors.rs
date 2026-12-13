//! Persisted representation failures remain distinct from authority contradictions.

use super::Failure;
use crate::optimizer::OptimizerStateLoadError as State;
use crate::runner::BurnOptimizerStateLoadError as Load;

pub(in crate::process) fn load(error: Load) -> Failure {
    if super::super::outcome::has_nonfinite_cause(&error) {
        return super::super::outcome::execution_failure(error);
    }
    let code = match &error {
        Load::State(State::NonFiniteStateValue) => 3,
        Load::Artifact(_)
        | Load::Ledger(_)
        | Load::TensorPack(_)
        | Load::DescriptorExtentOutOfBounds
        | Load::InvalidDescriptorSha256
        | Load::DescriptorByteCountMismatch { .. }
        | Load::DescriptorAuthenticationFailed
        | Load::PayloadAuthenticationFailed
        | Load::StateExtentMismatch { .. }
        | Load::State(State::InventoryMismatch | State::InvalidNumericDomain(_))
        | Load::LedgerExtentOutOfBounds => 4,
        Load::DescriptorMismatch
        | Load::CompatibilityMismatch(_)
        | Load::Configuration(_)
        | Load::Authority(_)
        | Load::State(State::AuthorityChanged | State::ExtentUnrepresentable)
        | Load::AuthorityChanged => 2,
        _ => 1,
    };
    (code, error.to_string())
}

#[test]
fn should_keep_format_authority_and_nonfinite_distinct_when_loader_refuses() {
    // Given: persisted representation failures, distinct from configuration or runtime failures.
    for error in [
        Load::PayloadAuthenticationFailed,
        Load::State(State::InventoryMismatch),
        Load::State(State::InvalidNumericDomain("blockwise-q8 state")),
    ] {
        // When: project the loader failure into the ordinary process taxonomy.
        let observed = load(error).0;
        // Then: persisted representation failures retain exit 4.
        assert_eq!(observed, 4);
    }
    for error in [
        Load::DescriptorMismatch,
        Load::CompatibilityMismatch("beta_one"),
    ] {
        assert_eq!(load(error).0, 2);
    }
    assert_eq!(load(Load::State(State::NonFiniteStateValue)).0, 3);
    assert_eq!(
        load(Load::Authority(
            crate::runner::BurnTrainingError::OptimizerStep {
                source: crate::OptimizerStepError::NonFiniteStepValue,
            }
        ))
        .0,
        3
    );
    assert_eq!(
        load(Load::ParameterCheckpoint(
            crate::BurnEngineStateError::NonFiniteMaterialized {
                canonical_name: "weight".into(),
                index: 0,
            }
        ))
        .0,
        3
    );
}
