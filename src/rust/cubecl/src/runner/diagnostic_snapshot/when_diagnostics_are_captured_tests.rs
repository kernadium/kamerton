//! CPU behavior and exact-value tests for explicit rust_cubecl diagnostic capture.

use std::error::Error;

use crate::engine::test_support::next_generation;

use cubecl::cpu::CpuDevice;
use kamerton_configuration::OptimizerVariant;
use kamerton_contracts::v1::TensorShape;
use kamerton_diagnostics::{
    DiagnosticError, DiagnosticEvidenceDisposition, DiagnosticInspection,
    DiagnosticNeuronCoordinate, DiagnosticResetPlanRequest, DiagnosticResetPolicy,
};

use super::{CubeClDiagnosticRuntimeEvidence, capture_diagnostic_snapshot};
use crate::engine::{CubeClGraphTarget, dump_state};
use crate::optimizer::OptimizerFreezeSelection;
use crate::runner::when_training_state_is_composed_tests::training_state;
use kamerton_diagnostics::{
    CompletedResetMaterialReplay, CompletedResetMaterialReplayRequest, CompletedResetMaterialSlice,
    CompletedResetMomentSnapshot, CompletedResetQ8Replay, CompletedResetQ8ReplayRequest,
    CompletedResetSnapshotSource, CompletedResetStateSnapshot, CompletedResetValidationRequest,
    CompletedResetValidationRule, inspect, propose_reset_plan, validate_completed_reset,
};

const POLICY_IDENTITY: &str = "eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee";

struct FirstNeuronPolicy;

struct NoSelectionPolicy;

struct MissingCompletedResetEvidence;

impl DiagnosticResetPolicy for FirstNeuronPolicy {
    fn policy_identity_sha256(&self) -> &str {
        POLICY_IDENTITY
    }

    fn select(
        &self,
        _inspection: &DiagnosticInspection,
    ) -> Result<Vec<DiagnosticNeuronCoordinate>, DiagnosticError> {
        Ok(vec![DiagnosticNeuronCoordinate::new(0, 0)])
    }
}

impl DiagnosticResetPolicy for NoSelectionPolicy {
    fn policy_identity_sha256(&self) -> &str {
        POLICY_IDENTITY
    }

    fn select(
        &self,
        _inspection: &DiagnosticInspection,
    ) -> Result<Vec<DiagnosticNeuronCoordinate>, DiagnosticError> {
        Ok(Vec::new())
    }
}

impl CompletedResetSnapshotSource for MissingCompletedResetEvidence {
    fn capture_authenticated(
        &self,
    ) -> Result<Option<CompletedResetStateSnapshot>, DiagnosticError> {
        Ok(None)
    }
}

impl CompletedResetMaterialReplay for MissingCompletedResetEvidence {
    fn replay(
        &self,
        _request: CompletedResetMaterialReplayRequest<'_>,
    ) -> Result<Option<Vec<CompletedResetMaterialSlice>>, DiagnosticError> {
        Ok(None)
    }
}

impl CompletedResetQ8Replay for MissingCompletedResetEvidence {
    fn replay(
        &self,
        _request: CompletedResetQ8ReplayRequest<'_>,
    ) -> Result<Option<CompletedResetMomentSnapshot>, DiagnosticError> {
        Ok(None)
    }
}

#[test]
fn should_refuse_missing_snapshot_when_cubecl_consumes_completed_reset_validation()
-> Result<(), Box<dyn Error>> {
    // Given: an rust_cubecl-owned live state and a shared authenticated empty reset plan.
    let state = training_state(
        &cubecl::Device::Cpu(CpuDevice),
        2,
        3,
        OptimizerVariant::AdamW32,
    )?;
    let snapshot = capture_diagnostic_snapshot(&state, None)?;
    let inspection = inspect(snapshot.inspection_request(state.configuration()))?;
    let plan = propose_reset_plan(DiagnosticResetPlanRequest::new(
        &inspection,
        &NoSelectionPolicy,
    ))?;
    let generation = state.engine().parameter_generation_id().clone();

    // When: rust_cubecl consumes the shared validator without a retained completed-reset snapshot.
    let observed = validate_completed_reset(CompletedResetValidationRequest {
        configuration: state.configuration(),
        initialization_record: state.initialization_record(),
        reset_plan: &plan,
        expected_action_identity_sha256: "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        before: &MissingCompletedResetEvidence,
        after: &MissingCompletedResetEvidence,
        material_replay: &MissingCompletedResetEvidence,
        q8_replay: &MissingCompletedResetEvidence,
    });

    // Then: the shared closed rule refuses the absent evidence without touching the live state.
    assert!(matches!(
        observed,
        Err(DiagnosticError::CompletedResetValidation(
            CompletedResetValidationRule::SnapshotAuthority
        ))
    ));
    assert_eq!(state.engine().parameter_generation_id(), &generation);
    Ok(())
}

#[test]
fn should_match_defined_metrics_and_remain_read_only_when_diagnostics_are_requested()
-> Result<(), Box<dyn Error>> {
    // Given: one complete forward/backward result over a live nonzero AdamW32 state.
    let mut state = training_state(
        &cubecl::Device::Cpu(CpuDevice),
        2,
        3,
        OptimizerVariant::AdamW32,
    )?;
    let shape = TensorShape::new(&[1, 2])?;
    let forward = state.forward(&shape, &[0.25, -0.5], "diagnostic-kat")?;
    let target = [0.0_f32; 2];
    let backward = state.backward(
        &forward,
        &CubeClGraphTarget::MeanSquaredError {
            shape: &shape,
            values: &target,
        },
        "diagnostic-kat",
    )?;
    let before = dump_state(state.engine())?;

    // When: rust_cubecl explicitly captures twice, inspects once, and asks a policy only for selection.
    let first = capture_diagnostic_snapshot(
        &state,
        Some(CubeClDiagnosticRuntimeEvidence::new(
            &forward,
            Some(&backward),
        )),
    )?;
    let second = capture_diagnostic_snapshot(
        &state,
        Some(CubeClDiagnosticRuntimeEvidence::new(
            &forward,
            Some(&backward),
        )),
    )?;
    assert_eq!(
        first.engine_snapshot_identity_sha256(),
        second.engine_snapshot_identity_sha256()
    );
    assert_eq!(
        first.optimizer_snapshot_identity_sha256(),
        second.optimizer_snapshot_identity_sha256()
    );
    let inspection = inspect(first.inspection_request(state.configuration()))?;
    let reset_plan = propose_reset_plan(DiagnosticResetPlanRequest::new(
        &inspection,
        &FirstNeuronPolicy,
    ))?;

    // Then: fixed-order binary64 metrics match the independent bits and no live bytes change.
    let activation = metric(&inspection, "per_neuron:0:0", "activation_statistics")?;
    assert_eq!(
        activation.disposition(),
        DiagnosticEvidenceDisposition::Observed
    );
    assert_eq!(
        finite_bits(activation)?,
        [
            0x3fb2_11e5_0000_0000,
            0x0000_0000_0000_0000,
            0x3fb2_11e5_0000_0000,
            0x3fb2_11e5_0000_0000,
        ]
    );
    assert_eq!(
        metric(&inspection, "per_weight_block:0:0", "moment_norms")?.disposition(),
        DiagnosticEvidenceDisposition::Observed
    );
    assert_eq!(
        reset_plan.selections(),
        &[DiagnosticNeuronCoordinate::new(0, 0)]
    );
    assert_eq!(reset_plan.policy_identity_sha256(), POLICY_IDENTITY);
    let after = dump_state(state.engine())?;
    assert_eq!(before, after);
    Ok(())
}

#[test]
fn should_refuse_old_graph_evidence_when_a_new_parameter_generation_is_adopted()
-> Result<(), Box<dyn Error>> {
    // Given: retained graph evidence followed by one successful runner-owned optimizer adoption.
    let mut state = training_state(
        &cubecl::Device::Cpu(CpuDevice),
        2,
        3,
        OptimizerVariant::AdamW32,
    )?;
    let shape = TensorShape::new(&[1, 2])?;
    let forward = state.forward(&shape, &[0.25, -0.5], "diagnostic-stale")?;
    let target = [0.0_f32; 2];
    let backward = state.backward(
        &forward,
        &CubeClGraphTarget::MeanSquaredError {
            shape: &shape,
            values: &target,
        },
        "diagnostic-stale",
    )?;
    let freeze = OptimizerFreezeSelection::new(state.configuration().model_configuration(), &[])?;
    let step = state.prepare_optimizer_step(
        backward.gradient_registry(),
        &freeze,
        &next_generation("when_diagnostics_are_captured_tests:1")?,
    )?;
    state.adopt_optimizer_step(step)?;

    // When: diagnostics is asked to combine the new live owner with old runtime evidence.
    let observed = capture_diagnostic_snapshot(
        &state,
        Some(CubeClDiagnosticRuntimeEvidence::new(
            &forward,
            Some(&backward),
        )),
    );

    // Then: generation authentication refuses before publishing a mixed snapshot.
    assert!(matches!(
        observed,
        Err(super::CubeClDiagnosticCaptureError::RuntimeEvidenceMismatch)
    ));
    Ok(())
}

#[test]
fn should_refuse_gradients_when_forward_evidence_comes_from_another_execution()
-> Result<(), Box<dyn Error>> {
    // Given: two same-generation executions deliberately reuse one valid batch identity.
    let mut state = training_state(
        &cubecl::Device::Cpu(CpuDevice),
        2,
        3,
        OptimizerVariant::AdamW32,
    )?;
    let shape = TensorShape::new(&[1, 2])?;
    let first_forward = state.forward(&shape, &[0.25, -0.5], "diagnostic-repeated")?;
    let target = [0.0_f32; 2];
    let first_backward = state.backward(
        &first_forward,
        &CubeClGraphTarget::MeanSquaredError {
            shape: &shape,
            values: &target,
        },
        "diagnostic-repeated",
    )?;
    let second_forward = state.forward(&shape, &[0.5, -0.25], "diagnostic-repeated")?;

    // When: diagnostic capture is given activations and gradients from different executions.
    let observed = capture_diagnostic_snapshot(
        &state,
        Some(CubeClDiagnosticRuntimeEvidence::new(
            &second_forward,
            Some(&first_backward),
        )),
    );

    // Then: opaque forward authority rejects the mixed snapshot before any evidence is published.
    assert!(matches!(
        observed,
        Err(super::CubeClDiagnosticCaptureError::RuntimeEvidenceMismatch)
    ));
    Ok(())
}

#[cfg(feature = "hip")]
#[test]
fn should_keep_hybrid_state_read_only_when_physical_hip_diagnostics_select_reset()
-> Result<(), Box<dyn Error>> {
    use cubecl::hip::AmdDevice;

    // Given: a physical HIP graph and nonzero hybrid-q8 optimizer state with retained gradients.
    let mut state = training_state(
        &cubecl::Device::Hip(AmdDevice::default()),
        64,
        64,
        OptimizerVariant::HybridBlockwiseAdamW8Bit,
    )?;
    let shape = TensorShape::new(&[1, 64])?;
    let input = (0..64)
        .map(|index| (index as f32 - 31.5) / 256.0)
        .collect::<Vec<_>>();
    let forward = state.forward(&shape, &input, "diagnostic-hip")?;
    let target = [0.0_f32; 64];
    let backward = state.backward(
        &forward,
        &CubeClGraphTarget::MeanSquaredError {
            shape: &shape,
            values: &target,
        },
        "diagnostic-hip",
    )?;
    let before = dump_state(state.engine())?;

    // When: the explicit diagnostic boundary captures, inspects, and selects one reset coordinate.
    let snapshot = capture_diagnostic_snapshot(
        &state,
        Some(CubeClDiagnosticRuntimeEvidence::new(
            &forward,
            Some(&backward),
        )),
    )?;
    let inspection = inspect(snapshot.inspection_request(state.configuration()))?;
    let reset_plan = propose_reset_plan(DiagnosticResetPlanRequest::new(
        &inspection,
        &FirstNeuronPolicy,
    ))?;

    // Then: physical evidence is observed while engine and optimizer generation remain untouched.
    assert_eq!(
        metric(&inspection, "per_neuron:0:0", "activation_statistics")?.disposition(),
        DiagnosticEvidenceDisposition::Observed
    );
    assert_eq!(
        metric(&inspection, "per_weight_block:0:0", "moment_norms")?.disposition(),
        DiagnosticEvidenceDisposition::Observed
    );
    assert_eq!(
        reset_plan.selections(),
        &[DiagnosticNeuronCoordinate::new(0, 0)]
    );
    assert_eq!(
        state.optimizer_state().parameter_generation_id(),
        state.engine().parameter_generation_id().as_str()
    );
    assert_eq!(before, dump_state(state.engine())?);
    Ok(())
}

fn metric<'inspection>(
    inspection: &'inspection DiagnosticInspection,
    subject: &str,
    field_suffix: &str,
) -> Result<&'inspection kamerton_diagnostics::DiagnosticMetric, Box<dyn Error>> {
    kamerton_diagnostics::inspection_test_support::find_diagnostic_metric(
        inspection,
        subject,
        field_suffix,
        "required rust_cubecl diagnostic metric is absent",
    )
}

fn finite_bits(
    metric: &kamerton_diagnostics::DiagnosticMetric,
) -> Result<Vec<u64>, Box<dyn Error>> {
    kamerton_diagnostics::inspection_test_support::diagnostic_finite_bits(metric)
}
