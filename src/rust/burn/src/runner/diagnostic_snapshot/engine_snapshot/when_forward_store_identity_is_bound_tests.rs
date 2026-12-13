//! Pure diagnostic value/identity projection controls, not device observations.

use super::*;
use crate::runner::diagnostic_snapshot::runtime_signals::{BlockSignals, RuntimeSignals};

fn runtime(
    batch: &str,
    shape: [usize; 2],
    value: f64,
) -> Result<RuntimeSignals, BurnDiagnosticCaptureError> {
    let matrix = || DiagnosticNumericMatrix::new(shape[0], shape[1], &[value; 4]);
    Ok(RuntimeSignals {
        batch_identity: batch.to_owned(),
        blocks: vec![BlockSignals {
            activation: matrix()?,
            gate_preactivation: matrix()?,
            residual_output: matrix()?,
        }]
        .into_boxed_slice(),
        final_activation: matrix()?,
    })
}

#[rstest::rstest]
#[case::batch_identity("batch-two", [2, 2], 0.5)]
#[case::matrix_shape("batch-one", [1, 4], 0.5)]
#[case::stored_value("batch-one", [2, 2], -0.5)]
fn should_bind_batch_shape_and_exact_stores_without_manufacturing_reverse_or_loss_sources(
    #[case] batch: &str,
    #[case] shape: [usize; 2],
    #[case] value: f64,
) -> Result<(), Box<dyn std::error::Error>> {
    // Given: pure typed forward-store values and fixed adjacent parameter authority.
    let parameters = vec![DiagnosticNumericSeries::new(&[0.5])?];
    let first = runtime("batch-one", [2, 2], 0.5)?;
    let identity = snapshot_identity("config", "generation", &parameters, Some(&first), None);
    // When: independently varying batch identity, row/column extents or a stored scalar.
    let changed = runtime(batch, shape, value)?;
    // Then: none of those distinct real value representations collapse to one snapshot identity.
    assert_ne!(
        identity,
        snapshot_identity("config", "generation", &parameters, Some(&changed), None)
    );
    let snapshot = BurnDiagnosticEngineSnapshot {
        configuration_sha256: "config".into(),
        parameter_generation_id: "generation".into(),
        snapshot_identity_sha256: identity,
        parameters: parameters.into_boxed_slice(),
        runtime: Some(first),
        backward: None,
    };
    assert!(
        snapshot
            .neuron_signal(0, DiagnosticNeuronSignal::Activation)
            .is_some()
    );
    assert!(
        snapshot
            .neuron_signal(0, DiagnosticNeuronSignal::GatePreactivation)
            .is_some()
    );
    assert!(
        snapshot
            .layer_signal(0, DiagnosticLayerSignal::Activation)
            .is_some()
    );
    assert!(
        snapshot
            .layer_signal(1, DiagnosticLayerSignal::Activation)
            .is_some()
    );
    assert!(
        snapshot
            .layer_signal(2, DiagnosticLayerSignal::Activation)
            .is_none()
    );
    assert!(
        snapshot
            .neuron_signal(0, DiagnosticNeuronSignal::Gradient)
            .is_none()
    );
    assert!(
        snapshot
            .layer_signal(0, DiagnosticLayerSignal::ActivationGradient)
            .is_none()
    );
    assert!(snapshot.parameter_gradient(0).is_none());
    assert!(snapshot.per_sample_losses().is_none());
    Ok(())
}

#[test]
fn should_keep_both_phase_values_when_authenticated_reverse_signals_are_joined()
-> Result<(), Box<dyn std::error::Error>> {
    // Given: explicit host-only value representations, not native capture evidence.
    let forward = BurnDiagnosticEngineSnapshot {
        configuration_sha256: "config".into(),
        parameter_generation_id: "generation".into(),
        snapshot_identity_sha256: "before-join".into(),
        parameters: vec![DiagnosticNumericSeries::new(&[0.5])?].into_boxed_slice(),
        runtime: Some(runtime("batch-one", [2, 2], 0.75)?),
        backward: None,
    };
    let backward = super::super::backward_signals::BackwardSignals {
        parameter_gradients: vec![DiagnosticNumericSeries::new(&[-0.25])?].into_boxed_slice(),
        batch_identity: "batch-one".into(),
        batch_size: 2,
        scalar_loss: DiagnosticNumericSeries::new(&[0.125])?,
    };
    // When: the same production immutable join binds both already-produced phase values.
    let joined = join_backward(forward, backward);
    // Then: forward stores/parameter gradients survive together, without nonleaf or row-loss fiction.
    assert_ne!(joined.snapshot_identity_sha256(), "before-join");
    assert_eq!(joined.parameter(0).ok_or("parameter")?.values(), &[0.5]);
    assert_eq!(
        joined.parameter_gradient(0).ok_or("gradient")?.values(),
        &[-0.25]
    );
    assert_eq!(
        joined
            .neuron_signal(0, DiagnosticNeuronSignal::Activation)
            .ok_or("activation")?
            .values()
            .values(),
        &[0.75; 4]
    );
    assert!(
        joined
            .neuron_signal(0, DiagnosticNeuronSignal::Gradient)
            .is_none()
    );
    assert!(
        joined
            .layer_signal(0, DiagnosticLayerSignal::ActivationGradient)
            .is_none()
    );
    assert!(joined.per_sample_losses().is_none());
    let original = joined.snapshot_identity_sha256().to_owned();
    assert_ne!(
        original,
        snapshot_identity(
            &joined.configuration_sha256,
            &joined.parameter_generation_id,
            &joined.parameters,
            None,
            joined.backward.as_ref(),
        )
    );
    assert_ne!(
        original,
        snapshot_identity(
            &joined.configuration_sha256,
            &joined.parameter_generation_id,
            &joined.parameters,
            joined.runtime.as_ref(),
            None,
        )
    );
    Ok(())
}
