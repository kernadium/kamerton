//! Host-only private projection controls, not framework or physical capture evidence.

use super::*;

#[test]
fn should_keep_batch_mean_unavailable_as_row_losses_when_batch_has_multiple_samples()
-> Result<(), Box<dyn std::error::Error>> {
    // Given: a host representation of two gradients and one actual scalar-loss slot.
    let mut signals = BackwardSignals {
        parameter_gradients: vec![series(&[1.0, -0.5])?, series(&[0.25])?].into_boxed_slice(),
        batch_identity: "host-representation-only".into(),
        batch_size: 3,
        scalar_loss: series(&[0.125])?,
    };
    // When: the same shape rule considers a multirow batch and a genuine one-row batch.
    assert!(signals.per_sample_losses().is_none());
    signals.batch_size = 1;
    // Then: only the one-row shape can expose the existing scalar as per-sample loss.
    assert_eq!(
        signals.per_sample_losses().ok_or("one row loss")?.values(),
        &[0.125]
    );
    assert_eq!(signals.parameter_gradients[0].values(), &[1.0, -0.5]);
    Ok(())
}

#[test]
fn should_bind_every_retained_value_when_private_backward_identity_is_encoded()
-> Result<(), Box<dyn std::error::Error>> {
    // Given: host-only immutable value projection; no native/framework evidence is claimed.
    let signals = || -> Result<BackwardSignals, BurnDiagnosticCaptureError> {
        Ok(BackwardSignals {
            parameter_gradients: vec![series(&[1.0, -0.5])?].into_boxed_slice(),
            batch_identity: "host-projection".into(),
            batch_size: 2,
            scalar_loss: series(&[0.125])?,
        })
    };
    let original = identity(&signals()?);
    // When: each private retained field changes independently.
    let mut changed = signals()?;
    changed.batch_identity.push('x');
    assert_ne!(identity(&changed), original);
    let mut changed = signals()?;
    changed.batch_size += 1;
    assert_ne!(identity(&changed), original);
    let mut changed = signals()?;
    changed.scalar_loss = series(&[0.25])?;
    assert_ne!(identity(&changed), original);
    let mut changed = signals()?;
    changed.parameter_gradients[0] = series(&[1.0, -0.25])?;
    // Then: actual value identity changes and nonfinite values refuse rather than fabricate evidence.
    assert_ne!(identity(&changed), original);
    assert!(series(&[f32::NAN]).is_err());
    Ok(())
}

fn identity(signals: &BackwardSignals) -> String {
    let mut identity = SnapshotIdentity::new("host-control", "config", "generation");
    signals.append_identity(&mut identity);
    identity.finish()
}
