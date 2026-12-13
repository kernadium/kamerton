//! Real reset preparation and authenticated shared-codec discriminators.

use super::*;
use kamerton_contracts::v1::{
    OptimizerResetTensorAxis as Axis, OptimizerResetTensorMaterial as Material,
    decode_optimizer_reset_tensor_material,
};
use kamerton_cryptography::sha256_hex;

#[rstest::rstest]
#[case::nan(f32::NAN)]
#[case::infinity(f32::INFINITY)]
fn should_publish_exit_three_with_unchanged_state_when_reset_material_is_nonfinite(
    #[case] fault: f32,
) -> Result<(), Box<dyn Error>> {
    // Given: actual reset preparation consumes a correctly hashed nonfinite provider slice.
    let error = crate::runner::detected_reset_failure(fault)?;
    // When: unchanged parameters, optimizer and cache were verified at the real refusal.
    // Then: actual native failure publication reports exit3 without reset artifacts.
    publish_detected("reset-neurons", super::super::execution_failure(error))
}

#[test]
fn should_preserve_codec_discriminator_when_actual_shared_producer_detects_nan()
-> Result<(), Box<dyn Error>> {
    // Given: legitimate DTO, exact binding/digest, and an actual nonfinite FP32 payload.
    let payload = f32::NAN.to_le_bytes().to_vec();
    let material = Material::new(
        "weight".into(),
        Axis::Row,
        0,
        1,
        payload.clone(),
        sha256_hex(&payload),
    );
    // When: the actual SHARED producer returns its discriminator, then the local typed mapping runs.
    let error = decode_optimizer_reset_tensor_material(material, "weight", Axis::Row, 0, 1)
        .err()
        .ok_or("nonfinite shared material admitted")?;
    let local = crate::optimizer::OptimizerResetError::from(error);
    // Then: renaming only the producer's discriminator would break this actual-producer control.
    assert_eq!(super::super::execution_failure(local).0, 3);
    Ok(())
}
