//! CPU-only projection checks; no physical device or success capability evidence is fabricated.

use super::*;
use burn::tensor::TensorData;

#[rstest::rstest]
#[case::empty("")]
#[case::bare_target("gfx1151")]
#[case::cpu_prefix("cpu_gfx1151")]
#[case::absent_target("hip-kernel_")]
#[case::trailing_space("hip-kernel_gfx1151 ")]
fn should_preserve_exact_runtime_target_suffix_and_refuse_absent_observation(#[case] text: &str) {
    // Given: the exact runtime fingerprint contains a target feature suffix.
    let fingerprint = "hip-kernel_gfx1151:xnack-";
    // When: extract the observed HIP architecture from the runtime fingerprint.
    let observed = architecture(fingerprint);
    // Then: its exact suffix survives, while absent or malformed observations refuse.
    assert_eq!(observed, Some("gfx1151:xnack-"));
    assert_eq!(architecture(text), None);
}

#[test]
fn should_separate_observed_bits_dtype_and_setup_failure_before_advertising_presence() {
    // Given: explicit retained scalar bits, with no live engine/device involved in this test.
    let expected = [1.0_f32, -2.0];
    let good = || Ok(TensorData::new(expected.to_vec(), [2]));
    // When: compare the finite readback against its requested dtype and retained bits.
    let observed = observe(good(), FloatDType::F32, &expected, None);
    // Then: exact finite readback alone passes; mismatches and failures remain false.
    assert!(observed.passed());
    assert!(!observe(good(), FloatDType::BF16, &expected, None).passed());
    assert!(!observe(good(), FloatDType::F32, &[1.0, 2.0], None).passed());
    assert!(
        !observe(
            good(),
            FloatDType::F32,
            &expected,
            Some("actual setup refusal".into())
        )
        .passed()
    );
    let failure = observe(
        Err("readback failed".into()),
        FloatDType::F32,
        &expected,
        None,
    );
    assert!(!failure.passed());
    assert_eq!(failure.error.as_deref(), Some("readback failed"));
    assert!(failure.observed_bits.is_none());
}
