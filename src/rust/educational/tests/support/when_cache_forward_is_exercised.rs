//! Optional retained caches remain target-independent and use native typed stores.

use crate::fixture::{Fixture, records};
use crate::training_fixture::{output, run_verb};
use kamerton_educational::configuration::LossIdentity;
use rstest::rstest;
use std::error::Error;

#[rstest]
#[case::fp32(false)]
#[case::bf16(true)]
fn should_publish_prediction_and_cache_when_configured_loss_is_null(
    #[case] bf16: bool,
) -> Result<(), Box<dyn Error>> {
    // Given: a lawful prediction-only configuration, with no target or requested loss output.
    let mut fixture = Fixture::new(bf16, None)?;
    fixture.outputs.insert(0, "activation_cache".into());
    assert!(!fixture.inputs.contains_key("target"));
    assert!(!fixture.outputs.iter().any(|role| role == "loss"));
    assert!(fixture.configuration.contains("\"loss_identity\":null"));
    // When: the actual forward process receives its real orchestration source/build binding.
    let process = run_verb(&fixture, "forward", true)?;
    // Then: prediction bytes and target-independent typed cache publish together, without a loss.
    assert_eq!(process.status.code(), Some(0), "{}", fixture.report()?);
    assert_eq!(output(&fixture, "output")?, fixture.expected_output);
    assert_eq!(
        fixture.output_names()?,
        [
            "activation_cache.tensorpack",
            "output.tensorpack",
            "report.json"
        ]
    );
    assert!(
        fixture
            .report()?
            .contains("\"target_artifact_identity\":null")
    );
    let cache = records(&output(&fixture, "activation_cache")?)?;
    assert!(
        cache
            .iter()
            .any(|record| record.name().as_str() == "blocks.00000001.residual")
    );
    Ok(())
}

#[rstest]
#[case::fp32_mse_cache_last(false, true, false)]
#[case::bf16_mse_cache_last(true, true, false)]
#[case::fp32_mse(false, false, false)]
#[case::bf16_mse(true, false, false)]
#[case::fp32_ce(false, false, true)]
#[case::bf16_ce(true, false, true)]
fn should_publish_target_independent_cache_with_exact_native_output(
    #[case] bf16: bool,
    #[case] cache_last: bool,
    #[case] ce: bool,
) -> Result<(), Box<dyn Error>> {
    // Given: A loss-bearing complete configuration with the required target and loss output.
    let kind = if ce {
        LossIdentity::SoftmaxCrossEntropy
    } else {
        LossIdentity::MeanSquaredError
    };
    let mut fixture = Fixture::new(bf16, Some(kind))?;
    let position = if cache_last { fixture.outputs.len() } else { 0 };
    fixture.outputs.insert(position, "activation_cache".into());
    // When: Forward explicitly requests retained intermediates, in nondefault output order.
    let process = run_verb(&fixture, "forward", true)?;
    // Then: Cache evidence has no target, while output/loss preserve ordinary numerical bytes.
    assert_eq!(process.status.code(), Some(0), "{}", fixture.report()?);
    assert_eq!(output(&fixture, "output")?, fixture.expected_output);
    assert_eq!(
        output(&fixture, "loss")?,
        *fixture.expected_loss.as_ref().ok_or("loss")?
    );
    let report = fixture.report()?;
    assert!(report.contains("\"target_artifact_identity\":null"));
    assert!(report.contains("\"type\":\"activation_cache_v1\""));
    let cache = records(&output(&fixture, "activation_cache")?)?;
    assert!(
        cache
            .iter()
            .any(|record| record.name().as_str() == "blocks.00000001.residual")
    );
    Ok(())
}

#[rstest]
#[case::without_cache(false)]
#[case::with_cache(true)]
fn should_refuse_configured_loss_without_the_required_loss_output(
    #[case] cache: bool,
) -> Result<(), Box<dyn Error>> {
    // Given: A loss-bearing configuration that unlawfully omits target and the required loss output.
    let mut fixture = Fixture::new(false, Some(LossIdentity::MeanSquaredError))?;
    fixture.inputs.remove("target");
    fixture.outputs.retain(|role| role != "loss");
    if cache {
        fixture.outputs.push("activation_cache".into());
    }
    // When: Forward applies the stamped NAMESPACE loss-identity iff loss-output admission.
    let process = run_verb(&fixture, "forward", false)?;
    // Then: Both ordinary prediction and cache-producing variants refuse before numerical work.
    assert_eq!(process.status.code(), Some(2), "{}", fixture.report()?);
    assert_eq!(fixture.output_names()?, ["report.json"]);
    Ok(())
}
