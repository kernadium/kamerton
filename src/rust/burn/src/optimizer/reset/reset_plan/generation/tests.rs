//! CPU-only transaction identity controls, independent of candidate parameter contents.

use super::*;
use kamerton_configuration::{
    ParameterShapePlan, configuration_sha256, parse_configuration, validate_configuration,
};
use kamerton_contracts::v1::{NeuronResetGenerationEntry, NeuronResetGenerationLedger};
use std::error::Error;

#[test]
fn should_bind_reset_authority_and_selection_without_using_parameter_fingerprint()
-> Result<(), Box<dyn Error>> {
    // Given: one complete reset identity projection with deliberately fixed parameter contents.
    let bytes = crate::test_support::golden::read_current_golden_artifact(
        std::path::Path::new(crate::test_support::REPOSITORY_ROOT),
        "1a",
        "bf16",
        "configuration",
    )?;
    let configuration = validate_configuration(parse_configuration(
        &bytes,
        bytes.len() as u64,
        &configuration_sha256(&bytes),
    )?)?;
    let mut plan = OptimizerResetPlan {
        parameter_plan: ParameterShapePlan::new(configuration.model_configuration()),
        model: *configuration.model_configuration(),
        evidence: kamerton_host_optimizer::reset::ResetEvidencePlan {
            metadata: kamerton_host_optimizer::reset::OptimizerResetMetadata {
                current_generation: "a".repeat(64),
                prior_ledger_sha256: "b".repeat(64),
                action_identity_sha256: "d".repeat(64),
                initialization_event_identity_sha256: "c".repeat(64),
                policy_identity_sha256: None,
                parameter_seed_identity: "0x0000000000000123".into(),
            },
            advanced_ledger: NeuronResetGenerationLedger::root(&"c".repeat(64))?,
            slices: Vec::new(),
        },
    };
    let configuration_identity = configuration.configuration_sha256();
    let original = derive(&plan, configuration_identity)?;
    assert_eq!(original, derive(&plan, configuration_identity)?);
    assert_ne!(original, plan.evidence.metadata.current_generation);
    // When: derive a generation after each independent transaction authority change.
    let mut identities = vec![original, derive(&plan, &"e".repeat(64))?];
    plan.evidence.metadata.action_identity_sha256 = "f".repeat(64);
    identities.push(derive(&plan, configuration_identity)?);
    plan.evidence.metadata.current_generation = "0".repeat(64);
    identities.push(derive(&plan, configuration_identity)?);
    plan.evidence.metadata.policy_identity_sha256 = Some("1".repeat(64));
    identities.push(derive(&plan, configuration_identity)?);
    plan.evidence.metadata.prior_ledger_sha256 = "2".repeat(64);
    identities.push(derive(&plan, configuration_identity)?);
    plan.evidence.advanced_ledger = NeuronResetGenerationLedger::new(
        &"c".repeat(64),
        vec![NeuronResetGenerationEntry::new(0, 1, 1)?],
    )?;
    identities.push(derive(&plan, configuration_identity)?);
    let count = identities.len();
    identities.sort();
    identities.dedup();
    // Then: no authority mutation shares the original or another mutation's identity.
    assert_eq!(identities.len(), count);
    Ok(())
}
