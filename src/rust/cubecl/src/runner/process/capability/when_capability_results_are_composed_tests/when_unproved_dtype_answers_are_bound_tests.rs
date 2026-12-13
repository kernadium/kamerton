//! Actual host evidence keeps unknown matrix answers distinct from proven storage values.
use super::*;
use kamerton_contracts::v1::CapabilityAnswer;
use rstest::rstest;

#[rstest]
#[case::unobserved(None, true)]
#[case::no_readback(None, false)]
#[case::passed(Some(true), false)]
#[case::failed(Some(false), false)]
fn should_refuse_only_the_same_evidenced_false_when_storage_proof_changes(
    #[case] proof: Option<bool>,
    #[case] absent: bool,
) -> Result<(), Box<dyn Error>> {
    // Given: an actual host query followed by an explicit missing/failing-readback test mutation.
    let argv = producer_argv();
    let (_, _, original, snapshot) = host_product(&argv)?;
    let snapshot = if absent {
        snapshot.without_storage_witnesses()
    } else {
        snapshot.with_bf16_storage_observation(proof)?
    };
    let device = original.device_rows()[0].device_key().clone();
    let bytes = serialize(&snapshot, &device, PRODUCER_SHA256)?;
    let artifact = reference(&bytes);
    let producer = CapabilityProducer {
        argv: &argv,
        sha256: PRODUCER_SHA256,
    };
    let registry = registry()?;
    let result = compose(
        &snapshot,
        device,
        &artifact,
        producer,
        &registry,
        original.selftest_fixture_roster_sha256(),
    )?;
    assert!(verify(&bytes, &artifact, &result, producer, &snapshot));
    let row = result
        .predicate_rows()
        .iter()
        .find(|row| row.predicate_id().ends_with(".bf16.type_present"))
        .ok_or("storage row absent")?;
    // When: ordinary capability admission receives the exact values of those authenticated rows.
    let presence = result.device_rows()[0].dtype_capabilities();
    let decided = super::super::capability_admission::decide(
        snapshot.route(),
        true,
        [presence[0].type_present(), presence[1].type_present()],
        super::super::capability_admission::CapabilityRequirement::Storage("bf16"),
    );
    // Then: missing proof never refuses on capability grounds; a bound negative names precisely its row.
    if proof == Some(false) {
        let refusal = decided
            .err()
            .ok_or("failed witness admitted")?
            .denial
            .ok_or("false lacked capability denial")?
            .refusal(&registry)?;
        assert_eq!(row.predicate_value(), CapabilityAnswer::Proven(false));
        let bound = row.evidence_reference().ok_or("false proof absent")?;
        assert_eq!(
            super::super::capability_verification::resolve(
                &kamerton_contracts::v1::parse_json(&bytes)?,
                bound.evidence_json_pointer()
            ),
            Some(&kamerton_contracts::v1::ProtocolJsonValue::Boolean(false))
        );
        assert_eq!(refusal.capability_predicate_id(), row.predicate_id());
        assert!(!refusal.predicate_value());
    } else if proof.is_some() {
        assert!(decided.is_ok());
    } else {
        assert_eq!(row.predicate_value(), CapabilityAnswer::NotClaimed);
        assert!(row.evidence_reference().is_none());
        let failure = decided.err().ok_or("missing proof admitted")?;
        assert!(failure.denial.is_none());
        assert_eq!(
            failure.class,
            super::super::operation_failure::OperationFailureClass::Failed
        );
    }
    Ok(())
}

#[rstest]
#[case::library("library_accelerated")]
#[case::matrix("native_matrix_core_on_this_device")]
fn should_reject_a_fabricated_false_when_no_matrix_proof_was_captured(
    #[case] kind: &str,
) -> Result<(), Box<dyn Error>> {
    // Given: an actually queried host snapshot and its clean authenticated product.
    let argv = producer_argv();
    let (bytes, artifact, result, snapshot) = host_product(&argv)?;
    let producer = CapabilityProducer {
        argv: &argv,
        sha256: PRODUCER_SHA256,
    };
    assert!(verify(&bytes, &artifact, &result, producer, &snapshot));
    let row = result
        .predicate_rows()
        .iter()
        .find(|row| row.predicate_id().ends_with(&format!(".bf16.{kind}")))
        .ok_or("unknown row absent")?;
    assert_eq!(row.predicate_value(), CapabilityAnswer::NotClaimed);
    assert!(row.evidence_reference().is_none());
    assert_eq!(
        row.missing_proof(),
        Some(super::super::capability_result::MISSING_PROOF)
    );
    // When: only the missing matrix answer is changed, with every byte reference recomposed.
    let text = String::from_utf8(bytes)?;
    let changed = text.replacen(
        &format!("\"{kind}\":\"not_claimed\""),
        &format!("\"{kind}\":false"),
        1,
    );
    assert_ne!(text, changed);
    let rebound = reference(changed.as_bytes());
    let forged = compose(
        &snapshot,
        result.device_rows()[0].device_key().clone(),
        &rebound,
        producer,
        &registry()?,
        result.selftest_fixture_roster_sha256(),
    )?;
    // Then: a canonical, rebound false still lacks the observation that the row requires.
    assert!(!verify(
        changed.as_bytes(),
        &rebound,
        &forged,
        producer,
        &snapshot
    ));
    Ok(())
}
