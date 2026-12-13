//! Synthetic retained witness controls exercise the real evidence/product/refusal joins.
use super::*;
use kamerton_contracts::v1::CapabilityAnswer;

#[rstest::rstest]
#[case::observed_success(Some(true), false)]
#[case::observed_failure(Some(false), false)]
#[case::not_observed(None, false)]
#[case::execution_error(None, true)]
#[case::error_with_readback(Some(true), true)]
fn should_refuse_only_an_evidenced_false_when_storage_proof_changes(
    #[case] proof: Option<bool>,
    #[case] error: bool,
) -> Result<(), Box<dyn Error>> {
    // Given: a fixed synthetic observation, never a claim of device execution.
    let mut observed = observation();
    match proof {
        Some(true) => {}
        Some(false) => {
            observed.storage[0]
                .observed_bits
                .as_mut()
                .ok_or("readback absent")?[0] ^= 1
        }
        None => observed.storage[0].observed_bits = None,
    }
    observed.storage[0].error = error.then(|| "synthetic execution error".into());
    let answer = dtype_values(&observed)[0][0];
    // When: the actual guard and typed product consume exactly the same observation.
    let guard = super::super::super::ordinary_capability::evaluate_store(&observed, false);
    let product = prepare(&observed, &request(), &argv(), PRODUCER)?;
    verify(&product, &observed, &request(), &argv(), PRODUCER)?;
    if proof.is_none() || error {
        assert_eq!(answer, CapabilityAnswer::NotClaimed);
        assert!(matches!(guard, Err((1, _))));
        let row = product
            .result
            .predicate_rows()
            .iter()
            .find(|row| row.predicate_id().ends_with(".bf16.type_present"))
            .ok_or("unknown storage row absent")?;
        assert_eq!(row.predicate_value(), CapabilityAnswer::NotClaimed);
        assert!(row.evidence_reference().is_none());
        assert!(row.missing_proof().is_some_and(|proof| !proof.is_empty()));
        return Ok(());
    }
    let matrix = product
        .result
        .predicate_rows()
        .iter()
        .find(|row| {
            row.predicate_id()
                .ends_with(".bf16.native_matrix_core_on_this_device")
        })
        .ok_or("matrix row absent")?;
    assert_eq!(matrix.predicate_value(), CapabilityAnswer::NotClaimed);
    assert!(matrix.evidence_reference().is_none());
    let row = product
        .result
        .predicate_rows()
        .iter()
        .find(|row| row.predicate_id().ends_with(".bf16.type_present"))
        .ok_or("storage row absent")?;
    let reference = row.evidence_reference().ok_or("storage evidence absent")?;
    // Then: the stored false resolves and refuses under that exact dtype predicate, never a composite.
    assert_eq!(row.predicate_value(), answer);
    assert_eq!(reference.evidence_sha256(), product.reference.sha256());
    assert_bound_storage_value(&product, row.predicate_id(), answer)?;
    if proof == Some(false) {
        let (code, message) = guard.err().ok_or("failed witness admitted")?;
        let refusal =
            super::super::super::ordinary_capability::refusal_for_backend(&message, "burn_rocm")?;
        assert_eq!(code, 5);
        assert_eq!(refusal.capability_predicate_id(), row.predicate_id());
        assert!(!refusal.predicate_value());
    } else {
        assert!(guard.is_ok());
    }
    Ok(())
}

fn assert_bound_storage_value(
    product: &Product,
    predicate_id: &str,
    answer: CapabilityAnswer,
) -> Result<(), Box<dyn Error>> {
    let document = parse_json(&product.evidence)?;
    let ProtocolJsonValue::Array(rows) =
        field(&document, "predicates").ok_or("predicates absent")?
    else {
        return Err("predicate array absent".into());
    };
    let index = product
        .result
        .predicate_rows()
        .iter()
        .position(|row| row.predicate_id() == predicate_id)
        .ok_or("row index absent")?;
    assert_eq!(
        field(&rows[index], "predicate_value"),
        Some(answer.to_protocol_json())
    );
    Ok(())
}
