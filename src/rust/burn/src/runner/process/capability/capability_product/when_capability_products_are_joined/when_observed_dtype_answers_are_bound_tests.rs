//! Source-bound missing-proof disclosures and resolving proven native observations.

use super::*;
use kamerton_contracts::v1::CapabilityAnswer::{NotClaimed, Proven};

#[test]
#[cfg(feature = "rocm")]
fn should_bind_actual_values_without_turning_runtime_flags_into_matrix_claims()
-> Result<(), Box<dyn Error>> {
    // Given: synthetic retained BF16/FP32 witnesses without native-instruction proof.
    let observation = observation();
    let product = prepare(&observation, &request(), &argv(), PRODUCER)?;
    // When: only the value projection and exact product joins are exercised on the host.
    verify(&product, &observation, &request(), &argv(), PRODUCER)?;
    // Then: FP16 is absent from the denominator and no native matrix predicate is inferred.
    assert_eq!(
        dtype_values(&observation),
        [
            [Proven(true), Proven(true), NotClaimed],
            [Proven(true), NotClaimed, NotClaimed],
        ]
    );
    assert_eq!(
        product.reference.byte_count(),
        product.evidence.len().to_string()
    );
    assert_eq!(product.reference.sha256(), sha256_hex(&product.evidence));
    assert_eq!(
        product.result.selftest_fixture_roster_sha256(),
        sha256_hex(&super::super::super::declared_selftest::build_owned_roster()?)
    );
    let row = &product.result.device_rows()[0];
    assert_eq!(
        row.topology()
            .compute_unit_count()
            .value()
            .map(AsRef::as_ref),
        Some("7")
    );
    assert_eq!(row.topology().wave_width().slot_state(), "not_exposed");
    assert!(row.instruction_routes().is_empty());
    let document = parse_json(&product.evidence)?;
    projection_route::assert_requested_projection_route(&document)?;
    let predicates = field(&document, "predicates").ok_or("predicates absent")?;
    let ProtocolJsonValue::Array(predicates) = predicates else {
        return Err("rows absent".into());
    };
    for (index, row) in product.result.predicate_rows().iter().enumerate() {
        if row.predicate_value() == NotClaimed {
            assert!(row.evidence_reference().is_none());
            assert!(
                row.missing_proof()
                    .is_some_and(|proof| !proof.trim().is_empty())
            );
            assert_eq!(
                field(&predicates[index], "predicate_value"),
                Some(row.predicate_value().to_protocol_json())
            );
            continue;
        }
        let evidence = row.evidence_reference().ok_or("proven evidence absent")?;
        assert_eq!(
            evidence.evidence_json_pointer(),
            format!("/predicates/{index}/predicate_value")
        );
        assert_eq!(
            field(&predicates[index], "predicate_value"),
            Some(row.predicate_value().to_protocol_json())
        );
        assert_eq!(evidence.producer_argv(), argv());
        assert_eq!(evidence.producer_identity_sha256(), PRODUCER);
        assert_eq!(evidence.evidence_sha256(), product.reference.sha256());
        assert_eq!(
            evidence.evidence_byte_count(),
            product.reference.byte_count()
        );
        if row
            .predicate_id()
            .ends_with("native_matrix_core_on_this_device")
        {
            return Err("unproved ROCm native-matrix answer acquired evidence".into());
        }
    }
    Ok(())
}
