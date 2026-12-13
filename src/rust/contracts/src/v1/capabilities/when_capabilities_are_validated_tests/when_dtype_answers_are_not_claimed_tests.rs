//! Closed third-answer values and non-weakening predicate, instruction and fact joins.

use super::*;
use crate::v1::{CapabilityAnswer, ProtocolJsonValue};
use rstest::rstest;

const MISSING: &str = "No emitted-instruction observation exists for this source-bound route.";

#[rstest]
#[case::bf16_present("bf16", "type_present")]
#[case::bf16_library("bf16", "library_accelerated")]
#[case::bf16_matrix("bf16", "native_matrix_core_on_this_device")]
#[case::fp32_present("fp32", "type_present")]
#[case::fp32_library("fp32", "library_accelerated")]
#[case::fp32_matrix("fp32", "native_matrix_core_on_this_device")]
fn should_preserve_unknown_answer_when_dtype_and_predicate_agree(
    #[case] dtype: &str,
    #[case] kind: &str,
) -> Result<(), Box<dyn Error>> {
    // Given: one complete proven result and one missing observation in its exact dtype scope.
    let registry = registry()?;
    let observed = unknown_result(&registry, dtype, kind, true, Vec::new())?;
    // When: the validated result is serialized without a fabricated evidence pointer.
    let bytes = canonicalize_protocol_json(&capabilities_to_json(&observed))?;
    let json = std::str::from_utf8(&bytes)?;
    // Then: the exact string survives and the unclaimed row has null evidence plus disclosure.
    let id = format!("{ROUTE}.{dtype}.{kind}");
    let row = observed
        .predicate_rows()
        .iter()
        .find(|row| row.predicate_id() == id)
        .ok_or("unknown row absent")?;
    assert_eq!(row.predicate_value(), CapabilityAnswer::NotClaimed);
    assert_eq!(row.predicate_value().proven_value(), None);
    assert!(row.evidence_reference().is_none());
    assert_eq!(row.missing_proof(), Some(MISSING));
    assert!(json.contains("\"evidence_reference\":null"));
    assert!(json.contains(&format!("\"missing_proof\":\"{MISSING}\"")));
    assert!(json.contains("\"predicate_value\":\"not_claimed\""));
    assert!(!json.contains("fp16"));
    Ok(())
}

#[rstest]
#[case::true_value(ProtocolJsonValue::Boolean(true), Some(CapabilityAnswer::Proven(true)))]
#[case::false_value(
    ProtocolJsonValue::Boolean(false),
    Some(CapabilityAnswer::Proven(false))
)]
#[case::unknown_value(ProtocolJsonValue::String("not_claimed".into()), Some(CapabilityAnswer::NotClaimed))]
#[case::string_true(ProtocolJsonValue::String("true".into()), None)]
#[case::string_false(ProtocolJsonValue::String("false".into()), None)]
#[case::wrong_case(ProtocolJsonValue::String("Not_Claimed".into()), None)]
#[case::blank(ProtocolJsonValue::String(" ".into()), None)]
#[case::null_value(ProtocolJsonValue::Null, None)]
#[case::number_value(ProtocolJsonValue::Number("0".into()), None)]
fn should_parse_only_exact_answers_when_json_types_are_varied(
    #[case] value: ProtocolJsonValue,
    #[case] expected: Option<CapabilityAnswer>,
) {
    // Given: one exact wire candidate, including adjacent coercion-shaped mutations.
    // When: the shared answer reader decodes its actual JSON type and spelling.
    let observed = CapabilityAnswer::from_protocol_json(&value);
    // Then: only the three closed values are admitted; no truthiness conversion is available.
    match expected {
        Some(expected) => {
            assert_eq!(observed, Ok(expected));
            assert_eq!(expected.to_protocol_json(), value);
        }
        None => assert_eq!(error_code(&observed), Some("invalid_capability_answer")),
    }
}

#[rstest]
#[case::empty("")]
#[case::space(" ")]
#[case::tabs("\t\n")]
fn should_reject_disclosure_when_missing_proof_is_blank(
    #[case] missing: &str,
) -> Result<(), Box<dyn Error>> {
    // Given: a registered dtype question and a blank disclosure.
    let registry = registry()?;
    // When: an unclaimed row is constructed with no proof.
    let observed = CapabilityPredicateRow::not_claimed(
        device_key(ROUTE)?,
        format!("{ROUTE}.bf16.type_present"),
        missing,
        &registry,
    );
    // Then: whitespace cannot satisfy the required exact missing-proof description.
    assert_eq!(error_code(&observed), Some("empty_identity"));
    Ok(())
}

#[test]
fn should_reject_unknown_when_an_evidence_reference_is_supplied() -> Result<(), Box<dyn Error>> {
    // Given: a real resolving evidence shape and an explicitly unclaimed dtype answer.
    let registry = registry()?;
    let device = device_key(ROUTE)?;
    // When: the boolean-evidence constructor receives an unknown answer.
    let observed = CapabilityPredicateRow::new(
        device.clone(),
        format!("{ROUTE}.bf16.type_present"),
        CapabilityAnswer::NotClaimed,
        runtime_evidence(&device, "query")?,
        &registry,
    );
    // Then: no synthetic resolving pointer can be attached to a missing observation.
    assert_eq!(error_code(&observed), Some("not_claimed_with_evidence"));
    Ok(())
}

#[test]
fn should_reject_unknown_when_registered_predicate_is_not_a_dtype_question()
-> Result<(), Box<dyn Error>> {
    // Given: a provider-wide strict-scalar predicate whose value remains boolean-only.
    let id = format!("{ROUTE}.execution_environment_strict_scalar_semantics");
    let registration =
        CapabilityPredicateRegistration::new(CapabilityPredicateRegistrationValues {
            provider_route_id: ROUTE.into(),
            dtype: None,
            predicate_kind: "execution_environment_strict_scalar_semantics".into(),
            predicate_id: id.clone().into(),
            evaluation_classification: "runtime_query".into(),
            unsupported_reason_code: "strict_scalar_semantics_not_supported".into(),
        })?;
    let registry = CapabilityRegistry::new(vec![registration])?;
    // When: an unknown answer is attempted on that provider-wide question.
    let observed = CapabilityPredicateRow::not_claimed(device_key(ROUTE)?, id, MISSING, &registry);
    // Then: the new dtype state cannot spread to strict-scalar/refusal semantics.
    assert_eq!(
        error_code(&observed),
        Some("not_claimed_non_dtype_predicate")
    );
    Ok(())
}

#[test]
fn should_reject_result_when_unknown_is_replaced_by_a_false_dtype_field()
-> Result<(), Box<dyn Error>> {
    // Given: an unclaimed native-matrix predicate, never a proven negative.
    let registry = registry()?;
    // When: the corresponding dtype answer is left false.
    let observed = unknown_result(
        &registry,
        "bf16",
        "native_matrix_core_on_this_device",
        false,
        Vec::new(),
    );
    // Then: exact joins detect unknown-to-false loss before publication.
    assert_eq!(error_code(&observed), Some("dtype_predicate_mismatch"));
    Ok(())
}

#[test]
fn should_reject_matrix_claim_when_native_answer_has_no_proof() -> Result<(), Box<dyn Error>> {
    // Given: a fully shaped claimed matrix route with tile evidence, but an unknown dtype answer.
    let registry = registry()?;
    let device = device_key(ROUTE)?;
    let tiles = CapabilityFactSlot::reported(
        vec![NativeMatrixTileShape::new("1", "1", "1")?],
        runtime_evidence(&device, "tiles")?,
    );
    let route = InstructionRoute::new("bf16", "test_matrix", "matrix", true, tiles)?;
    // When: complete result validation checks the instruction route's native capability.
    let observed = unknown_result(
        &registry,
        "bf16",
        "native_matrix_core_on_this_device",
        true,
        vec![route],
    );
    // Then: not_claimed never supplies matrix, tile, percentage or ablation proof.
    assert_eq!(error_code(&observed), Some("native_matrix_route_mismatch"));
    Ok(())
}

#[test]
fn should_reject_fact_reference_when_its_false_predicate_is_unknown() -> Result<(), Box<dyn Error>>
{
    // Given: a fact slot whose existing boolean-only false reference names a dtype question.
    let registry = registry()?;
    let valid = result(&registry, ROUTE, None)?;
    let device = valid.device_rows()[0].device_key().clone();
    let id = format!("{ROUTE}.bf16.type_present");
    let reference = CapabilityPredicateReference::new(id.as_str(), false, &registry)?;
    let wave = CapabilityFactSlot::not_applicable("dtype_not_present", reference, &registry)?;
    let topology = CapabilityTopology::new(
        valid.device_rows()[0]
            .topology()
            .compute_unit_count()
            .clone(),
        wave,
        cache_hierarchy(&device)?,
        valid.device_rows()[0]
            .topology()
            .shared_memory_size()
            .clone(),
    )?;
    let types = vec![
        DtypeCapabilityRow::new("bf16", CapabilityAnswer::NotClaimed, false, false)?,
        DtypeCapabilityRow::new("fp32", true, false, false)?,
    ];
    let mut predicates = valid.predicate_rows().to_vec();
    let index = predicates
        .iter()
        .position(|row| row.predicate_id() == id)
        .ok_or("row absent")?;
    predicates[index] =
        CapabilityPredicateRow::not_claimed(device.clone(), id, MISSING, &registry)?;
    // When: a valid local fact reference is joined to its unknown result predicate.
    let observed = CapabilitiesResult::new(
        ENGINE_PROTOCOL_CONTRACT_ID,
        ZERO_SHA,
        vec![CapabilityDeviceRow::new(
            device,
            topology,
            types,
            Vec::new(),
        )],
        predicates,
        valid.training_state_residency().clone(),
        &registry,
    );
    // Then: not-applicable still requires an actual proven false, not a missing observation.
    assert_eq!(error_code(&observed), Some("not_applicable_predicate_true"));
    Ok(())
}

fn unknown_result(
    registry: &CapabilityRegistry,
    dtype: &str,
    kind: &str,
    matching: bool,
    routes: Vec<InstructionRoute>,
) -> Result<CapabilitiesResult, CapabilityContractError> {
    let valid = result(registry, ROUTE, None)?;
    let original = &valid.device_rows()[0];
    let types = original
        .dtype_capabilities()
        .iter()
        .map(|row| {
            let answer = |candidate| {
                if matching && row.dtype() == dtype && candidate == kind {
                    Ok(CapabilityAnswer::NotClaimed)
                } else {
                    row.value_for_predicate_kind(candidate)
                }
            };
            DtypeCapabilityRow::new(
                row.dtype(),
                answer("type_present")?,
                answer("library_accelerated")?,
                answer("native_matrix_core_on_this_device")?,
            )
        })
        .collect::<Result<Vec<_>, _>>()?;
    let id = format!("{ROUTE}.{dtype}.{kind}");
    let predicates = valid
        .predicate_rows()
        .iter()
        .map(|row| {
            if row.predicate_id() == id {
                CapabilityPredicateRow::not_claimed(
                    row.device_key().clone(),
                    id.as_str(),
                    MISSING,
                    registry,
                )
            } else {
                Ok(row.clone())
            }
        })
        .collect::<Result<Vec<_>, _>>()?;
    CapabilitiesResult::new(
        ENGINE_PROTOCOL_CONTRACT_ID,
        ZERO_SHA,
        vec![CapabilityDeviceRow::new(
            original.device_key().clone(),
            original.topology().clone(),
            types,
            routes,
        )],
        predicates,
        valid.training_state_residency().clone(),
        registry,
    )
}
