//! Closed-shape, producer, denominator, and topology mutations for capability evidence.

use kamerton_contracts::v1::{
    CapabilitiesResult, CapabilityDeviceRow, CapabilityEvidenceReference, CapabilityEvidenceValues,
    CapabilityFactSlot, CapabilityPredicateRow, CapabilityTopology, ENGINE_PROTOCOL_CONTRACT_ID,
    canonicalize_protocol_json,
};
use rstest::rstest;

use super::{
    capability_evidence_test_support::{
        PRODUCER_SHA256, TestResult, artifact_for_bytes, evidence_values, given_product,
        producer_argv, reauthenticate, replace_first, require_ok, require_some, verify_evidence,
    },
    capability_evidence_verification::verify,
    capability_result::{self, CapabilityProduct},
};
use crate::random_number_generation::StrictNormalMath;

const RUNTIME_PREDICATE_ID: &str =
    "rust_educational.cpu_scalar.project_owned_scalar.bf16.type_present";

#[test]
fn should_reject_evidence_when_device_denominator_is_empty() -> TestResult {
    // Given: a structurally valid result without the executable scalar device.
    let product = given_product()?;
    let registry = require_ok(capability_result::registry(), "production registry")?;
    let empty = require_ok(
        CapabilitiesResult::new(
            ENGINE_PROTOCOL_CONTRACT_ID,
            PRODUCER_SHA256,
            vec![],
            vec![],
            super::training_state_residency::declared()?,
            &registry,
        ),
        "empty generic capability result",
    )?;

    // When: the verifier checks the route-owned device denominator.
    let accepted = verify_evidence(&product.evidence_bytes, &product.evidence_reference, &empty);

    // Then: this executable route cannot accept a zero-device denominator.
    assert!(!accepted);
    Ok(())
}

#[test]
fn should_reject_topology_when_pointer_targets_same_valued_fact() -> TestResult {
    // Given: compute-unit non-exposure points at the identical L1-capacity result.
    let product = given_product()?;
    let result = swap_topology_pointer(&product)?;

    // When: the verifier rejoins the mutated result with retained evidence.
    let accepted = verify_evidence(
        &product.evidence_bytes,
        &product.evidence_reference,
        &result,
    );

    // Then: equal non-exposure text cannot satisfy another topology fact.
    assert!(!accepted);
    Ok(())
}

#[rstest]
#[case::top_level("{", "{\"aaa\":false,")]
#[case::device_key("\"device_key\":{", "\"device_key\":{\"aaa\":false,")]
#[case::target_identity("\"target_identity\":{", "\"target_identity\":{\"aaa\":false,")]
#[case::dtype_row("\"dtype_predicates\":[{", "\"dtype_predicates\":[{\"aaa\":false,")]
#[case::provider_row(
    "\"provider_predicates\":[{",
    "\"provider_predicates\":[{\"aaa\":false,"
)]
#[case::topology_row("\"topology_queries\":[{", "\"topology_queries\":[{\"aaa\":false,")]
fn should_reject_canonical_evidence_when_closed_object_has_extra_field(
    #[case] before: &str,
    #[case] after: &str,
) -> TestResult {
    // Given: one re-authenticated canonical object with an adjacent extra member.
    let product = given_product()?;
    let altered = replace_first(&product.evidence_bytes, before, after)?;
    assert_canonical(&altered)?;
    let (artifact, result) = reauthenticate(&product, &altered)?;

    // When: the verifier checks the exact evidence member denominator.
    let accepted = verify_evidence(&altered, &artifact, &result);

    // Then: top-level and every nested evidence object remain closed.
    assert!(!accepted);
    Ok(())
}

#[derive(Clone, Copy, Debug)]
enum StrictProviderMutation {
    Missing,
    Null,
    Foreign,
}

#[rstest]
#[case::missing(StrictProviderMutation::Missing)]
#[case::null(StrictProviderMutation::Null)]
#[case::foreign(StrictProviderMutation::Foreign)]
fn should_reject_true_strict_predicate_when_provider_identity_is_invalid(
    #[case] mutation: StrictProviderMutation,
) -> TestResult {
    // Given: true strict evidence with a missing, null, or foreign provider identity.
    let product = given_product()?;
    let altered = mutate_strict_provider(&product.evidence_bytes, mutation)?;
    assert_canonical(&altered)?;
    let (artifact, result) = reauthenticate(&product, &altered)?;

    // When: the verifier binds the provider to the strict predicate value.
    let accepted = verify_evidence(&altered, &artifact, &result);

    // Then: true requires the exact admitted StrictNormalMath identity.
    assert!(!accepted);
    Ok(())
}

#[test]
fn should_accept_null_strict_provider_when_predicate_is_false() -> TestResult {
    // Given: an explicitly synthetic failed observation, never a substitute successful runtime.
    let product = given_product()?;
    let assessment = product.snapshot.strict_scalar_assessment()?;
    let mut witnesses = *assessment.witnesses();
    witnesses[0] = crate::random_number_generation::StrictScalarWitnessResult::new(0, 1);
    let failed = crate::random_number_generation::StrictScalarAssessment::new(witnesses);
    let snapshot = product
        .snapshot
        .clone()
        .with_failed_assessment_control(failed);
    let registry = capability_result::registry()?;
    let altered = require_ok(
        super::capability_evidence::serialize(
            &snapshot,
            product.result.device_rows()[0].device_key(),
            PRODUCER_SHA256,
        ),
        "complete failed observation projection",
    )?;
    let artifact = artifact_for_bytes(&product.evidence_reference, &altered);
    let false_result = require_ok(
        capability_result::compose_result(
            &snapshot,
            product.result.device_rows()[0].device_key().clone(),
            &artifact,
            capability_result::ProducerMetadata {
                argv: producer_argv(),
                identity_sha256: PRODUCER_SHA256,
                selftest_fixture_roster_sha256: product.result.selftest_fixture_roster_sha256(),
            },
            &registry,
        ),
        "complete false result",
    )?;

    // When: the verifier evaluates the false/null alternative bound to all25 retained observations.
    let accepted = verify(
        &altered,
        &artifact,
        &false_result,
        PRODUCER_SHA256,
        &producer_argv(),
        &snapshot,
    );

    // Then: null is the exact provider representation when strict support is false.
    assert!(accepted);
    Ok(())
}

#[test]
fn should_reject_reference_when_producer_argv_is_foreign_but_valid() -> TestResult {
    // Given: one runtime reference with a nonempty shell-free but foreign producer argv.
    let product = given_product()?;
    let altered = replace_runtime_row(
        &product.result,
        RUNTIME_PREDICATE_ID,
        true,
        vec!["foreign-capability-producer".into()].into_boxed_slice(),
    )?;

    // When: the verifier compares every reference with the trusted runner invocation.
    let accepted = verify_evidence(
        &product.evidence_bytes,
        &product.evidence_reference,
        &altered,
    );

    // Then: structurally valid foreign argv cannot authenticate the evidence.
    assert!(!accepted);
    Ok(())
}

fn swap_topology_pointer(product: &CapabilityProduct) -> TestResult<CapabilitiesResult> {
    let registry = require_ok(capability_result::registry(), "production registry")?;
    let device = &product.result.device_rows()[0];
    let topology = device.topology();
    let source = require_some(
        topology.compute_unit_count().non_exposure_evidence(),
        "compute-unit evidence",
    )?;
    let target = require_some(
        topology
            .cache_hierarchy()
            .l1()
            .capacity()
            .non_exposure_evidence(),
        "L1-capacity evidence",
    )?;
    let altered_reference = require_ok(
        CapabilityEvidenceReference::runtime_query(
            evidence_values(source, target.evidence_json_pointer()),
            require_some(source.query_id(), "topology query identity")?,
            device.device_key().clone(),
        ),
        "topology pointer mutation",
    )?;
    let altered_compute = require_ok(
        CapabilityFactSlot::<Box<str>>::not_exposed(
            require_some(
                topology.compute_unit_count().reason_code(),
                "compute-unit reason",
            )?,
            altered_reference,
        ),
        "topology slot mutation",
    )?;
    let altered_topology = require_ok(
        CapabilityTopology::new(
            altered_compute,
            topology.wave_width().clone(),
            topology.cache_hierarchy().clone(),
            topology.shared_memory_size().clone(),
        ),
        "altered topology",
    )?;
    let altered_device = CapabilityDeviceRow::new(
        device.device_key().clone(),
        altered_topology,
        device.dtype_capabilities().to_vec(),
        device.instruction_routes().to_vec(),
    );
    Ok(require_ok(
        CapabilitiesResult::new(
            product.result.dtype_denominator_id(),
            product.result.selftest_fixture_roster_sha256(),
            vec![altered_device],
            product.result.predicate_rows().to_vec(),
            super::training_state_residency::declared()?,
            &registry,
        ),
        "topology pointer result",
    )?)
}

fn replace_runtime_row(
    result: &CapabilitiesResult,
    predicate_id: &str,
    predicate_value: bool,
    producer_arguments: Box<[Box<str>]>,
) -> TestResult<CapabilitiesResult> {
    let registry = require_ok(capability_result::registry(), "production registry")?;
    let mut rows = result.predicate_rows().to_vec();
    let index = require_some(
        rows.iter()
            .position(|row| row.predicate_id() == predicate_id),
        "runtime predicate row",
    )?;
    let source = &rows[index];
    let reference = source
        .evidence_reference()
        .ok_or("proven evidence absent")?;
    let altered_reference = require_ok(
        CapabilityEvidenceReference::runtime_query(
            CapabilityEvidenceValues {
                producer_argv: producer_arguments,
                ..evidence_values(reference, reference.evidence_json_pointer())
            },
            require_some(reference.query_id(), "runtime query identity")?,
            source.device_key().clone(),
        ),
        "runtime evidence mutation",
    )?;
    rows[index] = require_ok(
        CapabilityPredicateRow::new(
            source.device_key().clone(),
            source.predicate_id(),
            predicate_value,
            altered_reference,
            &registry,
        ),
        "runtime predicate mutation",
    )?;
    Ok(require_ok(
        CapabilitiesResult::new(
            result.dtype_denominator_id(),
            result.selftest_fixture_roster_sha256(),
            result.device_rows().to_vec(),
            rows,
            super::training_state_residency::declared()?,
            &registry,
        ),
        "altered capability result",
    )?)
}

fn mutate_strict_provider(
    source: &[u8],
    mutation: StrictProviderMutation,
) -> Result<Vec<u8>, std::str::Utf8Error> {
    let before = format!(
        "\"strict_scalar_provider_identity\":\"{}\",",
        StrictNormalMath::IDENTITY
    );
    let after = match mutation {
        StrictProviderMutation::Missing => String::new(),
        StrictProviderMutation::Null => "\"strict_scalar_provider_identity\":null,".into(),
        StrictProviderMutation::Foreign => {
            "\"strict_scalar_provider_identity\":\"foreign.strict.provider\",".into()
        }
    };
    replace_first(source, &before, &after)
}

fn assert_canonical(bytes: &[u8]) -> TestResult {
    let value = require_ok(
        super::super::json_parser::parse_json(bytes),
        "mutated evidence JSON",
    )?;
    let canonical = require_ok(canonicalize_protocol_json(&value), "mutated canonical JSON")?;
    assert_eq!(canonical, bytes);
    Ok(())
}
