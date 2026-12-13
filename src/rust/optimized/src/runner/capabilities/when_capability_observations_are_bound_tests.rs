//! Actual scalar battery and declared implementation slots, independent of the stale roster binding.

use super::*;
use kamerton_contracts::v1::{CapabilityPredicateRow, ProtocolJsonValue, snapshot_json::object};
use kamerton_host_runner::report_value::{array, field, text};
use rstest::rstest;
use std::error::Error;

#[test]
fn should_bind_compiler_environment_when_actual_witnesses_are_executed()
-> Result<(), Box<dyn Error>> {
    // Given: a local source registry and the actual family strict-scalar assessment.
    let provider = Provider::observe();
    let registry = provider.registry()?;
    let assessment = kamerton_determinism::StrictNormalMath::assess()?;
    let strict = registry.require(
        &provider.predicate_id(None, kamerton_host_runner::strict_scalar_assessment::KIND),
    )?;
    // When: admitted-route capability facts are projected from observations.
    let workers = 8;
    let fields = kamerton_host_runner::strict_scalar_assessment::fields(
        &assessment,
        &runtime_identity(workers),
        strict,
    )
    .map_err(|_| "strict framing failed")?;
    let evidence = object(fields);
    // Then: all ordered exact witness words, verdicts, and worker count are retained.
    assert!(text(field(&evidence, "executed_runtime_identity")?)?.ends_with("|workers=8"));
    assert_eq!(strict.evaluation_classification(), "runtime_query");
    assert_eq!(provider.value(strict, &assessment), assessment.supported());
    let rows = array(field(&evidence, "witness_results")?)?;
    assert_eq!(rows.len(), assessment.witnesses().len());
    for (row, actual) in rows.iter().zip(assessment.witnesses()) {
        assert_eq!(
            text(field(row, "expected_bits")?)?,
            format!("{:016x}", actual.expected_bits)
        );
        assert_eq!(
            text(field(row, "observed_bits")?)?,
            format!("{:016x}", actual.observed_bits)
        );
        assert_eq!(
            field(row, "passed")?,
            &ProtocolJsonValue::Boolean(actual.expected_bits == actual.observed_bits)
        );
    }
    Ok(())
}

#[test]
fn should_keep_dtype_and_unoffered_mechanism_slots_distinct_from_runtime_queries()
-> Result<(), Box<dyn Error>> {
    // Given: the finite rust_optimized provider/dtype predicate denominator.
    let provider = Provider::observe();
    let registry = provider.registry()?;
    let assessment = kamerton_determinism::StrictNormalMath::assess()?;
    assert_eq!(registry.registrations().len(), 9);
    // When: every declared predicate is assessed.
    for registration in registry.registrations() {
        assert_eq!(registration.provider_route_id(), provider::ROUTE);
        if registration.predicate_kind() == kamerton_host_runner::strict_scalar_assessment::KIND {
            continue;
        }
        if registration.predicate_kind() == VECTOR {
            // Then: the vector question is the executed dispatch query, never a source literal.
            assert_eq!(registration.evaluation_classification(), "runtime_query");
            assert_eq!(
                provider.value(registration, &assessment),
                provider.vector_route_present()
            );
            continue;
        }
        // And: only source-present BF16/FP32 storage is true; library/matrix routes are not invented.
        assert_eq!(registration.evaluation_classification(), "compile_target");
        assert_eq!(
            provider.value(registration, &assessment),
            registration.predicate_kind() == "type_present"
                && registration
                    .dtype()
                    .is_some_and(|dtype| dtype == "bf16" || dtype == "fp32")
        );
    }
    Ok(())
}

fn assert_unclaimed_instruction_metadata(
    context: &EvidenceContext<'_>,
    registry: &CapabilityRegistry,
    assessment: &kamerton_determinism::StrictScalarAssessment,
) -> Result<(), Box<dyn Error>> {
    assert!(
        device_row(context, registry)?
            .instruction_routes()
            .is_empty()
    );
    let answers = predicate_rows(registry, assessment, context)?;
    for row in answers.iter().filter(|row| {
        row.predicate_id()
            .ends_with("native_matrix_core_on_this_device")
            || row.predicate_id().ends_with("library_accelerated")
    }) {
        assert_eq!(
            row.predicate_value(),
            kamerton_contracts::v1::CapabilityAnswer::NotClaimed
        );
        assert!(row.evidence_reference().is_none());
        assert_eq!(row.missing_proof(), Some(Provider::MISSING_PROOF));
    }
    Ok(())
}

struct PortableCapabilityFixture {
    observed_lanes: usize,
    lanes: usize,
    provider: Provider,
    registry: CapabilityRegistry,
    assessment: kamerton_determinism::StrictScalarAssessment,
}

fn portable_fixture(planted: Option<usize>) -> Result<PortableCapabilityFixture, Box<dyn Error>> {
    let observed = Provider::observe();
    let lanes = planted.unwrap_or(observed.portable_lanes);
    let provider = Provider {
        portable_lanes: lanes,
    };
    let registry = provider.registry()?;
    let assessment = kamerton_determinism::StrictNormalMath::assess()?;
    Ok(PortableCapabilityFixture {
        observed_lanes: observed.portable_lanes,
        lanes,
        provider,
        registry,
        assessment,
    })
}

#[rstest]
#[case::detected(None)]
#[case::scalar(Some(1))]
#[case::vector(Some(8))]
fn should_answer_vector_route_from_executed_dispatch_when_portable_lanes_are_selected(
    #[case] planted: Option<usize>,
) -> Result<(), Box<dyn Error>> {
    // Given: the portable provider with its actual dispatch, or a planted scalar/vector outcome.
    let fixture = portable_fixture(planted)?;
    let vector = fixture
        .registry
        .require(&fixture.provider.predicate_id(None, VECTOR))?;
    // When: the vector-instruction predicate is answered for this provider.
    let answer = fixture.provider.answer(vector, &fixture.assessment);
    // Then: an evidenced boolean from the runtime query, never not_claimed.
    assert_eq!(
        fixture.observed_lanes,
        crate::backend_adapter::PortableOutputLanes::new().physical_lanes()
    );
    assert_eq!(
        answer,
        kamerton_contracts::v1::CapabilityAnswer::Proven(fixture.lanes > 1)
    );
    assert_eq!(vector.evaluation_classification(), "runtime_query");
    Ok(())
}

#[rstest]
#[case::detected(None)]
#[case::scalar(Some(1))]
#[case::vector(Some(16))]
fn should_publish_a_valid_capability_result_when_the_portable_route_is_queried(
    #[case] planted: Option<usize>,
) -> Result<(), Box<dyn Error>> {
    // Given: the one public portable route, with its actual or a planted dispatch outcome.
    let fixture = portable_fixture(planted)?;
    let (lanes, provider, registry, assessment) = (
        fixture.lanes,
        fixture.provider,
        fixture.registry,
        fixture.assessment,
    );
    let execution = crate::engine::offered_executions()?[0].to_protocol_execution();
    let device = CapabilityDeviceKey::new(
        execution.engine_id(),
        execution.backend_id(),
        execution.provider_id(),
        execution.device_id(),
        TargetIdentity::new("rust_target_triple", env!("KAMERTON_RUST_TARGET_TRIPLE"))?,
    )?;
    let binary = "a".repeat(64);
    let workers = 16;
    let bytes = capture(&CapabilityCaptureInputs {
        registry: &registry,
        assessment: &assessment,
        device: &device,
        execution: &execution,
        binary: &binary,
        provider,
        workers,
    })?;
    let artifact = ArtifactReference::new(
        "capability_evidence".into(),
        ENGINE_PROTOCOL_CONTRACT_ID.into(),
        "application/json".into(),
        "capabilities.json".into(),
        bytes.len().to_string().into(),
        sha256_hex(&bytes).into(),
    );
    let argv = ["unit_metadata_projection".into()];
    let context = EvidenceContext {
        artifact: &artifact,
        argv: &argv,
        binary: &binary,
        device: &device,
        provider,
        workers,
    };
    let routes = crate::engine::offered_executions()?.map(|route| route.to_protocol_execution());
    // When: the production row, device and residency builders compose the validated result.
    let result = CapabilitiesResult::new(
        ENGINE_PROTOCOL_CONTRACT_ID,
        "b".repeat(64),
        vec![device_row(&context, &registry)?],
        predicate_rows(&registry, &assessment, &context)?,
        training_inventory(&routes)?,
        &registry,
    )?;
    // Then: only the four BF16/FP32 library/matrix answers are unclaimed; all else is evidenced.
    assert_unclaimed_instruction_metadata(&context, &registry, &assessment)?;
    for row in result.predicate_rows() {
        let registration = registry.require(row.predicate_id())?;
        let unclaimed =
            registration.is_dtype_answer() && registration.predicate_kind() != "type_present";
        assert_eq!(row.predicate_value().proven_value().is_none(), unclaimed);
        assert_eq!(row.evidence_reference().is_none(), unclaimed);
    }
    let vector = result
        .predicate_rows()
        .iter()
        .find(|row| row.predicate_id() == provider.predicate_id(None, VECTOR))
        .ok_or("vector predicate absent")?;
    assert_eq!(vector.predicate_value().proven_value(), Some(lanes > 1));
    let evidence = vector
        .evidence_reference()
        .ok_or("vector evidence absent")?;
    assert_eq!(evidence.provenance_class(), "runtime_query");
    assert_eq!(evidence.query_id(), Some(PORTABLE_QUERY));
    assert_wave_width_reporting(&result, lanes, workers, &bytes)?;
    Ok(())
}

fn assert_wave_width_reporting(
    result: &CapabilitiesResult,
    lanes: usize,
    workers: usize,
    bytes: &[u8],
) -> Result<(), Box<dyn Error>> {
    let document = kamerton_contracts::v1::parse_json(bytes)?;
    let mut retained = &document;
    for name in PORTABLE_LANES_POINTER.split('/').skip(1) {
        retained = field(retained, name)?;
    }
    assert_eq!(text(retained)?, lanes.to_string());
    assert_eq!(
        text(field(
            field(&document, "portable_runtime_query")?,
            "worker_count"
        )?)?,
        workers.to_string()
    );
    match result.device_rows()[0].topology().wave_width() {
        CapabilityFactSlot::Reported { value, provenance } => {
            assert!(lanes > 1);
            assert_eq!(value.as_ref(), lanes.to_string());
            assert_eq!(provenance.provenance_class(), "runtime_query");
            assert_eq!(provenance.evidence_json_pointer(), PORTABLE_LANES_POINTER);
            assert_eq!(provenance.query_id(), Some(PORTABLE_QUERY));
        }
        CapabilityFactSlot::NotApplicable {
            route_predicate, ..
        } => {
            assert_eq!(lanes, 1);
            assert!(!route_predicate.predicate_value());
        }
        CapabilityFactSlot::NotExposed { .. } => {
            return Err("selected portable lanes were reported as unexposed".into());
        }
    }
    Ok(())
}

#[test]
fn should_refuse_not_claimed_when_the_question_is_not_a_bf16_or_fp32_dtype_answer()
-> Result<(), Box<dyn Error>> {
    // Given: the portable registry, with three provider questions and six dtype questions.
    let provider = Provider::observe();
    let registry = provider.registry()?;
    let execution = crate::engine::offered_executions()?[0].to_protocol_execution();
    let device = CapabilityDeviceKey::new(
        execution.engine_id(),
        execution.backend_id(),
        execution.provider_id(),
        execution.device_id(),
        TargetIdentity::new("rust_target_triple", env!("KAMERTON_RUST_TARGET_TRIPLE"))?,
    )?;
    let mut refused = 0;
    for registration in registry.registrations() {
        // When: an unclaimed answer is constructed for each registered question.
        let row = CapabilityPredicateRow::not_claimed(
            device.clone(),
            registration.predicate_id(),
            Provider::MISSING_PROOF,
            &registry,
        );
        // Then: only the BF16/FP32 dtype questions accept it; every other question is refused.
        if registration.is_dtype_answer() {
            assert!(row.is_ok(), "{}", registration.predicate_id());
        } else {
            let error = row.err().ok_or("non-dtype not_claimed was accepted")?;
            assert_eq!(error.code(), "not_claimed_non_dtype_predicate");
            refused += 1;
        }
    }
    assert_eq!(refused, 3);
    Ok(())
}
