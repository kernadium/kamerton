//! Synthetic value-only join controls, never executed-device support evidence.

use super::*;
use crate::engine::capability_observation::BurnCapabilityWitness;
#[cfg(feature = "rocm")]
use crate::engine::capability_observation::dtype_values;
use kamerton_contracts::v1::{
    ENGINE_PROTOCOL_CONTRACT_ID, EngineRequestValues, OutputDeclaration, ProtocolJsonValue,
};
#[cfg(feature = "rocm")]
use kamerton_contracts::v1::{parse_json, snapshot_json::field};
use std::error::Error;

#[cfg(feature = "rocm")]
#[path = "when_capability_products_are_joined/projection_route.rs"]
mod projection_route;

#[test]
#[cfg(feature = "rocm")]
fn should_bind_explicit_cpp_when_the_public_compiler_is_selected_without_a_device_query()
-> Result<(), Box<dyn Error>> {
    // Given: this package's standalone ROCm feature and an independent compiler expectation.
    assert_eq!(
        burn_cubecl::cubecl::hip::compiler::HipBackend::default(),
        burn_cubecl::cubecl::hip::compiler::HipBackend::Cpp
    );
    // When: the existing route evidence projects the actual public compiler choice.
    let selected = super::super::capability_evidence::compiler_selection("burn_rocm");
    // Then: compiler resolution is known, but executed contraction is not inferred.
    assert_eq!(
        field(&selected, "requested"),
        Some(ProtocolJsonValue::String("hip_cpp".into()))
    );
    assert_eq!(
        field(&selected, "resolved"),
        Some(ProtocolJsonValue::String("hip_cpp".into()))
    );
    assert_eq!(
        field(&selected, "executed_contraction"),
        Some(ProtocolJsonValue::String("not_observed".into()))
    );
    assert_eq!(
        field(&selected, "selection_reason"),
        Some(ProtocolJsonValue::String(
            "library_default_llvm_cannot_compile_declared_bf16_explicit_upstream_cpp".into(),
        ))
    );
    Ok(())
}

const PRODUCER: &str = "1111111111111111111111111111111111111111111111111111111111111111";

#[test]
#[cfg(feature = "rocm")]
fn should_refuse_a_source_inconsistent_residency_claim_with_unchanged_synthetic_query_bytes()
-> Result<(), Box<dyn Error>> {
    use kamerton_contracts::v1::{
        TrainingStateResidencyInventory, TrainingStateResidencyRow, TrainingStateResidencyStatus,
    };
    // Given: a synthetic host product, never an executed Burn support observation.
    let observation = observation();
    let mut product = prepare(&observation, &request(), &argv(), PRODUCER)?;
    let route = super::super::execution::admitted_execution();
    let inventory = TrainingStateResidencyInventory::new(
        std::slice::from_ref(&route),
        vec![TrainingStateResidencyRow::new(
            route.clone(),
            TrainingStateResidencyStatus::NotStarted,
        )],
    )?;
    // When: only the independently substantiated source/build property is changed.
    product.result = CapabilitiesResult::new(
        product.result.dtype_denominator_id(),
        product.result.selftest_fixture_roster_sha256(),
        product.result.device_rows().to_vec(),
        product.result.predicate_rows().to_vec(),
        inventory,
        &super::super::capability_registry::registry()?,
    )?;
    // Then: unchanged hardware evidence cannot authorize that independent capability claim.
    assert!(verify(&product, &observation, &request(), &argv(), PRODUCER).is_err());
    Ok(())
}

fn witness(values: [f32; 4]) -> BurnCapabilityWitness {
    let bits = values.map(f32::to_bits).to_vec();
    BurnCapabilityWitness {
        expected_bits: bits.clone(),
        observed_bits: Some(bits),
        error: None,
    }
}

fn observation() -> BurnExecutedCapabilityObservation {
    BurnExecutedCapabilityObservation {
        resident_forward_sequence: None,
        native_configuration: None,
        hip_compilation_inputs: None,
        backend_id: "burn_rocm".into(),
        runtime_libraries: Vec::new(),
        hip_runtime_version: None,
        fp32_projection: None,
        architecture: "synthetic-host-control".into(),
        device_name: "not-a-device-query".into(),
        fingerprint: "hip-kernel_synthetic-host-control".into(),
        runtime_registered: [true; 2],
        storage: [
            witness([3.0, -2.0, 0.5, 16.0]),
            witness([3.0, -2.0, 0.5, 16.0]),
        ],
        projection: witness([1.0, 2.0, -1.0, 0.5]),
        compute_units: Some(7),
        shared_memory_bytes: 32_768,
        plane_width: (32, 64),
    }
}

fn request() -> EngineRequest {
    request_for_execution(super::super::execution::admitted_execution())
}

fn request_for_execution(
    execution: kamerton_contracts::v1::ExecutionConfiguration,
) -> EngineRequest {
    EngineRequest::new(EngineRequestValues {
        contract_id: ENGINE_PROTOCOL_CONTRACT_ID.into(),
        request_id: "capability-host-control".into(),
        verb: "capabilities".into(),
        output_directory: "out".into(),
        requested_execution: execution,
        allow_substitution: false,
        configuration: ProtocolJsonValue::Object(Box::new([])),
        inputs: Box::new([]),
        expected_outputs: vec![OutputDeclaration::new(
            "capability_evidence".into(),
            ENGINE_PROTOCOL_CONTRACT_ID.into(),
            "application/json".into(),
            "out/evidence.json".into(),
        )]
        .into(),
    })
}

#[cfg(feature = "cpu")]
#[rstest::rstest]
#[case::bf16("bf16")]
#[case::fp32("fp32")]
fn should_bind_cpu_witnesses_to_the_actual_backend_and_compiler_target(
    #[case] dtype: &str,
) -> Result<(), Box<dyn Error>> {
    // Given: an explicit Flex query, not GPU probing or a fallback.
    let observation = crate::engine::query_capability_evidence_for_backend("burn_flex")?;
    let cpu_request = request_for_execution(
        crate::engine::when_cpu_graph_is_executed_tests::execution(dtype),
    );
    // When: the normal typed product joins actual observations with its independent declaration.
    let product = prepare(&observation, &cpu_request, &argv(), PRODUCER)?;
    verify(&product, &observation, &cpu_request, &argv(), PRODUCER)?;
    // Then: six dtype predicates plus target use the CPU provider, without aggregate guesses.
    assert_eq!(product.result.predicate_rows().len(), 7);
    let target = product
        .result
        .predicate_rows()
        .iter()
        .find(|row| row.predicate_id().ends_with("target_identity_observed"))
        .ok_or("target row absent")?;
    let reference = target.evidence_reference().ok_or("target proof absent")?;
    assert_eq!(reference.provenance_class(), "compile_target");
    assert_eq!(
        reference.target_identity(),
        Some(target.device_key().target_identity())
    );
    assert_eq!(reference.producer_identity_sha256(), PRODUCER);
    assert_eq!(reference.evidence_sha256(), product.reference.sha256());
    assert!(
        reference
            .capability_predicate()
            .ok_or("target predicate absent")?
            .predicate_value()
    );
    let registry = super::super::capability_registry::registry_for_backend("burn_flex")?;
    for row in product.result.predicate_rows() {
        assert!(row.predicate_id().starts_with("rust_burn.burn_flex.burn."));
        if row
            .predicate_id()
            .ends_with("native_matrix_core_on_this_device")
        {
            assert_eq!(
                row.predicate_value(),
                kamerton_contracts::v1::CapabilityAnswer::NotClaimed
            );
            assert!(row.evidence_reference().is_none());
            assert_eq!(
                row.missing_proof(),
                Some(super::super::capability_registry::missing_proof(
                    registry.require(row.predicate_id())?
                ))
            );
        }
    }
    assert!(String::from_utf8(product.evidence.clone())?.contains("fp32_projection_witness"));
    assert!(String::from_utf8(product.evidence)?.contains(env!("KAMERTON_RUST_TARGET_TRIPLE")));
    // A GPU request cannot relabel this CPU observation, even when the GPU is compiled.
    assert!(prepare(&observation, &request(), &argv(), PRODUCER).is_err());
    Ok(())
}

fn argv() -> Vec<Box<str>> {
    [
        "kamerton-engine-rust_burn",
        "capabilities",
        "--request",
        "request.json",
        "--report",
        "out/report.json",
    ]
    .map(Into::into)
    .to_vec()
}

#[cfg(feature = "rocm")]
#[path = "when_capability_products_are_joined/when_observed_dtype_answers_are_bound_tests.rs"]
mod when_observed_dtype_answers_are_bound_tests;
#[cfg(feature = "rocm")]
#[path = "when_capability_products_are_joined/when_storage_proof_drives_refusal_tests.rs"]
mod when_storage_proof_drives_refusal_tests;
#[cfg(feature = "cpu")]
#[path = "when_capability_products_are_joined/when_unclaimed_cpu_matrix_is_bound_tests.rs"]
mod when_unclaimed_cpu_matrix_is_bound_tests;

#[test]
fn should_reject_foreign_target_and_changed_authenticated_witness_definition()
-> Result<(), Box<dyn Error>> {
    // Given: a foreign architecture and a changed expected/observed pair that agrees with itself.
    let mut foreign = observation();
    foreign.architecture = "foreign".into();
    assert!(prepare(&foreign, &request(), &argv(), PRODUCER).is_err());
    let mut forged = observation();
    forged.storage[0].expected_bits[0] ^= 1;
    forged.storage[0].observed_bits = Some(forged.storage[0].expected_bits.clone());
    // When: the foreign and self-consistent substituted observations are projected.
    // Then: neither target substitution nor changed fixed witness definition is admitted.
    assert!(prepare(&forged, &request(), &argv(), PRODUCER).is_err());
    assert!(prepare(&observation(), &request(), &[], PRODUCER).is_err());
    assert!(prepare(&observation(), &request(), &argv(), "bad-producer").is_err());
    Ok(())
}

#[test]
#[cfg(feature = "rocm")]
fn should_preserve_failure_bits_and_reject_reauthenticated_product_substitution()
-> Result<(), Box<dyn Error>> {
    // Given: a failed BF16 projection with actual nonmatching readback retained.
    let mut observation = observation();
    observation
        .projection
        .observed_bits
        .as_mut()
        .ok_or("readback absent")?[0] ^= 1;
    let product = prepare(&observation, &request(), &argv(), PRODUCER)?;
    assert_eq!(
        product.result.device_rows()[0].dtype_capabilities()[0]
            .library_accelerated()
            .proven_value(),
        Some(false)
    );
    assert_eq!(
        product.result.device_rows()[0].dtype_capabilities()[0]
            .type_present()
            .proven_value(),
        Some(true)
    );
    // When: replacement bytes are bound to their matching new count and digest.
    // Then: the observation join still refuses the reauthenticated substitution.
    let mut changed = product;
    changed.evidence.push(b' ');
    changed.reference = ArtifactReference::new(
        changed.reference.name().into(),
        changed.reference.contract_id().into(),
        changed.reference.media_type().into(),
        changed.reference.path().into(),
        changed.evidence.len().to_string().into(),
        sha256_hex(&changed.evidence).into(),
    );
    assert!(verify(&changed, &observation, &request(), &argv(), PRODUCER).is_err());
    let original = prepare(&observation, &request(), &argv(), PRODUCER)?;
    assert!(
        verify(
            &original,
            &observation,
            &request(),
            &argv(),
            &"2".repeat(64)
        )
        .is_err()
    );
    let mut changed_argv = argv();
    changed_argv[1] = "forward".into();
    assert!(verify(&original, &observation, &request(), &changed_argv, PRODUCER).is_err());
    Ok(())
}

#[test]
#[cfg(feature = "rocm")]
fn should_keep_missing_execution_unknown_and_variable_topology_unexposed()
-> Result<(), Box<dyn Error>> {
    // Given: no usable positive topology fact and no successful execution witness.
    let mut observation = observation();
    observation.compute_units = None;
    observation.shared_memory_bytes = 0;
    for witness in observation
        .storage
        .iter_mut()
        .chain(std::iter::once(&mut observation.projection))
    {
        witness.observed_bits = None;
        witness.error = Some("synthetic operation refused".into());
    }
    // When: the failed observations are projected without querying a device.
    let product = prepare(&observation, &request(), &argv(), PRODUCER)?;
    // Then: raw registration remains true but does not establish dtype or topology facts.
    use kamerton_contracts::v1::CapabilityAnswer::NotClaimed;
    assert_eq!(dtype_values(&observation), [[NotClaimed; 3]; 2]);
    assert_eq!(product.result.predicate_rows().len(), 7);
    for dtype in ["bf16", "fp32"] {
        for question in [
            "type_present",
            "library_accelerated",
            "native_matrix_core_on_this_device",
        ] {
            let id = format!("rust_burn.burn_rocm.burn.{dtype}.{question}");
            let row = product
                .result
                .predicate_rows()
                .iter()
                .find(|row| row.predicate_id() == id)
                .ok_or("mandatory dtype row missing")?;
            assert_eq!(row.predicate_value(), NotClaimed);
            assert!(row.evidence_reference().is_none());
            assert!(row.missing_proof().is_some_and(|proof| !proof.is_empty()));
        }
    }
    let topology = product.result.device_rows()[0].topology();
    assert_eq!(topology.compute_unit_count().slot_state(), "not_exposed");
    assert_eq!(topology.shared_memory_size().slot_state(), "not_exposed");
    assert_eq!(
        topology.cache_hierarchy().l1().capacity().slot_state(),
        "not_exposed"
    );
    assert_eq!(
        topology.cache_hierarchy().llc().line_size().slot_state(),
        "not_exposed"
    );
    Ok(())
}

#[test]
#[cfg(feature = "rocm")]
fn should_reject_structurally_valid_foreign_roster_and_nonresolving_fact_pointer()
-> Result<(), Box<dyn Error>> {
    use kamerton_contracts::v1::{
        CapabilityEvidenceReference, CapabilityEvidenceValues, CapabilityPredicateRow,
    };
    // Given: a structurally valid result whose outer declaration digest has been substituted.
    let observation = observation();
    let registry = super::super::capability_registry::registry()?;
    let mut product = prepare(&observation, &request(), &argv(), PRODUCER)?;
    product.result = CapabilitiesResult::new(
        ENGINE_PROTOCOL_CONTRACT_ID,
        "2".repeat(64),
        product.result.device_rows().to_vec(),
        product.result.predicate_rows().to_vec(),
        super::super::training_state_residency::declared()?,
        &registry,
    )?;
    // When: the structurally valid outer declaration is compared against its actual inputs.
    // Then: neither a foreign roster nor a name-valued pointer establishes its required fact.
    assert!(verify(&product, &observation, &request(), &argv(), PRODUCER).is_err());
    let mut product = prepare(&observation, &request(), &argv(), PRODUCER)?;
    let mut predicates = product.result.predicate_rows().to_vec();
    let first = &predicates[0];
    let evidence = CapabilityEvidenceReference::runtime_query(
        CapabilityEvidenceValues::from_artifact(
            &product.reference,
            &argv(),
            PRODUCER,
            "/runtime_observation/device_name",
        ),
        first
            .evidence_reference()
            .ok_or("proven evidence absent")?
            .query_id()
            .ok_or("first predicate is not runtime query")?,
        first.device_key().clone(),
    )?;
    predicates[0] = CapabilityPredicateRow::new(
        first.device_key().clone(),
        first.predicate_id(),
        first.predicate_value(),
        evidence,
        &registry,
    )?;
    product.result = CapabilitiesResult::new(
        ENGINE_PROTOCOL_CONTRACT_ID,
        product.result.selftest_fixture_roster_sha256(),
        product.result.device_rows().to_vec(),
        predicates,
        super::super::training_state_residency::declared()?,
        &registry,
    )?;
    // The legal pointer syntax resolves a name instead of the predicate fact.
    assert!(verify(&product, &observation, &request(), &argv(), PRODUCER).is_err());
    Ok(())
}

#[test]
#[cfg(feature = "rocm")]
fn should_publish_exact_bound_evidence_and_typed_report_last_at_the_host_boundary()
-> Result<(), Box<dyn Error>> {
    use super::super::{outcome, when_ordinary_boundary_is_admitted_tests::Fixture};
    use kamerton_runner_support::ArtifactPublicationPlan;
    // Given: a synthetic private product exercising publication, not a native support verdict.
    let fixture = Fixture::new()?;
    let request = request();
    let digest = "0".repeat(64);
    let plan = ArtifactPublicationPlan::resolve(
        fixture.0.join("request.json"),
        fixture.0.join("out/report.json"),
        digest.as_str(),
        &request,
    )?;
    let observation = observation();
    let product = prepare(&observation, &request, &argv(), PRODUCER)?;
    verify(&product, &observation, &request, &argv(), PRODUCER)?;
    let bytes = product.evidence.clone();
    let roster = product.result.selftest_fixture_roster_sha256().to_owned();
    // When: the existing transaction publishes the private evidence then the complete report.
    let code = outcome::capability_success(&request, &digest, &plan, product)
        .map_err(|code| format!("publication failed: {code}"))?;
    // Then: actual bytes and digest agree and numerical selftest provenance remains null.
    assert_eq!(code, 0);
    assert_eq!(std::fs::read(fixture.0.join("out/evidence.json"))?, bytes);
    let report = std::fs::read_to_string(fixture.0.join("out/report.json"))?;
    assert!(report.contains(&format!("\"sha256\":\"{}\"", sha256_hex(&bytes))));
    assert!(report.contains(&format!("\"selftest_fixture_roster_sha256\":\"{roster}\"")));
    assert!(report.contains("\"selftest\":null"));
    Ok(())
}
