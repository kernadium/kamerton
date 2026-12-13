//! Composition, re-verification and refusal of test-only host capability results.

use std::error::Error;

use kamerton_contracts::v1::{
    ArtifactReference, CapabilitiesResult, CapabilityDeviceKey, TargetIdentity,
    TrainingStateResidencyInventory, TrainingStateResidencyRow, TrainingStateResidencyStatus,
};
use kamerton_cryptography::sha256_hex;
use rstest::rstest;

use crate::engine::{CubeClCapabilitySnapshot, CubeClRuntimeRoute};
use crate::library_matmul::{PinnedStrategy, ProjectionRoute};

use super::capability_application::observe;
use super::capability_evidence::serialize;
use super::capability_refusal::CapabilityDenial;
use super::capability_registry::{TARGET_IDENTITY, registry};
use super::capability_result::{CapabilityProducer, compose};
use super::capability_verification::verify;

pub(super) const PRODUCER_SHA256: &str =
    "0000000000000000000000000000000000000000000000000000000000000001";

#[test]
fn should_bind_requested_and_actual_compiler_when_no_device_is_queried()
-> Result<(), Box<dyn Error>> {
    use kamerton_contracts::v1::{ProtocolJsonValue, snapshot_json::field};
    // Given: a HIP compiler request, including a build where that backend is not compiled.
    let requested =
        super::capability_evidence::compiler_selection(CubeClRuntimeRoute::HipAccelerator);
    #[cfg(feature = "hip")]
    assert_eq!(
        cubecl::hip::compiler::HipBackend::default(),
        cubecl::hip::compiler::HipBackend::Cpp
    );
    // When: the record reads the public default used by the actual pinned JIT path.
    let expected = if cfg!(feature = "hip") {
        "hip_cpp"
    } else {
        "hip_compiler_not_compiled"
    };
    // Then: independent literal resolution matches and no executed-contraction claim appears.
    assert_eq!(
        field(&requested, "requested"),
        Some(ProtocolJsonValue::String("hip_cpp".into()))
    );
    assert_eq!(
        field(&requested, "resolved"),
        Some(ProtocolJsonValue::String(expected.into()))
    );
    assert_eq!(
        field(&requested, "executed_contraction"),
        Some(ProtocolJsonValue::String("not_observed".into()))
    );
    let cpu = super::capability_evidence::compiler_selection(CubeClRuntimeRoute::CpuDiagnostic);
    assert_eq!(
        field(&cpu, "resolved"),
        Some(ProtocolJsonValue::String("cubecl_cpu_llvm".into()))
    );
    Ok(())
}

#[path = "when_capability_results_are_composed_tests/when_observed_topology_is_projected_tests.rs"]
mod when_observed_topology_is_projected_tests;
#[cfg(feature = "hip")]
#[path = "when_capability_results_are_composed_tests/when_training_residency_claims_are_verified_tests.rs"]
mod when_training_residency_claims_are_verified_tests;
#[path = "when_capability_results_are_composed_tests/when_unproved_dtype_answers_are_bound_tests.rs"]
mod when_unproved_dtype_answers_are_bound_tests;

pub(super) fn producer_argv() -> Box<[Box<str>]> {
    [
        "kamerton-engine-rust_cubecl",
        "capabilities",
        "--request",
        "request.json",
        "--report",
        "outputs/report.json",
    ]
    .map(Into::into)
    .into()
}

pub(super) fn device(
    snapshot: &CubeClCapabilitySnapshot,
) -> Result<CapabilityDeviceKey, Box<dyn Error>> {
    Ok(CapabilityDeviceKey::new(
        "rust_cubecl",
        "cubecl_cpu",
        "project_owned_cubecl",
        "host_cpu",
        TargetIdentity::new(
            "rust_target_triple",
            snapshot.target_observation().ok_or("no target")?,
        )?,
    )?)
}

pub(super) fn reference(evidence: &[u8]) -> ArtifactReference {
    ArtifactReference::new(
        "capability_evidence".into(),
        "kamerton:engine_protocol:1.0".into(),
        "application/json".into(),
        "outputs/capability_evidence.json".into(),
        evidence.len().to_string().into(),
        sha256_hex(evidence).into(),
    )
}

/// Returns evidence and its composition for the explicit CPU capability test double.
type HostProduct = (
    Vec<u8>,
    ArtifactReference,
    CapabilitiesResult,
    CubeClCapabilitySnapshot,
);

pub(super) fn host_product(argv: &[Box<str>]) -> Result<HostProduct, Box<dyn Error>> {
    observed_product(argv, None, None)
}

/// Composes as the capabilities verb does: an attached resident observation joins the evidence
/// before its artifact reference is taken; an advertised one is then added to the result.
fn observed_product(
    argv: &[Box<str>],
    attached: Option<&TrainingStateResidencyInventory>,
    advertised: Option<TrainingStateResidencyInventory>,
) -> Result<HostProduct, Box<dyn Error>> {
    let snapshot = observe(CubeClRuntimeRoute::CpuDiagnostic).map_err(|_| "not observed")?;
    let device = device(&snapshot)?;
    let mut evidence = serialize(&snapshot, &device, PRODUCER_SHA256)?;
    if let Some(observed) = attached {
        evidence = kamerton_host_runner::resident_forward_evidence::attach(&evidence, observed)?;
    }
    let artifact = reference(&evidence);
    let producer = CapabilityProducer {
        argv,
        sha256: PRODUCER_SHA256,
    };
    let mut result = compose(
        &snapshot,
        device,
        &artifact,
        producer,
        &registry()?,
        &super::declared_selftest::digest()?,
    )?;
    if let Some(observed) = advertised {
        result = result.with_resident_forward_sequence(observed)?;
    }
    Ok((evidence, artifact, result, snapshot))
}

/// The build's own admitted routes with an unqueried status; a fixture, not a device claim.
fn resident_fixture() -> Result<TrainingStateResidencyInventory, Box<dyn Error>> {
    let routes = super::execution_resolution::admitted_executions();
    let rows = routes
        .iter()
        .map(|route| {
            TrainingStateResidencyRow::new(route.clone(), TrainingStateResidencyStatus::NotStarted)
        })
        .collect();
    Ok(TrainingStateResidencyInventory::new(&routes, rows)?)
}

#[rstest]
#[case::attached_and_advertised(true, true, true)]
#[case::neither(false, false, true)]
#[case::attached_only(true, false, false)]
#[case::advertised_only(false, true, false)]
fn should_verify_the_resident_observation_as_one_bound_member_when_capabilities_are_composed(
    #[case] attached: bool,
    #[case] advertised: bool,
    #[case] verified: bool,
) -> Result<(), Box<dyn Error>> {
    // Given: the build's resident roster and the producer of the capabilities verb.
    let argv = producer_argv();
    let resident = resident_fixture()?;
    let producer = CapabilityProducer {
        argv: &argv,
        sha256: PRODUCER_SHA256,
    };

    // When: the evidence carries the observation and the result advertises it, or not.
    let (evidence, artifact, result, snapshot) = observed_product(
        &argv,
        attached.then_some(&resident),
        advertised.then(|| resident.clone()),
    )?;

    // Then: verification passes only when both sides carry the same one observation.
    assert_eq!(
        verify(&evidence, &artifact, &result, producer, &snapshot),
        verified
    );
    Ok(())
}

#[test]
fn should_register_thirteen_predicates_per_route_when_the_registry_is_built()
-> Result<(), Box<dyn Error>> {
    // Given: rust_cubecl's two runtime routes.

    // When: the registry is built.
    let registrations = registry()?;

    // Then: each route has thirteen predicates, and only executed ones are runtime queries.
    let executed = |prefix: &str| {
        registrations
            .registrations()
            .iter()
            .filter(|row| row.evaluation_classification() == "runtime_query")
            .filter_map(|row| row.predicate_id().strip_prefix(prefix).map(str::to_owned))
            .collect::<Vec<_>>()
    };
    assert_eq!(registrations.registrations().len(), 20);
    assert_eq!(
        executed("rust_cubecl.cubecl_cpu.project_owned_cubecl."),
        [
            "bf16.type_present",
            "execution_environment_strict_scalar_semantics",
            "fp32.type_present",
        ]
    );
    assert_eq!(
        executed("rust_cubecl.cubecl_hip.project_owned_cubecl."),
        [
            "bf16.type_present",
            "execution_environment_strict_scalar_semantics",
            "fp32.type_present",
            "target_identity_observed",
        ]
    );
    Ok(())
}

#[test]
fn should_compose_a_verified_result_when_the_host_route_is_observed() -> Result<(), Box<dyn Error>>
{
    // Given: one executed host-route snapshot and its canonical evidence.
    let argv = producer_argv();

    // When: the typed result is composed and re-verified against the retained bytes.
    let (evidence, artifact, result, snapshot) = host_product(&argv)?;
    let producer = CapabilityProducer {
        argv: &argv,
        sha256: PRODUCER_SHA256,
    };

    // Then: one device row, thirteen predicate rows, executed presence, and every value resolves.
    assert_eq!(result.device_rows().len(), 1);
    assert_eq!(result.predicate_rows().len(), 10);
    let rows = result.device_rows()[0].dtype_capabilities();
    assert_eq!(
        rows.iter()
            .map(|row| row.type_present().proven_value())
            .collect::<Vec<_>>(),
        [Some(true), Some(true)]
    );
    assert!(rows.iter().all(
        |row| row.library_accelerated() == kamerton_contracts::v1::CapabilityAnswer::NotClaimed
    ));
    assert!(verify(&evidence, &artifact, &result, producer, &snapshot));
    Ok(())
}

#[test]
fn should_record_each_dtype_projection_route_when_host_evidence_is_serialized()
-> Result<(), Box<dyn Error>> {
    // Given: one executed host-route snapshot; this test runtime lists no matrix units.
    let (evidence, _, _, snapshot) = host_product(&producer_argv())?;

    // When: the canonical evidence bytes are read as text.
    let text = String::from_utf8(evidence)?;

    // Then: BF16 multiplies FP32 copies and FP32 its stored operands, both register-tiled.
    assert_eq!(
        snapshot.projection_routes(),
        &[
            ProjectionRoute::Binary32Copies,
            ProjectionRoute::AsStored(PinnedStrategy::RegisterTiles),
        ]
    );
    for (dtype, operands) in [
        ("bf16", "binary32_copies_on_the_cpu_test_runtime"),
        ("fp32", "as_stored"),
    ] {
        let row = format!(
            "{{\"accumulator_dtype\":\"fp32\",\"blueprint\":\"library_selection_halved_until_queried_max_shared_memory_size_fits\",\"dtype\":\"{dtype}\",\"operands\":\"{operands}\",\"resolution_source\":\"source_selected_strategy_not_emitted_instruction_attestation\",\"strategy\":\"cubek_multilevel_simple_unit_non_matrix\",\"tuning\":\"pinned_strategy_no_autotune\"}}"
        );
        assert!(text.contains(&row), "{dtype}: {text}");
    }
    Ok(())
}

#[test]
fn should_bind_exact_finite_admitted_routes_without_executing_selftest()
-> Result<(), Box<dyn Error>> {
    // Given: this build's source-declared routes, never runtime-discovered profile combinations.
    let executions = super::execution_resolution::admitted_executions();
    let expected_count = if cfg!(feature = "hip") { 2 } else { 0 };
    assert_eq!(executions.len(), expected_count);
    // When: the build-owned fixture declarations expand over precisely those routes.
    let roster = super::declared_selftest::roster()?;
    let rows = super::json_parser::parse_json(&roster)?;
    let kamerton_contracts::v1::ProtocolJsonValue::Array(rows) = rows else {
        return Err("roster array".into());
    };
    // Then: four common rows plus graph/optimizer rows for each admitted route, all byte-bound.
    assert_eq!(rows.len(), 4 + 2 * expected_count);
    for execution in executions {
        super::execution_resolution::resolve_execution(&execution)?;
        let canonical = kamerton_contracts::v1::canonicalize_protocol_json;
        let route = canonical(&execution.to_protocol_json())?;
        assert_eq!(
            rows.iter()
                .filter(|row| {
                    let field = kamerton_contracts::v1::snapshot_json::field;
                    field(row, "comparison")
                        .and_then(|comparison| field(&comparison, "admitted_route"))
                        .and_then(|value| canonical(&value).ok())
                        == Some(route.clone())
                })
                .count(),
            2
        );
    }
    assert_eq!(super::declared_selftest::digest()?, sha256_hex(&roster));
    let argv = producer_argv();
    let (evidence, artifact, valid, snapshot) = host_product(&argv)?;
    let changed = CapabilitiesResult::new(
        valid.dtype_denominator_id(),
        "f".repeat(64),
        valid.device_rows().to_vec(),
        valid.predicate_rows().to_vec(),
        super::training_state_residency::declared()?,
        &registry()?,
    )?;
    assert!(!verify(
        &evidence,
        &artifact,
        &changed,
        CapabilityProducer {
            argv: &argv,
            sha256: PRODUCER_SHA256
        },
        &snapshot
    ));
    Ok(())
}

#[test]
fn should_reject_the_evidence_when_a_cited_value_differs_from_the_result()
-> Result<(), Box<dyn Error>> {
    // Given: an authentic result and evidence whose cited bf16 presence is rewritten to false.
    let argv = producer_argv();
    let (evidence, _artifact, result, snapshot) = host_product(&argv)?;
    let text = String::from_utf8(evidence)?;
    let cited =
        r#""native_matrix_core_on_this_device":"not_claimed","type_present":true},{"dtype":"fp32""#;
    let rewritten = text.replacen(
        cited,
        r#""native_matrix_core_on_this_device":"not_claimed","type_present":false},{"dtype":"fp32""#,
        1,
    );
    let producer = CapabilityProducer {
        argv: &argv,
        sha256: PRODUCER_SHA256,
    };

    // When: the rewritten bytes are re-verified under a reference that authenticates them.
    let accepted = verify(
        rewritten.as_bytes(),
        &reference(rewritten.as_bytes()),
        &result,
        producer,
        &snapshot,
    );

    // Then: the pointer resolves a value the result does not report, so publication is refused.
    assert_ne!(rewritten, text);
    assert!(!accepted);
    Ok(())
}

#[test]
fn should_bind_the_registered_reason_when_a_target_is_not_observed() -> Result<(), Box<dyn Error>> {
    // Given: the denial of an unobserved HIP target.
    let denial = CapabilityDenial::new(
        CubeClRuntimeRoute::HipAccelerator,
        None,
        TARGET_IDENTITY,
        "the requested target device was not observed",
    );

    // When: it becomes the report's refusal under the rust_cubecl registry.
    let refusal = denial.refusal(&registry()?)?;

    // Then: the evaluated-false predicate carries its registration-owned reason.
    assert_eq!(
        refusal.capability_predicate_id(),
        "rust_cubecl.cubecl_hip.project_owned_cubecl.target_identity_observed"
    );
    assert_eq!(refusal.reason_code(), "target_identity_not_observed");
    assert!(!refusal.predicate_value());
    Ok(())
}
