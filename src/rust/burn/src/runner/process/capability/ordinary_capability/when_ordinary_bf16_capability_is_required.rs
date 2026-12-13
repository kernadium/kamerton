//! Device-free predicate/ordinary-refusal agreement and actual report publication controls.

use super::*;
use crate::engine::capability_observation::BurnCapabilityWitness;

fn observation() -> BurnExecutedCapabilityObservation {
    let witness = |values: [f32; 4]| {
        let expected_bits = values.map(f32::to_bits).to_vec();
        BurnCapabilityWitness {
            observed_bits: Some(expected_bits.clone()),
            expected_bits,
            error: None,
        }
    };
    BurnExecutedCapabilityObservation {
        resident_forward_sequence: None,
        native_configuration: None,
        hip_compilation_inputs: None,
        backend_id: "burn_rocm".into(),
        runtime_libraries: Vec::new(),
        hip_runtime_version: None,
        fp32_projection: None,
        architecture: "host-control".into(),
        device_name: "synthetic".into(),
        fingerprint: "hip-kernel_host-control".into(),
        runtime_registered: [true; 2],
        storage: [
            witness([3.0, -2.0, 0.5, 16.0]),
            witness([3.0, -2.0, 0.5, 16.0]),
        ],
        projection: witness([1.0, 2.0, -1.0, 0.5]),
        compute_units: None,
        shared_memory_bytes: 0,
        plane_width: (0, 0),
    }
}

#[cfg(feature = "cpu")]
#[test]
fn should_classify_compiler_target_separately_from_executed_hip_target_identity()
-> Result<(), Box<dyn std::error::Error>> {
    // Given: independent literal predicate ids for the two explicitly selected routes.
    let cpu = capability_registry::registry_for_backend("burn_flex")?;
    let hip = capability_registry::registry_for_backend("burn_rocm")?;
    // When: the finite registration records classify how each target is actually obtained.
    let cpu_target = cpu.require("rust_burn.burn_flex.burn.target_identity_observed")?;
    let hip_target = hip.require("rust_burn.burn_rocm.burn.target_identity_observed")?;
    // Then: compile-time Rust architecture is not labelled as a runtime hardware query.
    assert_eq!(cpu_target.evaluation_classification(), "compile_target");
    assert_eq!(hip_target.evaluation_classification(), "runtime_query");
    Ok(())
}

#[cfg(feature = "cpu")]
#[test]
fn should_join_each_cpu_guard_to_its_exact_registered_store_predicate()
-> Result<(), Box<dyn std::error::Error>> {
    // Given: genuine CPU observations and the independently registered finite CPU predicates.
    let mut observed = crate::engine::query_capability_evidence_for_backend("burn_flex")?;
    let registry = capability_registry::registry_for_backend("burn_flex")?;
    let fp32_id = "rust_burn.burn_flex.burn.fp32.library_accelerated";
    let bf16_id = "rust_burn.burn_flex.burn.bf16.library_accelerated";
    // When: a failed BF16 witness leaves an independently successful FP32 witness intact.
    observed
        .projection
        .observed_bits
        .as_mut()
        .ok_or("BF16 readback absent")?[0] ^= 1;
    assert!(evaluate_store(&observed, false).is_err());
    assert!(evaluate_store(&observed, true).is_ok());
    assert_eq!(
        capability_registry::value(&observed, registry.require(bf16_id)?).proven_value(),
        Some(false)
    );
    assert_eq!(
        capability_registry::value(&observed, registry.require(fp32_id)?).proven_value(),
        Some(true)
    );
    // Then: FP32 failure maps to its same-backend predicate, without changing expected witness bits.
    observed
        .fp32_projection
        .as_mut()
        .ok_or("FP32 witness absent")?
        .observed_bits
        .as_mut()
        .ok_or("FP32 readback absent")?[0] ^= 1;
    assert_eq!(
        evaluate_store(&observed, true),
        Err((5, FP32_ABSENT.into()))
    );
    assert_eq!(
        capability_registry::value(&observed, registry.require(fp32_id)?).proven_value(),
        Some(false)
    );
    assert_eq!(
        refusal_for_backend(FP32_ABSENT, "burn_flex")?.capability_predicate_id(),
        "rust_burn.burn_flex.burn.fp32.library_accelerated"
    );
    assert!(refusal_for_backend(FP32_ABSENT, "burn_rocm").is_err());
    Ok(())
}

#[cfg(feature = "cpu")]
#[test]
fn should_refuse_fp32_storage_when_completed_readback_differs()
-> Result<(), Box<dyn std::error::Error>> {
    use kamerton_contracts::v1::CapabilityAnswer::Proven;
    // Given: successful CPU storage and projection witnesses with independent expected bits.
    let mut observed = crate::engine::query_capability_evidence_for_backend("burn_flex")?;
    let registry = capability_registry::registry_for_backend("burn_flex")?;
    let predicate = "rust_burn.burn_flex.burn.fp32.type_present";
    assert_eq!(evaluate_store(&observed, true), Ok(()));
    assert_eq!(
        capability_registry::value(&observed, registry.require(predicate)?),
        Proven(true)
    );
    // When: only the completed FP32 storage readback differs, without an execution error.
    observed.storage[1]
        .observed_bits
        .as_mut()
        .ok_or("FP32 readback absent")?[0] ^= 1;
    // Then: the advertised negative fires the exact storage refusal, never missing-proof failure.
    assert!(observed.storage[1].error.is_none());
    assert_eq!(
        crate::engine::capability_observation::dtype_values(&observed)[1][0],
        Proven(false)
    );
    assert_eq!(
        capability_registry::value(&observed, registry.require(predicate)?),
        Proven(false)
    );
    assert_eq!(
        evaluate_store(&observed, true),
        Err((5, FP32_STORAGE_ABSENT.into()))
    );
    let refusal = refusal_for_backend(FP32_STORAGE_ABSENT, "burn_flex")?;
    assert_eq!(refusal.capability_predicate_id(), predicate);
    assert!(refusal_for_backend(FP32_STORAGE_ABSENT, "burn_rocm").is_err());
    Ok(())
}

#[rstest::rstest]
#[case::storage_mismatch(false, Some(false), false)]
#[case::projection_mismatch(true, Some(false), false)]
#[case::storage_missing(false, None, false)]
#[case::projection_missing(true, None, false)]
#[case::storage_error(false, None, true)]
#[case::projection_error(true, None, true)]
#[case::storage_error_after_readback(false, Some(true), true)]
#[case::projection_error_after_readback(true, Some(true), true)]
#[case::storage_passed(false, Some(true), false)]
#[case::projection_passed(true, Some(true), false)]
fn should_use_identical_advertisement_and_guard_values_without_device_execution(
    #[case] projection: bool,
    #[case] proof: Option<bool>,
    #[case] error: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    // Given: synthetic successful values, then each independently failed BF16 witness.
    let registry = capability_registry::registry()?;
    let id = format!(
        "{}.bf16.{}",
        capability_registry::ROUTE,
        if projection {
            "library_accelerated"
        } else {
            "type_present"
        }
    );
    let registration = registry.require(&id)?;
    let mut values = observation();
    assert!(evaluate(&values).is_ok());
    assert_eq!(
        capability_registry::value(&values, registration).proven_value(),
        Some(true)
    );
    values = observation();
    let witness = if projection {
        &mut values.projection
    } else {
        &mut values.storage[0]
    };
    set_observation(witness, proof, error)?;
    // When: each failed witness is evaluated through advertisement and admission.
    // Then: missing execution fails, while only completed mismatch refuses under this exact row.
    use kamerton_contracts::v1::CapabilityAnswer::{NotClaimed, Proven};
    let expected = if error || proof.is_none() {
        NotClaimed
    } else {
        Proven(proof == Some(true))
    };
    assert_eq!(capability_registry::value(&values, registration), expected);
    if expected == Proven(true) {
        assert!(evaluate(&values).is_ok());
    } else {
        let (code, message) = evaluate(&values).err().ok_or("failed witness admitted")?;
        if expected == NotClaimed {
            assert_eq!(code, 1);
            assert!(refusal(&message).is_err());
        } else {
            assert_eq!(code, 5);
            assert_eq!(refusal(&message)?.capability_predicate_id(), id);
        }
    }
    assert!(refusal(TARGET_ABSENT).is_ok());
    assert!(refusal("runtime panicked").is_err());
    Ok(())
}

fn set_observation(
    witness: &mut BurnCapabilityWitness,
    proof: Option<bool>,
    error: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    match proof {
        None => witness.observed_bits = None,
        Some(false) => witness.observed_bits.as_mut().ok_or("readback absent")?[0] ^= 1,
        Some(true) => {}
    }
    witness.error = error.then(|| "synthetic execution error".into());
    Ok(())
}

#[test]
fn should_fail_without_capability_refusal_when_the_target_fingerprint_is_foreign() {
    // Given: a successful synthetic host-only control with the accepted target identity.
    let mut values = observation();
    assert!(evaluate(&values).is_ok());
    // When: only the target fingerprint is substituted.
    values.fingerprint = "hip-kernel_foreign".into();
    // Then: the malformed observation fails, rather than turning into an exit-five refusal.
    assert!(matches!(evaluate(&values), Err((1, _))));
}

#[rstest::rstest]
#[case::no_loaded_state(None)]
#[case::loaded_state(Some("1111111111111111111111111111111111111111111111111111111111111111"))]
fn should_publish_registered_refusal_report_without_artifact_or_hardware_execution(
    #[case] source: Option<&str>,
) -> Result<(), Box<dyn std::error::Error>> {
    use super::super::{
        outcome,
        when_ordinary_boundary_is_admitted_tests::{Fixture, base_request},
    };
    use kamerton_runner_support::ArtifactPublicationPlan;
    // Given: an admitted request and a synthetic failed predicate, never a device query.
    let request = base_request("null")?;
    let fixture = Fixture::new()?;
    let digest = "0".repeat(64);
    let plan = ArtifactPublicationPlan::resolve(
        fixture.0.join("request.json"),
        fixture.0.join("out/report.json"),
        digest.as_str(),
        &request,
    )?;
    // When: either the capability command or a loaded ordinary state refuses.
    let code = match source {
        None => outcome::capability_refusal(
            &request,
            &digest,
            &plan,
            refusal_for_backend(ORDINARY_ABSENT, request.requested_execution().backend_id())?,
        ),
        Some(source) => {
            outcome::state_failure(&request, &digest, &plan, 5, ORDINARY_ABSENT, Some(source))
        }
    }
    .map_err(|code| format!("publication failed: {code}"))?;
    // Then: the exact typed exit five has no fake capability result or output bytes.
    assert_eq!(code, 5);
    let report = std::fs::read_to_string(fixture.0.join("out/report.json"))?;
    assert!(report.contains("\"status\":\"capability_refused\""));
    assert!(report.contains("\"predicate_value\":false"));
    assert!(report.contains("\"outputs\":[]"));
    assert!(report.contains("\"capabilities\":null"));
    assert!(!fixture.0.join("out/parameters.tpk").exists());
    if let Some(source) = source {
        assert!(report.contains(&format!(
            "\"source_state_configuration_sha256\":\"{source}\""
        )));
    }
    Ok(())
}
