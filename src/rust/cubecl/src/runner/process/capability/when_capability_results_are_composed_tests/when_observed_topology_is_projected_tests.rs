//! Actual live-query topology projection; CPU core counts never replace absent compute units.

use super::*;

#[rstest]
#[case::different_capacity(false)]
#[case::false_non_exposure(true)]
fn should_reject_changed_shared_capacity_when_evidence_disagrees_with_the_original_query(
    #[case] omit_capacity: bool,
) -> Result<(), Box<dyn Error>> {
    // Given: the actual positive capacity of the compiled shared-memory route, not GPU proof.
    let argv = producer_argv();
    let (evidence, artifact, result, snapshot) = host_product(&argv)?;
    let producer = CapabilityProducer {
        argv: &argv,
        sha256: PRODUCER_SHA256,
    };
    let capacity = snapshot.topology().max_shared_memory_byte_count();
    let slot = result.device_rows()[0].topology().shared_memory_size();
    assert_eq!(
        slot.value().map(Box::as_ref),
        Some(capacity.to_string().as_str())
    );
    assert_eq!(
        slot.provenance()
            .ok_or("capacity provenance absent")?
            .evidence_json_pointer(),
        "/topology_queries/7/value"
    );
    assert!(verify(&evidence, &artifact, &result, producer, &snapshot));
    let text = String::from_utf8(evidence)?;
    let original = format!("{{\"fact_id\":\"shared_memory_size\",\"value\":\"{capacity}\"}}");
    let replacement = if omit_capacity {
        format!(
            "{{\"fact_id\":\"shared_memory_size\",\"query_result\":\"not_exposed\",\"reason_code\":\"{}\"}}",
            super::super::capability_evidence::NOT_EXPOSED
        )
    } else {
        let changed = if capacity == 1 { 2 } else { 1 };
        format!("{{\"fact_id\":\"shared_memory_size\",\"value\":\"{changed}\"}}")
    };
    // When: altered evidence is authenticated anew and the typed product is recomposed.
    let altered = text.replacen(&original, &replacement, 1);
    assert_ne!(altered, text);
    let altered_artifact = reference(altered.as_bytes());
    let altered_result = compose(
        &snapshot,
        device(&snapshot)?,
        &altered_artifact,
        producer,
        &registry()?,
        &super::super::declared_selftest::digest()?,
    )?;
    // Then: custody alone cannot accept a wrong value or fabricated non-exposure of a known fact.
    assert!(!verify(
        altered.as_bytes(),
        &altered_artifact,
        &altered_result,
        producer,
        &snapshot
    ));
    Ok(())
}

#[test]
fn should_retain_non_exposure_when_only_cpu_core_count_is_observed() -> Result<(), Box<dyn Error>> {
    // Given: the actual host snapshot with CPU cores but no streaming-multiprocessor count.
    let argv = producer_argv();
    let (evidence, artifact, result, snapshot) = host_product(&argv)?;
    // When: the same composed result and evidence resolve against that original query.
    let accepted = verify(
        &evidence,
        &artifact,
        &result,
        CapabilityProducer {
            argv: &argv,
            sha256: PRODUCER_SHA256,
        },
        &snapshot,
    );
    // Then: compute units remain absent rather than being synthesized from CPU core count.
    assert!(accepted);
    assert!(
        snapshot
            .topology()
            .cpu_core_count()
            .is_some_and(|count| count > 0)
    );
    assert_eq!(snapshot.topology().compute_unit_count(), None);
    assert_eq!(
        result.device_rows()[0]
            .topology()
            .compute_unit_count()
            .slot_state(),
        "not_exposed"
    );
    Ok(())
}

#[cfg(feature = "hip")]
#[test]
fn should_preserve_the_actual_compute_unit_observation_when_the_physical_hip_query_executes()
-> Result<(), Box<dyn Error>> {
    // Given: one actual HIP capability query and its original executed storage witnesses.
    let snapshot = observe(CubeClRuntimeRoute::HipAccelerator).map_err(|_| "HIP query refused")?;
    let observed_count = snapshot.topology().compute_unit_count();
    let device = CapabilityDeviceKey::new(
        "rust_cubecl",
        "cubecl_hip",
        "project_owned_cubecl",
        "hip_device_0",
        TargetIdentity::new(
            "hip_gcn_arch_name",
            snapshot.target_observation().ok_or("target absent")?,
        )?,
    )?;
    let argv = producer_argv();
    let producer = CapabilityProducer {
        argv: &argv,
        sha256: PRODUCER_SHA256,
    };
    // When: evidence binds the actual query, never a device-name inferred count or omission.
    let evidence = serialize(&snapshot, &device, PRODUCER_SHA256)?;
    let artifact = reference(&evidence);
    let result = compose(
        &snapshot,
        device,
        &artifact,
        producer,
        &registry()?,
        &super::super::declared_selftest::digest()?,
    )?;
    // Then: either reported value or genuine omission matches the original physical query.
    assert_observed_topology(&snapshot, &result)?;
    assert!(verify(&evidence, &artifact, &result, producer, &snapshot));
    eprintln!(
        "actual HIP compute_unit_count={observed_count:?}; target={:?}",
        snapshot.target_observation()
    );
    let text = String::from_utf8(evidence)?;
    let altered = if let Some(count) = observed_count {
        let false_count = if count == 1 { 2 } else { 1 };
        text.replacen(
            &format!("\"fact_id\":\"compute_unit_count\",\"value\":\"{count}\""),
            &format!("\"fact_id\":\"compute_unit_count\",\"value\":\"{false_count}\""),
            1,
        )
    } else {
        text.replacen(
            "\"fact_id\":\"compute_unit_count\",\"query_result\":\"not_exposed\"",
            "\"fact_id\":\"compute_unit_count\",\"query_result\":\"reported\"",
            1,
        )
    };
    assert_ne!(altered, text);
    assert!(!verify(
        altered.as_bytes(),
        &reference(altered.as_bytes()),
        &result,
        producer,
        &snapshot
    ));
    Ok(())
}

#[cfg(feature = "hip")]
fn assert_observed_topology(
    snapshot: &CubeClCapabilitySnapshot,
    result: &CapabilitiesResult,
) -> Result<(), Box<dyn Error>> {
    let observed_count = snapshot.topology().compute_unit_count();
    let slot = result.device_rows()[0].topology().compute_unit_count();
    let observed_text = observed_count.map(|value| value.to_string());
    assert_eq!(slot.value().map(Box::as_ref), observed_text.as_deref());
    if observed_count.is_some() {
        assert_eq!(slot.slot_state(), "reported");
        assert_eq!(
            slot.provenance()
                .ok_or("provenance absent")?
                .evidence_json_pointer(),
            "/topology_queries/0/value"
        );
    } else {
        assert_eq!(slot.slot_state(), "not_exposed");
        assert_eq!(
            slot.non_exposure_evidence()
                .ok_or("provenance absent")?
                .evidence_json_pointer(),
            "/topology_queries/0/query_result"
        );
    }
    Ok(())
}

#[test]
fn should_project_a_reported_fact_when_a_synthetic_some_observation_is_supplied()
-> Result<(), Box<dyn Error>> {
    // Given: an explicitly synthetic host Some control, never a physical-count observation.
    let snapshot = observe(CubeClRuntimeRoute::CpuDiagnostic)
        .map_err(|_| "host query refused")?
        .with_synthetic_compute_unit_count(37);
    let device = device(&snapshot)?;
    let argv = producer_argv();
    let producer = CapabilityProducer {
        argv: &argv,
        sha256: PRODUCER_SHA256,
    };
    // When: only projection and original-observation verification run on this synthetic value.
    let evidence = serialize(&snapshot, &device, PRODUCER_SHA256)?;
    let artifact = reference(&evidence);
    let result = compose(
        &snapshot,
        device,
        &artifact,
        producer,
        &registry()?,
        &super::super::declared_selftest::digest()?,
    )?;
    let slot = result.device_rows()[0].topology().compute_unit_count();
    // Then: supplied Some is reported truthfully and cannot validate against a genuine None query.
    assert_eq!(slot.value().map(Box::as_ref), Some("37"));
    assert_eq!(
        slot.provenance()
            .ok_or("provenance absent")?
            .evidence_json_pointer(),
        "/topology_queries/0/value"
    );
    assert!(verify(&evidence, &artifact, &result, producer, &snapshot));
    let actual = observe(CubeClRuntimeRoute::CpuDiagnostic).map_err(|_| "host query refused")?;
    assert!(!verify(&evidence, &artifact, &result, producer, &actual));
    Ok(())
}
