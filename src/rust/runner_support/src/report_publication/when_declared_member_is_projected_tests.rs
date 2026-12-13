//! Exact checking-only projection of declared identity and existing output bytes.

#[test]
fn should_bind_exact_declared_identity_and_actual_bytes_without_selecting_a_role() {
    // Given: one already-selected declaration and a retained SHA-256 known-answer payload.
    let declaration = kamerton_contracts::v1::OutputDeclaration::new(
        "gradient_snapshot".into(),
        "kamerton:test_result:1.0".into(),
        "application/octet-stream".into(),
        "outputs/gradient.bin".into(),
    );
    // When: the shared projection binds existing engine-owned bytes, without request admission.
    let reference = super::member_reference(&declaration, b"abc");
    // Then: all declared fields survive, and size/digest describe the supplied bytes only.
    assert_eq!(reference.name(), declaration.name());
    assert_eq!(reference.contract_id(), declaration.contract_id());
    assert_eq!(reference.media_type(), declaration.media_type());
    assert_eq!(reference.path(), declaration.path());
    assert_eq!(reference.byte_count(), "3");
    assert_eq!(
        reference.sha256(),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
    let declarations = [declaration];
    assert_eq!(
        super::declared_member_reference(&declarations, "gradient_snapshot", b"abc"),
        Some(reference.clone())
    );
    assert_eq!(
        super::declared_member_reference_with_sha256(
            &declarations,
            "gradient_snapshot",
            3,
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
        ),
        Some(reference)
    );
    assert!(super::declared_member_reference(&declarations, "absent", b"abc").is_none());
}

#[test]
fn should_publish_or_refuse_when_precomputed_member_sha256_matches_or_differs()
-> Result<(), Box<dyn std::error::Error>> {
    // Given: two fresh publication plans and one payload tested with matching and altered digests.
    let ok_dir = crate::artifact_publication_typed_test_support::TestDirectory::new()?;
    let bad_dir = crate::artifact_publication_typed_test_support::TestDirectory::new()?;
    let request_sha256 = "a".repeat(64);
    let request = sample_forward_request();
    let ok_plan = crate::ArtifactPublicationPlan::resolve(
        ok_dir.path().join("request.json"),
        ok_dir.path().join("outputs/report.json"),
        request_sha256.as_str(),
        &request,
    )?;
    let bad_plan = crate::ArtifactPublicationPlan::resolve(
        bad_dir.path().join("request.json"),
        bad_dir.path().join("outputs/report.json"),
        request_sha256.as_str(),
        &request,
    )?;

    // When: publication streams actual bytes against both the matching and mismatched digests.
    let receipt = super::publish_success_hashed_members(
        &request,
        &request_sha256,
        &ok_plan,
        vec![super::PublishedMember::with_sha256(
            "output",
            b"abc".to_vec(),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad".to_owned(),
        )],
        super::failure_provenance(None),
        ("rust_burn", |_| true),
    )?;
    let refused = super::publish_success_hashed_members(
        &request,
        &request_sha256,
        &bad_plan,
        vec![super::PublishedMember::with_sha256(
            "output",
            b"abc".to_vec(),
            "0".repeat(64),
        )],
        super::failure_provenance(None),
        ("rust_burn", |_| true),
    );

    // Then: matching digest commits cleanly, while mismatched digest fails closed with zero files.
    assert_eq!(receipt, crate::ArtifactPublicationReceipt::Completed);
    assert_eq!(
        std::fs::read(ok_dir.path().join("outputs/output.bin"))?,
        b"abc"
    );
    assert!(ok_dir.path().join("outputs/report.json").is_file());
    assert_eq!(
        refused.map_err(|error| error.code()),
        Err(crate::ArtifactPublicationErrorCode::OutputCommitFailed)
    );
    assert!(!bad_dir.path().join("outputs/output.bin").exists());
    assert!(!bad_dir.path().join("outputs/report.json").exists());
    Ok(())
}

fn sample_forward_request() -> kamerton_contracts::v1::EngineRequest {
    use kamerton_contracts::v1::{
        ENGINE_PROTOCOL_CONTRACT_ID, EngineRequest, EngineRequestValues, ExecutionConfiguration,
        ExecutionConfigurationValues, OutputDeclaration, snapshot_json::object,
    };
    let execution = ExecutionConfiguration::new(ExecutionConfigurationValues {
        engine_id: "rust_burn".into(),
        backend_id: "burn_flex".into(),
        provider_id: "burn".into(),
        configuration_id: "rust_burn_flex_bf16".into(),
        target_id: "cpu".into(),
        device_id: "cpu_host".into(),
        master_dtype: "fp32".into(),
        compute_dtype: "bf16".into(),
        accumulation_dtype: "fp32".into(),
        storage_dtype: "bf16".into(),
        materialization_permission: "forbid".into(),
    });
    EngineRequest::new(EngineRequestValues {
        contract_id: ENGINE_PROTOCOL_CONTRACT_ID.into(),
        request_id: "req-hashed-member-check".into(),
        verb: "forward".into(),
        output_directory: "outputs".into(),
        requested_execution: execution,
        allow_substitution: false,
        configuration: object(vec![]),
        inputs: Box::new([]),
        expected_outputs: Box::new([OutputDeclaration::new(
            "output".into(),
            "kamerton:tensorpack:1.0".into(),
            "application/octet-stream".into(),
            "outputs/output.bin".into(),
        )]),
    })
}
