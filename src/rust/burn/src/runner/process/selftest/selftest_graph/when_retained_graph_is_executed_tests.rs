//! Host representation/source controls and a separately bounded actual native graph control.

use kamerton_runner_support::read_current_golden_case;

use super::*;

#[test]
fn should_bind_every_retained_graph_source_and_phase_inventory_without_device_execution()
-> Result<(), Box<dyn std::error::Error>> {
    // Given: the exact Burn route row and authenticated independent retained case.
    let inventory = FixtureInventory::load()?;
    admit_sources(&inventory)?;
    let manifest = manifest(&inventory)?;
    // When: complete configuration, logical inputs and independent phase packs are admitted.
    let configuration = selftest_case::configuration(&inventory, &manifest)?;
    assert_eq!(
        kamerton_contracts::v1::canonicalize_protocol_json(field(
            &json(&configuration.serialize()?)?,
            "execution_configuration"
        )?)?,
        kamerton_contracts::v1::canonicalize_protocol_json(
            &inventory.execution.to_protocol_json()
        )?
    );
    let input = selftest_case::tensor(&inventory, &manifest, "logical_input")?;
    let target = selftest_case::tensor(&inventory, &manifest, "logical_target")?;
    assert!(!selftest_case::binary32(&input)?.is_empty());
    assert!(!selftest_case::binary32(&target)?.is_empty());
    let forward = inventory.golden_bytes(artifact(&manifest, "phase01_expected_forward")?)?;
    let backward = inventory.golden_bytes(artifact(&manifest, "phase01_expected_backward")?)?;
    let forward = selftest_case::records(&forward, &sha256_hex(&forward))?;
    let backward = selftest_case::records(&backward, &sha256_hex(&backward))?;
    // Then: all retained physical observables exist, without claiming their native execution.
    assert_eq!(
        forward
            .iter()
            .map(|record| record.name().as_str())
            .collect::<Vec<_>>(),
        [
            "blocks.00000000.next_residual_stream",
            "blocks.00000001.next_residual_stream",
            "prediction"
        ]
    );
    assert_eq!(backward.len(), 14);
    Ok(())
}

#[test]
fn should_preserve_exact_bits_and_typed_failure_when_residual_storage_is_projected()
-> Result<(), Box<dyn std::error::Error>> {
    // Given: actual typed host transaction data with BF16 signed zero and a finite normal.
    let values = vec![bf16::from_bits(0x8000), bf16::from_bits(0x3f80)];
    let data = TensorData::new(values.clone(), [1, 2]);
    // When: the same residual publication adapter captures its exact finite storage bits.
    let record = residual_record("blocks.00000000.next_residual_stream", [1, 2], data)?;
    // Then: no widening/rounding occurs and dtype, shape and nonfinite substitutions refuse.
    assert_eq!(record.payload(), [0x00, 0x80, 0x80, 0x3f]);
    assert!(
        residual_record(
            "blocks.00000000.next_residual_stream",
            [2, 1],
            TensorData::new(values, [1, 2])
        )
        .is_err()
    );
    assert!(
        residual_record(
            "blocks.00000000.next_residual_stream",
            [1, 2],
            TensorData::new(vec![0.0_f32, 1.0], [1, 2])
        )
        .is_err()
    );
    let failure = residual_record(
        "blocks.00000000.next_residual_stream",
        [1, 2],
        TensorData::new(vec![bf16::NAN, bf16::from_bits(0)], [1, 2]),
    )
    .err()
    .ok_or("nonfinite residual admitted")?;
    assert_eq!(failure.failure().0, 3);
    Ok(())
}

#[test]
fn should_preserve_fp32_bits_and_typed_failure_when_residual_store_is_declared_fp32()
-> Result<(), Box<dyn std::error::Error>> {
    // Given: FP32 signed zero and a value not exactly BF16-representable.
    let values = vec![-0.0_f32, 257.0 / 256.0];
    let data = TensorData::new(values, [1, 2]);
    // When: the shared terminal adapter is explicitly bound to FP32 storage.
    let record = residual_record_for_dtype("residual", [1, 2], data.clone(), DType::F32)?;
    // Then: the exact source bytes survive; a BF16 declaration cannot disguise this payload.
    assert_eq!(record.payload(), [0, 0, 0, 128, 0, 128, 128, 63]);
    assert_eq!(record.data_type(), ElementDataType::Binary32);
    assert!(residual_record_for_dtype("residual", [1, 2], data, DType::BF16).is_err());
    let failure = residual_record_for_dtype(
        "residual",
        [1, 1],
        TensorData::new(vec![f32::NAN], [1, 1]),
        DType::F32,
    )
    .err()
    .ok_or("nonfinite FP32 residual admitted")?;
    assert_eq!(failure.failure().0, 3);
    Ok(())
}

#[test]
fn should_distinguish_physical_inventory_checks_from_numerical_verdicts()
-> Result<(), Box<dyn std::error::Error>> {
    // Given: equal physical inventories with independently different finite value bits.
    let record = |bits| {
        residual_record(
            "blocks.00000000.next_residual_stream",
            [1, 1],
            TensorData::new(vec![bf16::from_bits(bits)], [1, 1]),
        )
    };
    let expected = encode_tensorpack(vec![record(0x3f80)?])?;
    let wrong_values = encode_tensorpack(vec![record(0x4000)?])?;
    // When: only the existing physical representation projection is checked.
    selftest_case::require_inventory(&expected, &wrong_values)?;
    // Then: distinct values remain distinct; inventory completeness did not issue numerical PASS.
    assert_ne!(sha256_hex(&expected), sha256_hex(&wrong_values));
    assert!(selftest_case::require_inventory(&expected, &[]).is_err());
    Ok(())
}

#[test]
fn should_collect_complete_native_graph_phases_from_the_same_one_use_tape()
-> Result<(), Box<dyn std::error::Error>> {
    // Given: exact retained sources and the actual native Burn capability guard.
    let inventory = FixtureInventory::load()?;
    eprintln!("Burn private graph phase: native capability guard begins");
    super::super::ordinary_capability::require_backend(inventory.execution.backend_id(), false)
        .map_err(|(_, message)| message)?;
    eprintln!("Burn private graph phase: native capability guard complete");
    // When: actual forward stores and existing ordinary reverse execute on the same owner.
    let observed = execute(&inventory)?;
    // Then: complete retained physical phase inventories join, with authority consumption checked.
    require_complete(&inventory, &manifest(&inventory)?, &observed)?;
    assert!(!observed.forward.is_empty());
    assert!(!observed.backward.is_empty());
    Ok(())
}

#[test]
fn should_authenticate_tolerance_role_joins_without_qualifying_retained_fixture_bytes()
-> Result<(), Box<dyn std::error::Error>> {
    // Given: the existing benign BF16 manifest and its independent retained phase packs.
    let inventory = FixtureInventory::load()?;
    let manifest = manifest(&inventory)?;
    let forward = inventory.golden_bytes(artifact(&manifest, "phase01_expected_forward")?)?;
    let backward = inventory.golden_bytes(artifact(&manifest, "phase01_expected_backward")?)?;
    // When: equal retained words cross the external judge boundary, not the model producer.
    let results = compare_external(&inventory, &forward, &backward)?;
    eprintln!(
        "BURN_EXTERNAL_TOLERANCE_FIXTURE {}",
        String::from_utf8(kamerton_contracts::v1::canonicalize_protocol_json(
            &results
        )?)?
    );
    // Then: all twelve admitted fixture-role joins work, but five remain NoEvidence.
    require_admitted_role_results(&results)?;
    let row = inventory.route_row("graph_case1a_forward_backward")?;
    let input = json(inventory.bytes(text(field(&row, "input_sha256")?)?)?)?;
    let reference = array(field(&input, "source_case_manifests")?)?
        .first()
        .ok_or("retained graph manifest absent")?;
    let mut substituted = reference
        .object_members()
        .ok_or("manifest reference is not an object")?
        .to_vec();
    for (name, value) in &mut substituted {
        if name.as_ref() == "sha256" {
            *value = ProtocolJsonValue::String("0".repeat(64).into());
        }
    }
    assert!(
        crate::test_support::canonical_comparison::compare_graph(
            &ProtocolJsonValue::Object(substituted.into()),
            "bf16",
            &forward,
            &backward,
        )
        .is_err()
    );
    Ok(())
}

#[test]
fn should_retain_external_tolerance_judgments_for_actual_native_graph_outputs()
-> Result<(), Box<dyn std::error::Error>> {
    // Given: the existing authenticated training case and ordinary route, not wiring overrides.
    let inventory = FixtureInventory::load()?;
    super::super::ordinary_capability::require_backend(inventory.execution.backend_id(), false)
        .map_err(|(_, message)| message)?;
    // When: unchanged forward/backward executes before the external canonical judge reads packs.
    let observed = execute(&inventory)?;
    require_complete(&inventory, &manifest(&inventory)?, &observed)?;
    let results = compare_external(&inventory, &observed.forward, &observed.backward)?;
    eprintln!(
        "BURN_EXTERNAL_TOLERANCE_GRAPH {}",
        String::from_utf8(kamerton_contracts::v1::canonicalize_protocol_json(
            &results
        )?)?
    );
    // Then: actual outputs must pass the ten admissible roles. The seven refused
    // roles remain printed and prevent whole-graph qualification even on test success.
    require_admitted_role_results(&results)?;
    Ok(())
}

fn require_admitted_role_results(results: &ProtocolJsonValue) -> Result<(), String> {
    const ADMITTED: [&str; 10] = [
        "blocks.00000000.next_residual_stream",
        "blocks.00000001.next_residual_stream",
        "blocks.00000001.down_projection.weight",
        "blocks.00000001.gate_projection.weight",
        "blocks.00000001.up_projection.weight",
        "final_normalization.normalization_scale",
        "prediction",
        "loss",
        "output_projection.bias",
        "output_projection.weight",
    ];
    let phases = array(results)?;
    assert_eq!(phases.len(), 2);
    let mut admitted = Vec::new();
    let mut refused = 0;
    for phase in phases {
        for role in array(field(phase, "roles")?)? {
            let name = text(field(role, "stored_name")?)?;
            let result = field(role, "result")?;
            if ADMITTED.contains(&name) {
                assert_eq!(
                    field(result, "passed")?,
                    &ProtocolJsonValue::Boolean(true),
                    "admissible calibrated role failed: {name}"
                );
                admitted.push(name);
            } else {
                assert_eq!(text(field(result, "status")?)?, "no_evidence");
                assert_eq!(
                    text(field(result, "reason_id")?)?,
                    "calibrated_required_control_evidence"
                );
                assert!(!array(field(result, "unresolved_requirement_ids")?)?.is_empty());
                refused += 1;
            }
        }
    }
    admitted.sort_unstable();
    let mut expected = ADMITTED;
    expected.sort_unstable();
    assert_eq!(admitted, expected);
    assert_eq!(refused, 7);
    Ok(())
}

fn compare_external(
    inventory: &FixtureInventory,
    forward: &[u8],
    backward: &[u8],
) -> Result<ProtocolJsonValue, String> {
    let row = inventory.route_row("graph_case1a_forward_backward")?;
    let input = json(inventory.bytes(text(field(&row, "input_sha256")?)?)?)?;
    let references = array(field(&input, "source_case_manifests")?)?;
    if references.len() != 1 || inventory.execution.compute_dtype() != "bf16" {
        return Err(
            "external calibrated graph control requires the exact retained BF16 case".into(),
        );
    }
    let judgment = crate::test_support::canonical_comparison::compare_graph(
        &references[0],
        inventory.execution.compute_dtype(),
        forward,
        backward,
    )?;
    crate::test_support::canonical_comparison::require_graph_results(&judgment)?;
    Ok(judgment)
}

#[test]
fn should_judge_actual_bf16_cross_entropy_stores_on_the_selected_native_route()
-> Result<(), Box<dyn std::error::Error>> {
    // Given: the existing independent benign BF16 case1b, not a replacement selftest row.
    let inventory = FixtureInventory::load()?;
    let reference = read_current_golden_case(
        std::path::Path::new(crate::test_support::REPOSITORY_ROOT),
        "1b",
        "bf16",
    )?;
    let manifest = json(&inventory.golden_bytes(&reference)?)?;
    // When: the same Burn graph, autodiff and declared stores execute twice on their own route.
    let actual = execute_case(&inventory, &manifest)?;
    let repeated = execute_case(&inventory, &manifest)?;
    assert_eq!(actual.forward, repeated.forward);
    assert_eq!(actual.backward, repeated.backward);
    let judgments = crate::test_support::canonical_comparison::compare_graph(
        &reference,
        "bf16",
        &actual.forward,
        &actual.backward,
    )?;
    crate::test_support::canonical_comparison::require_graph_results(&judgments)?;
    eprintln!(
        "BURN_EXTERNAL_CROSS_ENTROPY {}",
        String::from_utf8(kamerton_contracts::v1::canonicalize_protocol_json(
            &judgments
        )?)?
    );
    // Then: exact identities, dtype/shape and every persisted role join the ONE shared judge.
    let mut judged = 0;
    for (phase, bytes) in array(&judgments)?
        .iter()
        .zip([&actual.forward, &actual.backward])
    {
        assert_eq!(
            text(field(phase, "manifest_sha256")?)?,
            text(field(&reference, "sha256")?)?
        );
        assert_eq!(text(field(phase, "observed_sha256")?)?, sha256_hex(bytes));
        let roles = array(field(phase, "roles")?)?;
        assert_eq!(
            roles.len(),
            selftest_case::records(bytes, &sha256_hex(bytes))?.len()
        );
        for role in roles {
            let result = field(role, "result")?;
            assert_eq!(field(result, "passed")?, &ProtocolJsonValue::Boolean(true));
            judged += 1;
        }
    }
    assert_eq!(judged, 16);
    Ok(())
}
