//! Actual scalar graph captures, authenticated reference joins and distinct unresolved verdicts.

use kamerton_runner_support::read_current_golden_case;

use super::super::super::canonical_comparison;
use super::*;
use kamerton_contracts::v1::{ElementDataType, canonicalize_protocol_json};
use kamerton_cryptography::sha256_hex;

#[test]
fn should_execute_both_actual_graph_routes_and_publish_every_expected_phase_record()
-> Result<(), Box<dyn std::error::Error>> {
    // Given: authenticated build-owned rust_educational route rows and independently retained source bytes.
    let inventory = FixtureInventory::load()?;
    // When: the ordinary native scalar/BF16 graph and one-use reverse execute.
    let rows = execute(&inventory)?;
    // Then: both complete physical phase inventories are present; no public numerical PASS is asserted.
    assert_eq!(rows.len(), 2);
    let mut modes = rows.iter().map(|row| row.mode.as_str()).collect::<Vec<_>>();
    modes.sort_unstable();
    assert_eq!(modes, ["bf16", "fp32"]);
    for row in rows {
        assert_eq!(selftest_case::records(&row.forward)?.len(), 3);
        assert_eq!(selftest_case::records(&row.backward)?.len(), 14);
    }
    Ok(())
}

#[test]
fn should_refuse_a_missing_record_without_confusing_inventory_with_numerical_comparison()
-> Result<(), Box<dyn std::error::Error>> {
    // Given: one complete actual forward phase.
    let inventory = FixtureInventory::load()?;
    let mut rows = execute(&inventory)?;
    let row = rows.pop().ok_or("graph row absent")?;
    let mut records = selftest_case::records(&row.forward)?;
    // When: only a numerical bit changes, then a complete tensor record is removed.
    let record = records.remove(0);
    let mut payload = record.payload().to_vec();
    payload[0] ^= 1;
    records.push(TensorRecord::new(
        record.name().clone(),
        record.data_type(),
        record.dimensions().to_vec(),
        payload,
    )?);
    let altered = encode_tensorpack(records.clone())?;
    assert!(selftest_case::require_inventory(&row.forward, &altered).is_ok());
    records.pop();
    // Then: inventory admits same-layout changed values but refuses a missing tensor; it is not a verdict.
    assert!(selftest_case::require_inventory(&row.forward, &encode_tensorpack(records)?).is_err());
    Ok(())
}

#[test]
fn should_judge_actual_graph_outputs_and_repeat_only_the_same_scalar_route()
-> Result<(), Box<dyn std::error::Error>> {
    // Given: authenticated rust_educational declarations, not another engine's outputs or producing code.
    let inventory = FixtureInventory::load()?;
    for declaration in inventory.route_rows("graph_case1a_forward_backward")? {
        let input = json(inventory.bytes(text(field(&declaration, "input_sha256")?)?)?)?;
        let references = array(field(&input, "source_case_manifests")?)?;
        assert_eq!(references.len(), 1);
        // When: two fresh owners execute the same resolved scalar route and consume their own tape.
        let observed = run(&inventory, &declaration)?;
        let repeated = run(&inventory, &declaration)?;
        assert_eq!(observed.forward, repeated.forward);
        assert_eq!(observed.backward, repeated.backward);
        let result = canonical_comparison::compare_graph(
            &references[0],
            &observed.mode,
            &observed.forward,
            &observed.backward,
        )?;
        // Then: every actual stored role joins the ONE judge; unresolved evidence is not PASS.
        canonical_comparison::require_graph_results(&result)?;
        let phases = array(&result)?;
        let mut judged = 0;
        for (phase, bytes) in phases.iter().zip([&observed.forward, &observed.backward]) {
            assert_eq!(
                text(field(phase, "manifest_sha256")?)?,
                text(field(&references[0], "sha256")?)?
            );
            assert_eq!(text(field(phase, "observed_sha256")?)?, sha256_hex(bytes));
            let roles = array(field(phase, "roles")?)?;
            assert_eq!(roles.len(), selftest_case::records(bytes)?.len());
            for role in roles {
                let diagnostic = field(role, "result")?;
                if observed.mode == "fp32" {
                    // Read: this native exp/sqrt route has no admitted elementary envelope.
                    assert_eq!(text(field(diagnostic, "status")?)?, "no_evidence");
                } else if field(diagnostic, "status").is_err() {
                    judged += 1;
                }
            }
        }
        if observed.mode == "bf16" {
            assert!(
                judged > 0,
                "the admitted BF16 subset performed zero judgments"
            );
        }
        eprintln!(
            "RUST_EDUCATIONAL_EXTERNAL_GRAPH mode={} judgments={}",
            observed.mode,
            String::from_utf8(canonicalize_protocol_json(&result)?)?
        );
    }
    Ok(())
}

#[test]
fn should_judge_actual_bf16_cross_entropy_stores_without_a_peer_route()
-> Result<(), Box<dyn std::error::Error>> {
    // Given: the existing benign BF16 cross-entropy manifest and unsigned class targets.
    let inventory = FixtureInventory::load()?;
    // Read: exact retained case1b source, not a regenerated answer or invented fixture identity.
    let reference = read_current_golden_case(
        &std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../.."),
        "1b",
        "bf16",
    )?;
    let manifest = json(
        &kamerton_host_runner::selftest::fixtures::golden_bytes_for_document(
            &inventory.document,
            &reference,
        )?,
    )?;
    // When: ordinary rust_educational forward/cache/reverse operations repeat on their own BF16 route.
    let observed = run_case(&inventory, &manifest)?;
    let repeated = run_case(&inventory, &manifest)?;
    assert_eq!(observed.mode, "bf16");
    assert_eq!(observed.forward, repeated.forward);
    assert_eq!(observed.backward, repeated.backward);
    let result = canonical_comparison::compare_graph(
        &reference,
        &observed.mode,
        &observed.forward,
        &observed.backward,
    )?;
    eprintln!(
        "RUST_EDUCATIONAL_EXTERNAL_CROSS_ENTROPY judgments={}",
        String::from_utf8(canonicalize_protocol_json(&result)?)?
    );
    // Then: all persisted roles use the existing judge; neither a peer nor NoEvidence is PASS.
    canonical_comparison::require_graph_results(&result)?;
    for (phase, bytes) in array(&result)?
        .iter()
        .zip([&observed.forward, &observed.backward])
    {
        let roles = array(field(phase, "roles")?)?;
        assert_eq!(roles.len(), selftest_case::records(bytes)?.len());
        assert_eq!(text(field(phase, "observed_sha256")?)?, sha256_hex(bytes));
        assert!(roles.iter().all(|role| {
            field(role, "result").is_ok_and(|diagnostic| field(diagnostic, "status").is_err())
        }));
    }
    Ok(())
}

#[test]
fn should_refuse_foreign_manifest_identity_and_numeric_mode_before_judging()
-> Result<(), Box<dyn std::error::Error>> {
    // Given: one authenticated manifest and complete actual rust_educational phase observations.
    let inventory = FixtureInventory::load()?;
    let declaration = inventory
        .route_rows("graph_case1a_forward_backward")?
        .pop()
        .ok_or("graph declaration absent")?;
    let input = json(inventory.bytes(text(field(&declaration, "input_sha256")?)?)?)?;
    let reference = &array(field(&input, "source_case_manifests")?)?[0];
    let observed = run(&inventory, &declaration)?;
    let mut members = reference
        .object_members()
        .ok_or("manifest reference not an object")?
        .to_vec();
    for (name, value) in &mut members {
        if name.as_ref() == "sha256" {
            *value = ProtocolJsonValue::String("0".repeat(64).into());
        }
    }
    // When: source identity or requested dtype is substituted without changing the captures.
    let foreign = canonical_comparison::compare_graph(
        &ProtocolJsonValue::Object(members.into()),
        &observed.mode,
        &observed.forward,
        &observed.backward,
    );
    let mode = if observed.mode == "bf16" {
        "fp32"
    } else {
        "bf16"
    };
    let mistyped =
        canonical_comparison::compare_graph(reference, mode, &observed.forward, &observed.backward);
    // Then: both fail their exact authentication guard, not a numerical threshold or NoEvidence.
    assert!(foreign.is_err_and(|error| error.contains("retained identity differs")));
    assert!(mistyped.is_err_and(|error| error.contains("manifest numeric mode differs")));
    Ok(())
}

#[test]
fn should_refuse_missing_retyped_and_reshaped_roles_even_when_native_limits_are_unbound()
-> Result<(), Box<dyn std::error::Error>> {
    // Given: an FP32 capture whose numerical route remains explicitly unqualified.
    let inventory = FixtureInventory::load()?;
    for declaration in inventory.route_rows("graph_case1a_forward_backward")? {
        let input = json(inventory.bytes(text(field(&declaration, "input_sha256")?)?)?)?;
        if text(field(&input, "numeric_mode")?)? != "fp32" {
            continue;
        }
        let reference = &array(field(&input, "source_case_manifests")?)?[0];
        let observed = run(&inventory, &declaration)?;
        let mut records = selftest_case::records(&observed.forward)?;
        let record = records.remove(0);
        // When: the role is absent, then its independently valid container changes dtype or shape.
        let missing = canonical_comparison::compare_graph(
            reference,
            "fp32",
            &encode_tensorpack(records.clone())?,
            &observed.backward,
        );
        assert!(
            missing.is_err_and(|error| error.contains("mandatory persisted role closure differs"))
        );
        let wrong_type = TensorRecord::new(
            record.name().clone(),
            ElementDataType::Unsigned32,
            record.dimensions().to_vec(),
            record.payload().to_vec(),
        )?;
        let mut retyped = records.clone();
        retyped.push(wrong_type);
        let retyped = canonical_comparison::compare_graph(
            reference,
            "fp32",
            &encode_tensorpack(retyped)?,
            &observed.backward,
        );
        assert!(retyped.is_err_and(|error| error.contains("observed storage dtype differs")));
        let mut dimensions = record.dimensions().to_vec();
        dimensions.reverse();
        assert_ne!(dimensions, record.dimensions());
        records.push(TensorRecord::new(
            record.name().clone(),
            record.data_type(),
            dimensions,
            record.payload().to_vec(),
        )?);
        let reshaped = canonical_comparison::compare_graph(
            reference,
            "fp32",
            &encode_tensorpack(records)?,
            &observed.backward,
        );
        // Then: exact physical guards still fire; unresolved bounds never admit malformed artifacts.
        assert!(reshaped.is_err_and(|error| error.contains("exact dtype or shape differs")));
        return Ok(());
    }
    Err("FP32 graph declaration absent".into())
}
