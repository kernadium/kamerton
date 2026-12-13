//! Own-route retained applies through rust_optimized's private adapter and the ONE checking-only judge.
use super::*;
#[cfg(feature = "qualification")]
use crate::runner::canonical_comparison;
#[cfg(feature = "qualification")]
use kamerton_contracts::v1::canonicalize_protocol_json;
#[cfg(feature = "qualification")]
use kamerton_cryptography::sha256_hex;
use kamerton_host_runner::selftest::fixtures::array;
use std::error::Error;
#[cfg(feature = "qualification")]
use std::{fs::OpenOptions, io::Write, path::PathBuf};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

#[cfg(feature = "qualification")]
pub(super) fn interpreter() -> Result<PathBuf> {
    Ok(qualification_setup::interpreter()?)
}

pub(super) fn selected(
    inventory: &FixtureInventory,
    execution: &ExecutionConfiguration,
) -> Result<ProtocolJsonValue> {
    Ok(inventory
        .applicable_rows(execution)?
        .into_iter()
        .find(|row| {
            field(row, "purpose")
                .and_then(text)
                .is_ok_and(|purpose| purpose == "optimizer_apply_kat")
        })
        .ok_or("own-route optimizer row absent")?)
}

pub(super) fn references(
    inventory: &FixtureInventory,
    declaration: &ProtocolJsonValue,
) -> Result<Vec<ProtocolJsonValue>> {
    let source = json(inventory.bytes(text(field(declaration, "input_sha256")?)?)?)?;
    let references = array(field(&source, "source_case_manifests")?)?.to_vec();
    if references.len() != 2 {
        return Err("both independent optimizer variants required".into());
    }
    Ok(references)
}

#[cfg(feature = "qualification")]
fn retain(
    mode: &str,
    variant: usize,
    phase: u64,
    run: usize,
    members: &[Vec<u8>; 4],
) -> Result<()> {
    let root =
        qualification_setup::retention_directory("KAMERTON_RUST_OPTIMIZED_OPTIMIZER_CAPTURE_DIR")?;
    let directory = root.join(format!("{mode}-variant{variant}-apply{phase:02}-run{run}"));
    std::fs::create_dir(&directory)?;
    for (name, bytes) in ["parameters", "descriptor", "state", "ledger"]
        .iter()
        .zip(members)
    {
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(directory.join(name))?;
        file.write_all(bytes)?;
        file.sync_all()?;
    }
    Ok(())
}

#[cfg(feature = "qualification")]
fn judge(
    reference: &ProtocolJsonValue,
    mode: &str,
    phase: u64,
    members: &[Vec<u8>; 4],
) -> Result<ProtocolJsonValue> {
    let result = canonical_comparison::compare_optimizer_with_interpreter(
        reference,
        mode,
        phase,
        members,
        &interpreter()?,
    )?;
    eprintln!(
        "RUST_OPTIMIZED_OWN_OPTIMIZER {}",
        String::from_utf8(canonicalize_protocol_json(&result)?)?
    );
    canonical_comparison::require_optimizer_result(&result)?;
    assert_eq!(
        text(field(&result, "manifest_sha256")?)?,
        text(field(reference, "sha256")?)?
    );
    assert_eq!(text(field(&result, "phase")?)?, format!("apply{phase:02}"));
    let digests = array(field(&result, "observed_sha256")?)?;
    assert_eq!(digests.len(), members.len());
    for (digest, member) in digests.iter().zip(members) {
        assert_eq!(text(digest)?, sha256_hex(member));
    }
    Ok(result)
}

#[test]
#[cfg(feature = "qualification")]
fn should_judge_each_own_route_optimizer_apply_and_retain_complete_actual_members() -> Result<()> {
    interpreter()?;
    qualification_setup::fresh_retention("KAMERTON_RUST_OPTIMIZED_OPTIMIZER_CAPTURE_DIR")?;
    // Given: both exact rust_optimized routes and authenticated AdamW32/Hybrid-Q8 independent starts.
    let routes = crate::engine::offered_executions()?.map(|route| route.to_protocol_execution());
    let inventory = FixtureInventory::load("rust_optimized", &routes)?;
    let mut observed = 0;
    for execution in &routes {
        let declaration = selected(&inventory, execution)?;
        let mode = execution.compute_dtype();
        for (variant, reference) in references(&inventory, &declaration)?.iter().enumerate() {
            let manifest = json(inventory.reference_bytes(reference)?)?;
            let configuration =
                super::super::sources::configuration(&inventory, &manifest, execution)?;
            for phase in 1..=4 {
                // When: rust_optimized repeats its real authenticated restore/capture/apply/dump path.
                let members = apply(&inventory, &manifest, &configuration, phase)?;
                let repeated = apply(&inventory, &manifest, &configuration, phase)?;
                assert_eq!(members, repeated);
                retain(mode, variant, phase, 1, &members)?;
                retain(mode, variant, phase, 2, &repeated)?;
                let result = judge(reference, mode, phase, &members)?;
                // Then: actual state identities and the canonical verdict remain inspectable.
                let status = text(field(field(&result, "result")?, "status")?)?;
                assert!(matches!(status, "pass" | "no_evidence"));
                observed += 1;
            }
        }
    }
    assert_eq!(observed, 16);
    Ok(())
}

#[test]
fn should_keep_the_same_two_public_observations_when_private_members_are_retained() -> Result<()> {
    // Given: the existing BF16 public selftest row and its independent manifest pair.
    let routes = crate::engine::offered_executions()?.map(|route| route.to_protocol_execution());
    let inventory = FixtureInventory::load("rust_optimized", &routes)?;
    let execution = &routes[0];
    let declaration = selected(&inventory, execution)?;
    let mut expected = Vec::new();
    for reference in references(&inventory, &declaration)? {
        let manifest = json(inventory.reference_bytes(&reference)?)?;
        let configuration = super::super::sources::configuration(&inventory, &manifest, execution)?;
        for phase in 1..=4 {
            let [parameters, _, state, _] = apply(&inventory, &manifest, &configuration, phase)?;
            expected.extend([parameters, state]);
        }
    }
    // When: public selftest uses the original two-member projection.
    let actual = execute(&inventory, &declaration, execution)?;
    // Then: private retention neither adds public fields nor changes the actual observation bytes.
    assert_eq!(actual.len(), 16);
    assert_eq!(actual, expected);
    Ok(())
}

#[test]
#[cfg(feature = "qualification")]
fn should_refuse_state_corruption_wrong_phase_and_missing_explicit_interpreter() -> Result<()> {
    interpreter()?;
    // Given: one actual BF16 AdamW32 apply and the explicitly selected existing interpreter.
    let routes = crate::engine::offered_executions()?.map(|route| route.to_protocol_execution());
    let inventory = FixtureInventory::load("rust_optimized", &routes)?;
    let declaration = selected(&inventory, &routes[0])?;
    let reference = &references(&inventory, &declaration)?[0];
    let manifest = json(inventory.reference_bytes(reference)?)?;
    let configuration = super::super::sources::configuration(&inventory, &manifest, &routes[0])?;
    let original = apply(&inventory, &manifest, &configuration, 1)?;
    let mut corrupted = original.clone();
    *corrupted[2].last_mut().ok_or("actual state is empty")? ^= 1;
    let mut wrong_identity = original.clone();
    wrong_identity[1] = String::from_utf8(original[1].clone())?
        .replacen(&sha256_hex(&original[2]), &"0".repeat(64), 1)
        .into_bytes();
    let python = interpreter()?;
    let absent = python.with_file_name("absent-rust_optimized-qualification-interpreter");
    assert!(!absent.exists());
    // When: payload CRC, descriptor-bound state SHA, phase or interpreter is invalid.
    let mismatch = canonical_comparison::compare_optimizer_with_interpreter(
        reference, "bf16", 1, &corrupted, &python,
    );
    let identity = canonical_comparison::compare_optimizer_with_interpreter(
        reference,
        "bf16",
        1,
        &wrong_identity,
        &python,
    );
    let phase = canonical_comparison::compare_optimizer_with_interpreter(
        reference, "bf16", 0, &original, &python,
    );
    let missing = canonical_comparison::compare_optimizer_with_interpreter(
        reference, "bf16", 1, &original, &absent,
    );
    // Then: each strict transport refusal fires; no partial verdict becomes PASS.
    assert!(mismatch.is_err_and(|error| {
        error.contains("TensorPackFormatError: payload CRC-32/ISO-HDLC mismatch")
    }));
    assert!(identity.is_err_and(|error| {
        error.contains("TensorPackFormatError: complete-file SHA-256 mismatch")
    }));
    // apply00 has no retained role: calibrated scope validation refuses it before the judge.
    assert!(phase.is_err_and(|error| {
        error.contains("CanonicalReferenceError: calibrated scope labels differ from manifest")
    }));
    assert!(missing.is_err_and(|error| error.contains("locked repository interpreter is absent")));
    assert_eq!(apply(&inventory, &manifest, &configuration, 1)?, original);
    Ok(())
}
