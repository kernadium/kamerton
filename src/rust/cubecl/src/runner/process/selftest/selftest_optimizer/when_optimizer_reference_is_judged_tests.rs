//! Native optimizer observations use the external existing judge, never another engine route.

use kamerton_contracts::v1::canonicalize_protocol_json;

use super::super::{execution_resolution, selftest_assets};
use super::{FixtureInventory, OperationFailure, array, artifact, execute, field, json, text};

#[test]
fn should_judge_authenticated_optimizer_members_without_device_execution()
-> Result<(), OperationFailure> {
    // Given: all original expected state members for both variants and all four applies.
    let inventory = FixtureInventory::load()?;
    let executions = execution_resolution::admitted_executions();
    assert!(!executions.is_empty(), "compiled HIP routes are absent");
    for execution in executions {
        let row = inventory.route_row("optimizer_apply_kat", &execution)?;
        let input = json(inventory.bytes(text(field(&row, "input_sha256")?)?)?)?;
        selftest_assets::load(&inventory, &row, &input)?;
        let references = array(field(&input, "source_case_manifests")?)?;
        assert_eq!(references.len(), 2);
        // When: each independent retained positive control crosses the canonical state judge.
        for reference in references {
            let manifest = json(inventory.reference_bytes(reference)?)?;
            for apply_number in 1..=4 {
                let mut members = Vec::new();
                for role in [
                    "parameters",
                    "optimizer_state",
                    "optimizer_state_tensorpack",
                    "neuron_reset_ledger",
                ] {
                    members.push(inventory.golden_bytes(artifact(
                        &manifest,
                        &format!("apply{apply_number:02}_next_{role}"),
                    )?)?);
                }
                let members = members.try_into().map_err(|_| {
                    OperationFailure::failed("retained optimizer member closure differs")
                })?;
                // Then: absent route envelopes or required controls stay explicit NoEvidence.
                judge(reference, &execution, apply_number, &members)?;
            }
        }
    }
    Ok(())
}

#[test]
fn should_judge_each_hip_optimizer_apply_and_repeat_its_own_route() -> Result<(), OperationFailure>
{
    // Given: original authenticated starting states and actual HIP, not a CPU peer result.
    let inventory = FixtureInventory::load()?;
    let executions = execution_resolution::admitted_executions();
    assert!(!executions.is_empty(), "compiled HIP routes are absent");
    let device = cubecl::Device::Hip(cubecl::hip::AmdDevice::default());
    for execution in executions {
        let row = inventory.route_row("optimizer_apply_kat", &execution)?;
        let input = json(inventory.bytes(text(field(&row, "input_sha256")?)?)?)?;
        selftest_assets::load(&inventory, &row, &input)?;
        let references = array(field(&input, "source_case_manifests")?)?;
        assert_eq!(references.len(), 2);
        // When: each full ordinary apply set executes twice on the SAME resolved route.
        let first = execute(&device, &inventory, &input, &execution)?;
        let second = execute(&device, &inventory, &input, &execution)?;
        assert_eq!(first.len(), 8);
        assert_eq!(second.len(), first.len());
        for (index, (apply, repeat)) in first.iter().zip(&second).enumerate() {
            // Then: repeatability stays exact and independent judging cannot rescue another apply.
            assert_eq!(apply.variant, repeat.variant);
            assert_eq!(apply.apply_number, repeat.apply_number);
            assert_eq!(apply.members, repeat.members);
            judge(
                &references[index / 4],
                &execution,
                apply.apply_number,
                &apply.members,
            )?;
        }
    }
    Ok(())
}

fn judge(
    reference: &kamerton_contracts::v1::ProtocolJsonValue,
    execution: &kamerton_contracts::v1::ExecutionConfiguration,
    apply_number: u64,
    members: &[Vec<u8>; 4],
) -> Result<(), OperationFailure> {
    let results = super::super::canonical_comparison::compare_optimizer(
        reference,
        execution.compute_dtype(),
        apply_number,
        members,
    )
    .map_err(OperationFailure::io)?;
    super::super::canonical_comparison::require_optimizer_result(&results)
        .map_err(OperationFailure::failed)?;
    eprintln!(
        "CUBECL_EXTERNAL_OPTIMIZER route={} judgments={}",
        execution.configuration_id(),
        String::from_utf8(canonicalize_protocol_json(&results).map_err(OperationFailure::io)?)
            .map_err(OperationFailure::io)?
    );
    Ok(())
}
