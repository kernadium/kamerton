//! Actual ordinary native optimizer stores; these controls do not admit numerical TOL evidence.

use cubecl::cpu::CpuDevice;
use kamerton_configuration::OptimizerVariant;
use kamerton_cryptography::sha256_hex;
use kamerton_tensorpack::TensorRecord;

use super::super::execution_resolution;
use super::{
    FixtureInventory, OperationFailure, array, artifact, execute, field, json, selftest_case, text,
    update_evidence,
};

#[test]
fn should_execute_both_variants_and_all_four_applies_on_each_cpu_numeric_mode()
-> Result<(), OperationFailure> {
    // Given: both offered HIP identities; CPU below is an explicit developer-only executor.
    let inventory = FixtureInventory::load()?;
    let executions = execution_resolution::admitted_executions();
    let mut modes = Vec::new();
    // When: each existing case executes authenticated ordinary load, update and dump.
    for execution in executions.iter().filter(|execution| {
        execution_resolution::resolve_execution(execution)
            .is_ok_and(|route| matches!(route, crate::engine::CubeClRuntimeRoute::HipAccelerator))
    }) {
        let row = inventory.route_row("optimizer_apply_kat", execution)?;
        let input = json(inventory.bytes(text(field(&row, "input_sha256")?)?)?)?;
        let manifests = array(field(&input, "source_case_manifests")?)?;
        // Each apply loads its authenticated complete starting snapshot and gradient
        // source, prepares/adopts through the ordinary native owner and materializes all members.
        let observed = execute(
            &cubecl::Device::Cpu(CpuDevice),
            &inventory,
            &input,
            execution,
        )?;
        assert_eq!(observed.len(), 8);
        for (index, apply) in observed.iter().enumerate() {
            let variant = if index < 4 {
                OptimizerVariant::AdamW32
            } else {
                OptimizerVariant::HybridBlockwiseAdamW8Bit
            };
            assert_eq!(apply.variant, variant);
            assert_eq!(apply.apply_number, (index % 4 + 1) as u64);
            let manifest = json(inventory.reference_bytes(&manifests[index / 4])?)?;
            verify(&inventory, &manifest, apply)?;
        }
        modes.push(execution.compute_dtype());
    }
    let expected = if cfg!(feature = "hip") {
        vec!["fp32", "bf16"]
    } else {
        vec![]
    };
    assert_eq!(modes, expected);
    // Then: the helper checks all parameter/state identities and exact update counts.
    Ok(())
}

fn verify(
    inventory: &FixtureInventory,
    manifest: &kamerton_contracts::v1::ProtocolJsonValue,
    apply: &super::OptimizerApplyExecution,
) -> Result<(), OperationFailure> {
    // Then: every numerical parameter/state record has the independent expected shape/dtype,
    // the update count advances exactly once and each real descriptor binds its dumped members.
    // Inventory equality is not a tolerance comparison or six-row selftest verdict.
    for (member, suffix) in [
        (0, "next_parameters"),
        (2, "next_optimizer_state_tensorpack"),
    ] {
        let reference = artifact(
            manifest,
            &format!("apply{:02}_{suffix}", apply.apply_number),
        )?;
        let expected = inventory.golden_bytes(reference)?;
        let expected = selftest_case::records(&expected, text(field(reference, "sha256")?)?)?;
        let actual =
            selftest_case::records(&apply.members[member], &sha256_hex(&apply.members[member]))?;
        assert_eq!(inventory_rows(&actual), inventory_rows(&expected));
    }
    assert_eq!(
        update_evidence::update_count(&apply.members[2])?,
        apply.apply_number
    );
    let descriptor = json(&apply.members[1])?;
    for (field_name, member) in [
        ("state_tensorpack", 2),
        ("neuron_reset_generation_ledger", 3),
    ] {
        let identity = field(&descriptor, field_name)?;
        assert_eq!(
            text(field(identity, "sha256")?)?,
            sha256_hex(&apply.members[member])
        );
        assert_eq!(
            text(field(identity, "byte_count")?)?,
            apply.members[member].len().to_string()
        );
    }
    Ok(())
}

fn inventory_rows(records: &[TensorRecord]) -> Vec<(String, Vec<u64>, &'static str)> {
    let mut rows = records
        .iter()
        .map(|record| {
            (
                record.name().as_str().to_owned(),
                record.dimensions().to_vec(),
                record.data_type().identifier(),
            )
        })
        .collect::<Vec<_>>();
    rows.sort();
    rows
}
