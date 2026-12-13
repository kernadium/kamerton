//! Complete observed inventories from actual ordinary native graph execution, not TOL admission.

use cubecl::cpu::CpuDevice;
use kamerton_contracts::v1::ExecutionConfiguration;
use kamerton_tensorpack::TensorRecord;

use super::super::execution_resolution;
use super::{
    FixtureInventory, OperationFailure, array, artifact, execute, field, json, selftest_case, text,
};

#[test]
fn should_collect_every_forward_and_backward_store_on_each_cpu_numeric_mode()
-> Result<(), OperationFailure> {
    // Given: both offered HIP identities; CPU below is an explicit developer-only executor.
    let inventory = FixtureInventory::load()?;
    let executions = execution_resolution::admitted_executions();
    let mut modes = Vec::new();
    // When: each existing case executes the ordinary graph fixture helper.
    for execution in executions.iter().filter(|execution| {
        execution_resolution::resolve_execution(execution)
            .is_ok_and(|route| matches!(route, crate::engine::CubeClRuntimeRoute::HipAccelerator))
    }) {
        exercise(&inventory, execution)?;
        modes.push(execution.compute_dtype());
    }
    let expected = if cfg!(feature = "hip") {
        vec!["fp32", "bf16"]
    } else {
        vec![]
    };
    assert_eq!(modes, expected);
    // Then: the helper checks every retained forward and backward physical representation.
    Ok(())
}

fn exercise(
    inventory: &FixtureInventory,
    execution: &ExecutionConfiguration,
) -> Result<(), OperationFailure> {
    let row = inventory.route_row("graph_case1a_forward_backward", execution)?;
    let input = json(inventory.bytes(text(field(&row, "input_sha256")?)?)?)?;
    let manifests = array(field(&input, "source_case_manifests")?)?;
    let manifest = json(inventory.reference_bytes(&manifests[0])?)?;
    // When: the product captures retained parameters, executes forward/loss and consumes
    // the very same one-use native authority in backward, with the resolved stored dtype.
    let observed = execute(
        &cubecl::Device::Cpu(CpuDevice),
        inventory,
        &input,
        execution,
    )?;
    // Then: both phases contain every retained observable with exact physical representation.
    // No numerical comparison or tolerance qualification is claimed by inventory equality.
    for (phase, records) in [
        ("phase01_expected_forward", observed.forward),
        ("phase01_expected_backward", observed.backward),
    ] {
        let reference = artifact(&manifest, phase)?;
        let expected = inventory.golden_bytes(reference)?;
        let expected = selftest_case::records(&expected, text(field(reference, "sha256")?)?)?;
        let mut expected_inventory = inventory_rows(&expected);
        let mut observed_inventory = inventory_rows(&records);
        expected_inventory.sort();
        observed_inventory.sort();
        assert_eq!(
            observed_inventory,
            expected_inventory,
            "{} {phase}",
            execution.compute_dtype()
        );
    }
    Ok(())
}

fn inventory_rows(records: &[TensorRecord]) -> Vec<(String, Vec<u64>, &'static str)> {
    records
        .iter()
        .map(|record| {
            (
                record.name().as_str().to_owned(),
                record.dimensions().to_vec(),
                record.data_type().identifier(),
            )
        })
        .collect()
}

#[test]
fn should_bind_only_actual_offered_execution_to_retained_configuration_without_device_work()
-> Result<(), OperationFailure> {
    // Given: authenticated retained sources and every finite actual CubeCL build offer.
    let inventory = FixtureInventory::load()?;
    for execution in execution_resolution::admitted_executions() {
        let row = inventory.route_row("graph_case1a_forward_backward", &execution)?;
        let input = json(inventory.bytes(text(field(&row, "input_sha256")?)?)?)?;
        let manifest =
            json(inventory.reference_bytes(&array(field(&input, "source_case_manifests")?)?[0])?)?;
        // When: the retained configuration is rebound through the engine-owned route admission.
        let configuration = selftest_case::configuration(&inventory, &manifest, &execution)?;
        let value = json(&configuration.serialize().map_err(OperationFailure::io)?)?;
        // Then: exact route identity survives, while a foreign engine alias refuses before work.
        assert_eq!(
            kamerton_contracts::v1::canonicalize_protocol_json(field(
                &value,
                "execution_configuration"
            )?)
            .map_err(OperationFailure::io)?,
            kamerton_contracts::v1::canonicalize_protocol_json(&execution.to_protocol_json())
                .map_err(OperationFailure::io)?
        );
        let mut foreign = execution.to_protocol_json();
        let kamerton_contracts::v1::ProtocolJsonValue::Object(members) = &mut foreign else {
            return Err(OperationFailure::io("test execution is not an object"));
        };
        for (name, value) in members {
            if name.as_ref() == "engine_id" {
                *value = kamerton_contracts::v1::ProtocolJsonValue::String("rust_burn".into());
            }
        }
        let foreign = kamerton_contracts::v1::request_schema::parse_execution(foreign)
            .map_err(OperationFailure::io)?;
        assert!(selftest_case::configuration(&inventory, &manifest, &foreign).is_err());
    }
    Ok(())
}
