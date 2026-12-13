//! Selected-route binding, byte mutation and honest TOL-001 disposition controls.

use super::super::super::execution_resolution;
#[cfg(feature = "hip")]
use super::super::super::selftest_execution::Observation;
use super::super::super::selftest_execution::execute;
use super::{Disposition, FixtureInventory, OperationFailure, bind};
use cubecl::cpu::CpuDevice;

#[test]
fn should_bind_actual_bytes_and_six_results_when_a_test_cpu_executor_consumes_offered_identities()
-> Result<(), OperationFailure> {
    // Given: the complete authenticated roster and both build-owned HIP identities. CPU is an
    // explicit test-only reference executor here, never an admitted process execution route.
    let inventory = FixtureInventory::load()?;
    let mut modes = Vec::new();
    for execution in execution_resolution::admitted_executions()
        .iter()
        .filter(|execution| execution.target_id() == "hip")
    {
        // When: the selected route executes six rows and binds each actual returned pack.
        let rows = execute(&cubecl::Device::Cpu(CpuDevice), &inventory, execution)?;
        let mut result = bind(&inventory, execution, rows)?;
        result.require_bound(&inventory, execution)?;
        require_private_report(&result, execution)?;
        // Then: four exact byte checks pass; graph and optimizer retain eighteen packs without
        // a numerical PASS, and the full offered-roster identity survives the selected subset.
        assert_eq!(result.rows.len(), 6);
        assert_eq!(
            result
                .rows
                .iter()
                .filter(|row| row.disposition == Disposition::Passed)
                .count(),
            4
        );
        assert_eq!(
            result
                .rows
                .iter()
                .filter(|row| row.disposition == Disposition::NoEvidence)
                .count(),
            2
        );
        assert_eq!(
            result
                .rows
                .iter()
                .filter(|row| row.disposition == Disposition::NoEvidence)
                .map(|row| row.outputs.len())
                .sum::<usize>(),
            18
        );
        assert_eq!(
            result.roster_sha256,
            super::super::super::declared_selftest::digest().map_err(OperationFailure::io)?
        );
        for row in &result.rows {
            for output in &row.outputs {
                assert_eq!(
                    output.observed().sha256.as_ref(),
                    kamerton_cryptography::sha256_hex(output.bytes())
                );
            }
        }
        result.rows.swap(0, 1);
        assert!(result.require_bound(&inventory, execution).is_err());
        modes.push(execution.compute_dtype().to_owned());
    }
    let expected = if cfg!(feature = "hip") {
        vec!["fp32", "bf16"]
    } else {
        vec![]
    };
    assert_eq!(modes, expected);
    Ok(())
}

fn require_private_report(
    result: &super::BoundSelftest,
    execution: &kamerton_contracts::v1::ExecutionConfiguration,
) -> Result<(), OperationFailure> {
    use kamerton_contracts::v1::snapshot_json::{array, field, object, string};
    use kamerton_contracts::v1::{EngineRequest, EngineRequestValues, ProtocolJsonValue};
    // Prepared writer control only: the actual outputs above are native CPU observations.
    // These supplied NoEvidence syntax records are not a numerical evaluator or policy claim.
    let request = EngineRequest::new(EngineRequestValues {
        contract_id: "kamerton:engine_protocol:1.0".into(),
        request_id: "private-selftest".into(),
        verb: "selftest".into(),
        output_directory: "outputs".into(),
        requested_execution: execution.clone(),
        allow_substitution: false,
        configuration: object(vec![]),
        inputs: Box::new([]),
        expected_outputs: Box::new([]),
    });
    let mut supplied =
        |_: &ProtocolJsonValue,
         _: &[kamerton_contracts::v1::ArtifactContentObservation],
         tolerances: &[kamerton_contracts::v1::ArtifactContentIdentity]| {
            Ok(tolerances
                .iter()
                .map(|_| {
                    object(vec![
                        ("status", string("no_evidence")),
                        ("reason_id", string("comparison_role_closure")),
                        ("detail_ids", array([])),
                    ])
                })
                .collect())
        };
    let report = result.report(&request, &"0".repeat(64), &mut supplied)?;
    assert_eq!(report.status(), "failed");
    assert_eq!(report.exit_code(), 1);
    assert!(report.outputs().is_empty());
    let evidence = field(report.provenance(), "selftest")
        .ok_or_else(|| OperationFailure::io("private report evidence absent"))?;
    assert_eq!(
        field(&evidence, "fixture_roster_sha256"),
        Some(string(&result.roster_sha256))
    );
    let Some(ProtocolJsonValue::Array(rows)) = field(&evidence, "results") else {
        return Err(OperationFailure::io("private report rows absent"));
    };
    assert_eq!(rows.len(), 6);
    assert_eq!(
        rows.iter()
            .filter(|row| field(row, "verdict") == Some(string("passed")))
            .count(),
        4
    );
    let mut invented =
        |_: &ProtocolJsonValue,
         _: &[kamerton_contracts::v1::ArtifactContentObservation],
         _: &[kamerton_contracts::v1::ArtifactContentIdentity]| {
            Ok(vec![object(vec![("status", string("pass"))]); 2])
        };
    assert!(
        result
            .report(&request, &"0".repeat(64), &mut invented)
            .is_err()
    );
    Ok(())
}

#[cfg(feature = "hip")]
#[test]
fn should_retain_failed_exact_identity_when_observed_bytes_are_mutated()
-> Result<(), OperationFailure> {
    // Given: one offered HIP identity with six CPU-reference observations, for binding only.
    let inventory = FixtureInventory::load()?;
    let execution = execution_resolution::admitted_executions().remove(0);
    let mut rows = execute(&cubecl::Device::Cpu(CpuDevice), &inventory, &execution)?;
    let Observation::ExactBytes { expected, observed } = &mut rows[0].observation else {
        return Err(OperationFailure::failed("first fixture is not exact bytes"));
    };
    let expected_sha256 = kamerton_cryptography::sha256_hex(expected);
    observed[0] ^= 1;
    // When: binding preserves the mismatch rather than repinning an expected answer or aborting.
    let result = bind(&inventory, &execution, rows)?;
    // Then: all rows remain bound, expected/observed identities differ, and no false PASS occurs.
    assert_eq!(result.rows.len(), 6);
    assert_eq!(result.rows[0].disposition, Disposition::Failed);
    assert_eq!(
        result.rows[0].outputs[0].expected().sha256.as_ref(),
        expected_sha256
    );
    assert_ne!(
        result.rows[0].outputs[0].expected(),
        result.rows[0].outputs[0].observed()
    );
    result.require_bound(&inventory, &execution)?;
    Ok(())
}

#[cfg(feature = "hip")]
#[test]
fn should_bind_actual_native_outputs_when_each_offered_hip_route_executes()
-> Result<(), OperationFailure> {
    // Given: only the build-owned HIP routes and independently retained expected source bytes.
    let inventory = FixtureInventory::load()?;
    let mut modes = Vec::new();
    for execution in execution_resolution::admitted_executions()
        .iter()
        .filter(|execution| execution.target_id() == "hip")
    {
        // When: the existing device graph/optimizer owners return actual outputs for one route.
        let result = super::super::execute_bound(
            &cubecl::Device::Hip(cubecl::hip::AmdDevice::default()),
            &inventory,
            execution,
        )?;
        // Then: each selected subset keeps six rows and separate identities, with no numerical PASS.
        result.require_bound(&inventory, execution)?;
        assert_eq!(result.rows.len(), 6);
        assert_eq!(
            result
                .rows
                .iter()
                .filter(|row| row.disposition == Disposition::NoEvidence)
                .count(),
            2
        );
        assert_eq!(
            result
                .rows
                .iter()
                .filter(|row| row.disposition == Disposition::Passed)
                .count(),
            4
        );
        modes.push(execution.compute_dtype().to_owned());
    }
    assert_eq!(modes, ["fp32", "bf16"]);
    Ok(())
}
