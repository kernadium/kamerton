//! Independent reference judging; inventory, unresolved limits and route repeatability stay distinct.

use kamerton_runner_support::read_current_golden_case;

use kamerton_contracts::v1::{ProtocolJsonValue, canonicalize_protocol_json};
use kamerton_tensorpack::encode_tensorpack;

use super::super::{execution_resolution, selftest_assets};
use super::{
    FixtureInventory, OperationFailure, array, artifact, execute, field, json, selftest_case, text,
};

#[test]
fn should_judge_authenticated_graph_fixtures_without_device_execution()
-> Result<(), OperationFailure> {
    // Given: each build-offered route's independent, authenticated graph phase packs.
    let inventory = FixtureInventory::load()?;
    let executions = execution_resolution::admitted_executions();
    assert!(!executions.is_empty(), "compiled HIP routes are absent");
    for execution in executions {
        let row = inventory.route_row("graph_case1a_forward_backward", &execution)?;
        let input = json(inventory.bytes(text(field(&row, "input_sha256")?)?)?)?;
        let references = array(field(&input, "source_case_manifests")?)?;
        assert_eq!(references.len(), 1);
        let manifest = json(inventory.reference_bytes(&references[0])?)?;
        let expected = |phase| {
            inventory.golden_bytes(artifact(&manifest, &format!("phase01_expected_{phase}"))?)
        };
        // When: retained positive controls cross the ONE existing external judge boundary.
        let results = super::super::canonical_comparison::compare_graph(
            &references[0],
            execution.compute_dtype(),
            &expected("forward")?,
            &expected("backward")?,
        )
        .map_err(OperationFailure::io)?;
        // Then: admitted roles judge independently; unsupported roles stay explicit NoEvidence.
        super::super::canonical_comparison::require_graph_results(&results)
            .map_err(OperationFailure::failed)?;
        retain(&execution, &results)?;
    }
    // The other selected benign BF16 cell uses logits/unsigned class labels, not MSE targets.
    for execution in execution_resolution::admitted_executions()
        .iter()
        .filter(|execution| execution.compute_dtype() == "bf16")
    {
        let reference = cross_entropy_reference()?;
        let manifest = json(&inventory.golden_bytes(&reference)?)?;
        let expected = |phase| {
            inventory.golden_bytes(artifact(&manifest, &format!("phase01_expected_{phase}"))?)
        };
        let results = super::super::canonical_comparison::compare_graph(
            &reference,
            execution.compute_dtype(),
            &expected("forward")?,
            &expected("backward")?,
        )
        .map_err(OperationFailure::io)?;
        super::super::canonical_comparison::require_graph_results(&results)
            .map_err(OperationFailure::failed)?;
        retain(execution, &results)?;
    }
    Ok(())
}

#[test]
fn should_judge_each_hip_graph_against_reference_and_repeat_its_own_route()
-> Result<(), OperationFailure> {
    // Given: actual HIP routes, not a CPU peer, and the complete original comparison declarations.
    let inventory = FixtureInventory::load()?;
    let executions = execution_resolution::admitted_executions();
    assert!(!executions.is_empty(), "compiled HIP routes are absent");
    let device = cubecl::Device::Hip(cubecl::hip::AmdDevice::default());
    for execution in executions {
        let row = inventory.route_row("graph_case1a_forward_backward", &execution)?;
        let input = json(inventory.bytes(text(field(&row, "input_sha256")?)?)?)?;
        selftest_assets::load(&inventory, &row, &input)?;
        let references = array(field(&input, "source_case_manifests")?)?;
        assert_eq!(references.len(), 1);
        // When: two fresh ordinary captures execute on the SAME resolved HIP route.
        let first = execute(&device, &inventory, &input, &execution)?;
        let second = execute(&device, &inventory, &input, &execution)?;
        let forward = encode_tensorpack(first.forward).map_err(OperationFailure::io)?;
        let backward = encode_tensorpack(first.backward).map_err(OperationFailure::io)?;
        // Then: route-local repeatability is exact, separately from independent reference judging.
        assert_eq!(
            forward,
            encode_tensorpack(second.forward).map_err(OperationFailure::io)?
        );
        assert_eq!(
            backward,
            encode_tensorpack(second.backward).map_err(OperationFailure::io)?
        );
        let results = super::super::canonical_comparison::compare_graph(
            &references[0],
            execution.compute_dtype(),
            &forward,
            &backward,
        )
        .map_err(OperationFailure::io)?;
        super::super::canonical_comparison::require_graph_results(&results)
            .map_err(OperationFailure::failed)?;
        retain(&execution, &results)?;
    }
    Ok(())
}

#[test]
fn should_judge_selected_cross_entropy_stores_and_repeat_the_same_hip_bf16_route()
-> Result<(), OperationFailure> {
    // Given: the second selected benign BF16 manifest and its original unsigned class targets.
    let inventory = FixtureInventory::load()?;
    let reference = cross_entropy_reference()?;
    let manifest = json(&inventory.golden_bytes(&reference)?)?;
    let device = cubecl::Device::Hip(cubecl::hip::AmdDevice::default());
    let executions = execution_resolution::admitted_executions();
    let routes = executions
        .iter()
        .filter(|execution| execution.compute_dtype() == "bf16")
        .collect::<Vec<_>>();
    assert!(!routes.is_empty(), "actual HIP BF16 route is absent");
    for execution in routes {
        let configuration = selftest_case::configuration(&inventory, &manifest, execution)?;
        // When: the existing ordinary capture executes twice, without any CPU-peer result.
        let first = super::run(&device, &inventory, &manifest, &configuration)?;
        let second = super::run(&device, &inventory, &manifest, &configuration)?;
        let forward = encode_tensorpack(first.forward).map_err(OperationFailure::io)?;
        let backward = encode_tensorpack(first.backward).map_err(OperationFailure::io)?;
        // Then: every forward/backward store repeats exactly and is independently reference-joined.
        assert_eq!(
            forward,
            encode_tensorpack(second.forward).map_err(OperationFailure::io)?
        );
        assert_eq!(
            backward,
            encode_tensorpack(second.backward).map_err(OperationFailure::io)?
        );
        let results = super::super::canonical_comparison::compare_graph(
            &reference,
            execution.compute_dtype(),
            &forward,
            &backward,
        )
        .map_err(OperationFailure::io)?;
        super::super::canonical_comparison::require_graph_results(&results)
            .map_err(OperationFailure::failed)?;
        retain(execution, &results)?;
    }
    Ok(())
}

fn cross_entropy_reference() -> Result<ProtocolJsonValue, OperationFailure> {
    // Read: exact retained BF16 benign cross-entropy manifest; no source/answer regeneration.
    read_current_golden_case(
        std::path::Path::new(crate::TEST_REPOSITORY_ROOT),
        "1b",
        "bf16",
    )
    .map_err(OperationFailure::io)
}

fn retain(
    execution: &kamerton_contracts::v1::ExecutionConfiguration,
    results: &ProtocolJsonValue,
) -> Result<(), OperationFailure> {
    eprintln!(
        "CUBECL_EXTERNAL_GRAPH route={} judgments={}",
        execution.configuration_id(),
        String::from_utf8(canonicalize_protocol_json(results).map_err(OperationFailure::io)?)
            .map_err(OperationFailure::io)?
    );
    // NoEvidence is retained, not upgraded to a whole-route qualification claim.
    Ok(())
}
