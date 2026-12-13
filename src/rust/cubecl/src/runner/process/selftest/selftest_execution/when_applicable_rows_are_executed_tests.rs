//! All six applicable row observations survive in installed roster order before projection.

use cubecl::cpu::CpuDevice;

use super::super::execution_resolution;
use super::super::operation_failure::OperationFailureClass;
use super::{
    FixtureInventory, Observation, OperationFailure, execute, field, require_complete_outputs, text,
};

#[test]
fn should_execute_every_applicable_row_in_roster_order_without_an_outer_identity_codec()
-> Result<(), OperationFailure> {
    // Given: offered HIP identities and retained common/graph/optimizer inputs. The CPU runtime
    // below is an explicit test-only reference executor, not a shipped CPU execution route.
    let inventory = FixtureInventory::load()?;
    let executions = execution_resolution::admitted_executions();
    let mut modes = Vec::new();
    for execution in executions.iter().filter(|execution| {
        execution_resolution::resolve_execution(execution)
            .is_ok_and(|route| matches!(route, crate::engine::CubeClRuntimeRoute::HipAccelerator))
    }) {
        // When: the complete execution runs every applicable row, preserving roster order.
        let mut rows = execute(&cubecl::Device::Cpu(CpuDevice), &inventory, execution)?;
        let declarations = inventory.applicable_rows(execution)?;
        assert_eq!(rows.len(), 6);
        for (observed, expected) in rows.iter().zip(declarations) {
            assert_eq!(observed.declaration, expected);
        }
        assert_eq!(
            rows.iter()
                .map(|row| text(field(&row.declaration, "purpose")?))
                .collect::<Result<Vec<_>, _>>()?,
            [
                "dtype_scalar_conversion_kat",
                "graph_case1a_forward_backward",
                "initialization_kat",
                "normal_random_numbers_kat",
                "optimizer_apply_kat",
                "random_permutation_kat",
            ]
        );
        require_complete_outputs(&rows)?;
        // Then: a one-bit observed exact mismatch refuses without erasing any executed row,
        // repinning its expected bytes, emitting a numerical PASS or inventing identity JSON.
        let Observation::ExactBytes { observed, .. } = &mut rows[0].observation else {
            return Err(OperationFailure::failed(
                "first applicable row was not exact bytes",
            ));
        };
        observed[0] ^= 1;
        let Err(failure) = require_complete_outputs(&rows) else {
            return Err(OperationFailure::failed(
                "complete-row mismatch control survived",
            ));
        };
        assert_eq!(failure.class, OperationFailureClass::Failed);
        assert_eq!(rows.len(), 6);
        let Observation::ExactBytes { observed, .. } = &mut rows[0].observation else {
            return Err(OperationFailure::failed(
                "first applicable row changed kind",
            ));
        };
        observed[0] ^= 1;
        let Observation::Graph(graph) = &mut rows[1].observation else {
            return Err(OperationFailure::failed(
                "second applicable row was not graph",
            ));
        };
        graph.forward.pop();
        let Err(failure) = require_complete_outputs(&rows) else {
            return Err(OperationFailure::failed(
                "missing numerical observable control survived",
            ));
        };
        assert_eq!(failure.class, OperationFailureClass::Failed);
        modes.push(execution.compute_dtype());
    }
    let expected = if cfg!(feature = "hip") {
        vec!["fp32", "bf16"]
    } else {
        vec![]
    };
    assert_eq!(modes, expected);
    Ok(())
}
