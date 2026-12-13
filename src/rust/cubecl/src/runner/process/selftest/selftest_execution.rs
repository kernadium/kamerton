//! Internal six-row execution storage, deliberately independent of an unselected report codec.
use kamerton_configuration::OptimizerVariant;
use kamerton_contracts::v1::{
    ExecutionConfiguration, ProtocolJsonValue, decode_common_selftest_rows,
};

use super::operation_failure::OperationFailure;
use super::selftest_fixture::{FixtureInventory, field, json, text};
use super::selftest_graph::GraphExecution;
use super::selftest_optimizer::OptimizerApplyExecution;

#[path = "selftest_execution/result.rs"]
mod result;
pub(super) use result::BoundSelftest;

#[cfg(test)]
#[path = "selftest_execution/when_applicable_rows_are_executed_tests.rs"]
mod when_applicable_rows_are_executed_tests;

/// These Rust values are actual observations, not a proposed outer identity JSON shape.
pub(super) enum Observation {
    ExactBytes {
        expected: Vec<u8>,
        observed: Vec<u8>,
    },
    Graph(GraphExecution),
    Optimizer(Vec<OptimizerApplyExecution>),
}

pub(super) struct ExecutedFixture {
    pub(super) declaration: ProtocolJsonValue,
    pub(super) observation: Observation,
    comparison_material: Option<super::selftest_assets::NumericalMaterial>,
}

pub(super) fn execute(
    device: &cubecl::Device,
    inventory: &FixtureInventory,
    execution: &ExecutionConfiguration,
) -> Result<Vec<ExecutedFixture>, OperationFailure> {
    let common = decode_common_selftest_rows(field(&inventory.document, "common_rows")?)
        .map_err(OperationFailure::io)?;
    let mut observations = Vec::new();
    for declaration in inventory.applicable_rows(execution)? {
        let input = json(inventory.bytes(text(field(&declaration, "input_sha256")?)?)?)?;
        let comparison_material = super::selftest_assets::load(inventory, &declaration, &input)?;
        let purpose = text(field(&declaration, "purpose")?)?;
        let observation = match purpose {
            "graph_case1a_forward_backward" => Observation::Graph(super::selftest_graph::execute(
                device, inventory, &input, execution,
            )?),
            "optimizer_apply_kat" => Observation::Optimizer(super::selftest_optimizer::execute(
                device, inventory, &input, execution,
            )?),
            _ => {
                let row = common
                    .iter()
                    .find(|row| row.fixture_id() == purpose)
                    .ok_or_else(|| {
                        OperationFailure::io("applicable selftest purpose is unregistered")
                    })?;
                Observation::ExactBytes {
                    expected: inventory.bytes(row.expected_sha256())?.to_vec(),
                    observed: super::selftest_common::execute_row(inventory, row)?,
                }
            }
        };
        observations.push(ExecutedFixture {
            declaration,
            observation,
            comparison_material,
        });
    }
    Ok(observations)
}

/// Retains one selected route's six rows with the authenticated complete declaration identity.
pub(super) fn execute_bound(
    device: &cubecl::Device,
    inventory: &FixtureInventory,
    execution: &ExecutionConfiguration,
) -> Result<BoundSelftest, OperationFailure> {
    let rows = execute(device, inventory, execution)?;
    result::bind(inventory, execution, rows)
}

/// Refuses incomplete observations and exact mismatches; this never issues a numerical verdict.
#[cfg(test)]
pub(super) fn require_complete_outputs(rows: &[ExecutedFixture]) -> Result<(), OperationFailure> {
    if rows.len() != 6 {
        return Err(OperationFailure::failed(
            "executed selftest row closure differs",
        ));
    }
    for row in rows {
        super::selftest_assets::require_observable_join(
            row.comparison_material.as_ref(),
            &row.observation,
        )?;
        let complete = match &row.observation {
            Observation::ExactBytes { expected, observed } => {
                !observed.is_empty() && observed == expected
            }
            Observation::Graph(graph) => !graph.forward.is_empty() && !graph.backward.is_empty(),
            Observation::Optimizer(applies) => complete_optimizer(applies),
        };
        if !complete {
            return Err(OperationFailure::failed(format!(
                "executed fixture {} outputs differ or are incomplete",
                text(field(&row.declaration, "fixture_id")?)?
            )));
        }
    }
    Ok(())
}

pub(super) fn complete_optimizer(applies: &[OptimizerApplyExecution]) -> bool {
    applies.len() == 8
        && applies.iter().enumerate().all(|(index, apply)| {
            let variant = if index < 4 {
                OptimizerVariant::AdamW32
            } else {
                OptimizerVariant::HybridBlockwiseAdamW8Bit
            };
            apply.variant == variant
                && apply.apply_number == (index % 4 + 1) as u64
                && !apply.members.iter().any(Vec::is_empty)
        })
}
