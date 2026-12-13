//! rust_educational-owned selected execution; shared identities/report code perform no numerical operations.

use super::selftest_case;
use super::selftest_fixture::{FixtureInventory, field, text};
use super::selftest_graph::GraphObservation;
use super::selftest_optimizer::OptimizerObservation;
use kamerton_contracts::v1::{
    ArtifactContentIdentity, ArtifactContentObservation, EngineReport, EngineRequest,
    ExecutionConfiguration, ProtocolJsonValue, SelftestNumericalProvider,
};
use kamerton_cryptography::sha256_hex;
use kamerton_host_runner::selftest::{
    observations::NumericalSources,
    report::{SelftestBoundRow, compose_bound_selftest_report, verify_row_closure},
};

#[cfg(test)]
mod when_selected_results_are_retained_tests;

pub(in crate::runner) struct BoundSelftest {
    execution: ExecutionConfiguration,
    roster_sha256: String,
    rows: Vec<BoundRow>,
    graph: GraphObservation,
    optimizer: Vec<OptimizerObservation>,
}

struct BoundRow {
    declaration: ProtocolJsonValue,
    outputs: Vec<ArtifactContentObservation>,
    tolerances: Vec<ArtifactContentIdentity>,
}

/// Reports only the unresolved prerequisite of the shipped rust_educational route, never a numerical verdict.
pub(in crate::runner) fn unresolved_numerical(
    declaration: &ProtocolJsonValue,
    outputs: &[ArtifactContentObservation],
    tolerances: &[ArtifactContentIdentity],
) -> Result<Vec<ProtocolJsonValue>, String> {
    let inventory = FixtureInventory::load()?;
    let optimizer = match text(field(declaration, "purpose")?)? {
        "graph_case1a_forward_backward" => false,
        "optimizer_apply_kat" => true,
        _ => return Err("rust_educational unresolved evidence requires a numerical row".into()),
    };
    let sources = NumericalSources::load(&inventory, declaration, optimizer)?;
    if outputs.len() != sources.expected.len() || tolerances.len() != sources.tolerances.len() {
        return Err(
            "rust_educational unresolved evidence output or tolerance closure differs".into(),
        );
    }
    for (output, expected) in outputs.iter().zip(&sources.expected) {
        if *output.expected() != ArtifactContentIdentity::of(&expected.reference) {
            return Err(
                "rust_educational unresolved evidence expected output identity differs".into(),
            );
        }
        selftest_case::require_inventory(&expected.bytes, output.bytes())?;
    }
    validate_tolerance(declaration, optimizer)?;
    // rust_educational has no reviewed elementary-route/catalog binding. In particular, the canonical
    // strict-math catalog entry does not describe rust_educational's native operations. The empty binding
    // state is an admission fact, not a callback, a fitted bound or a reason selected per row.
    sources
        .tolerances
        .iter()
        .zip(tolerances)
        .map(|(asset, identity)| {
            if ArtifactContentIdentity::of(&asset.reference) != *identity {
                return Err(
                    "rust_educational unresolved evidence tolerance identity differs".into(),
                );
            }
            selftest_case::unresolved_envelopes(asset)
        })
        .collect()
}

fn validate_tolerance(declaration: &ProtocolJsonValue, optimizer: bool) -> Result<(), String> {
    kamerton_contracts::v1::validate_selftest_row_tolerance(declaration, optimizer)
        .map_err(|error| format!("rust_educational {error}"))
}

pub(in crate::runner) fn execute(
    inventory: &FixtureInventory,
    execution: &ExecutionConfiguration,
) -> Result<BoundSelftest, String> {
    let declarations = inventory.applicable_rows(execution)?;
    let common = super::selftest_common::execute(inventory)?;
    let mut rows = Vec::new();
    let mut graph = None;
    let mut optimizer = None;
    for declaration in declarations {
        let purpose = text(field(&declaration, "purpose")?)?;
        let (outputs, tolerances) = match purpose {
            "graph_case1a_forward_backward" => {
                let sources = NumericalSources::load(inventory, &declaration, false)?;
                let observation = super::selftest_graph::run(inventory, &declaration)?;
                let outputs = sources.bind(vec![
                    observation.forward.clone(),
                    observation.backward.clone(),
                ])?;
                graph = Some(observation);
                outputs
            }
            "optimizer_apply_kat" => {
                let sources = NumericalSources::load(inventory, &declaration, true)?;
                let observations = super::selftest_optimizer::execute_row(inventory, &declaration)?;
                let bytes = observations
                    .iter()
                    .flat_map(|row| [row.members[0].clone(), row.members[2].clone()])
                    .collect();
                let outputs = sources.bind(bytes)?;
                optimizer = Some(observations);
                outputs
            }
            _ => {
                let observation = common
                    .iter()
                    .find(|row| row.declaration.fixture_id() == purpose)
                    .ok_or("rust_educational common purpose differs")?;
                let expected = observation
                    .declaration
                    .output_identity(&observation.expected)
                    .map_err(|e| e.to_string())?;
                (
                    vec![ArtifactContentObservation::new(
                        expected,
                        observation.observed.clone(),
                    )],
                    Vec::new(),
                )
            }
        };
        rows.push(BoundRow {
            declaration,
            outputs,
            tolerances,
        });
    }
    let roster =
        super::declared_selftest::expand(&inventory.document).map_err(|e| e.to_string())?;
    let result = BoundSelftest {
        execution: execution.clone(),
        roster_sha256: sha256_hex(&roster),
        rows,
        graph: graph.ok_or("rust_educational graph observation absent")?,
        optimizer: optimizer.ok_or("rust_educational optimizer observations absent")?,
    };
    result.require_bound(inventory)?;
    Ok(result)
}

impl BoundSelftest {
    pub(in crate::runner) fn report(
        &self,
        request: &EngineRequest,
        request_sha256: &str,
        provider: &mut SelftestNumericalProvider<'_>,
    ) -> Result<EngineReport, String> {
        let rows = self
            .rows
            .iter()
            .map(|row| SelftestBoundRow {
                declaration: &row.declaration,
                outputs: &row.outputs,
                tolerances: &row.tolerances,
                is_numerical: !row.tolerances.is_empty(),
            })
            .collect::<Vec<_>>();
        let inventory = FixtureInventory::load()?;
        self.require_bound(&inventory)?;
        let roster =
            super::declared_selftest::expand(&inventory.document).map_err(|e| e.to_string())?;
        compose_bound_selftest_report(
            request,
            request_sha256,
            &self.execution,
            &roster,
            &rows,
            provider,
        )
    }

    fn require_bound(&self, inventory: &FixtureInventory) -> Result<(), String> {
        let declarations = inventory.applicable_rows(&self.execution)?;
        let roster =
            super::declared_selftest::expand(&inventory.document).map_err(|e| e.to_string())?;
        if self.roster_sha256 != sha256_hex(&roster)
            || self.rows.len() != declarations.len()
            || self.graph.mode != self.execution.compute_dtype()
        {
            return Err("rust_educational selected result route or roster differs".into());
        }
        super::selftest_optimizer::require_selected(
            &self.optimizer,
            self.execution.compute_dtype(),
        )?;
        for (row, declaration) in self.rows.iter().zip(declarations) {
            row.require_bound(&declaration)?;
        }
        Ok(())
    }
}

impl BoundRow {
    fn require_bound(&self, declaration: &ProtocolJsonValue) -> Result<(), String> {
        verify_row_closure(
            &self.declaration,
            declaration,
            &self.outputs,
            &self.tolerances,
        )
        .map(|_| ())
        .map_err(|_| "rust_educational bound output closure differs".into())
    }
}
