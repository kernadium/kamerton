//! Native Burn orchestration only; existing leaves own every numerical operation and capture.

use super::super::selftest_case::{RetainedArtifact, load_artifact};
use super::super::selftest_graph::GraphObservation;
use super::super::selftest_optimizer::OptimizerObservation;
use super::{CommonResult, FixtureInventory, array, field, json, text};
use kamerton_contracts::v1::{
    ArtifactContentIdentity, ArtifactContentObservation, ProtocolJsonValue,
};
use kamerton_cryptography::sha256_hex;

pub(in crate::process) struct NativeSelftest {
    roster_sha256: String,
    execution: kamerton_contracts::v1::ExecutionConfiguration,
    rows: Vec<RowResult>,
    graph: GraphObservation,
    optimizer: Vec<OptimizerObservation>,
}

struct RowResult {
    declaration: ProtocolJsonValue,
    outputs: Vec<ArtifactContentObservation>,
    tolerances: Vec<ArtifactContentIdentity>,
    // Some(actual equality) for exact rows; None is numerical NoEvidence, never a false PASS.
    exact_match: Option<bool>,
}

struct Sources {
    graph: Vec<RetainedArtifact>,
    optimizer: Vec<RetainedArtifact>,
    graph_tolerances: Vec<RetainedArtifact>,
    optimizer_tolerances: Vec<RetainedArtifact>,
}

pub(in crate::process) fn execute_native(
    inventory: &FixtureInventory,
    common: Vec<CommonResult>,
) -> Result<NativeSelftest, super::super::parameter_authority::Failure> {
    // All expected packs and tolerance bytes authenticate before device construction.
    super::super::selftest_graph::admit_sources(inventory).map_err(|message| (4, message))?;
    super::super::selftest_optimizer::admit_sources(inventory).map_err(|message| (4, message))?;
    let sources = Sources::load(inventory).map_err(|message| (4, message))?;
    super::super::ordinary_capability::require_backend(
        inventory.execution.backend_id(),
        inventory.execution.compute_dtype() == "fp32",
    )?;
    let graph = super::super::selftest_graph::execute(inventory)
        .map_err(super::SelftestExecutionError::failure)?;
    let optimizer = super::super::selftest_optimizer::execute(inventory)
        .map_err(super::SelftestExecutionError::failure)?;
    bind(inventory, common, graph, optimizer, sources).map_err(|message| (4, message))
}

fn bind(
    inventory: &FixtureInventory,
    common: Vec<CommonResult>,
    graph: GraphObservation,
    optimizer: Vec<OptimizerObservation>,
    sources: Sources,
) -> Result<NativeSelftest, String> {
    let mut rows = common
        .into_iter()
        .map(|row| RowResult {
            declaration: row.declaration,
            exact_match: Some(row.output.is_exact()),
            outputs: vec![row.output],
            tolerances: Vec::new(),
        })
        .collect::<Vec<_>>();
    rows.push(RowResult {
        declaration: inventory.route_row("graph_case1a_forward_backward")?,
        outputs: bind_outputs(
            sources.graph,
            vec![graph.forward.clone(), graph.backward.clone()],
        )?,
        tolerances: sources
            .graph_tolerances
            .iter()
            .map(|asset| ArtifactContentIdentity::of(&asset.reference))
            .collect(),
        exact_match: None,
    });
    let observed = optimizer
        .iter()
        .flat_map(|apply| [apply.members[0].clone(), apply.members[2].clone()])
        .collect();
    rows.push(RowResult {
        declaration: inventory.route_row("optimizer_apply_kat")?,
        outputs: bind_outputs(sources.optimizer, observed)?,
        tolerances: sources
            .optimizer_tolerances
            .iter()
            .map(|asset| ArtifactContentIdentity::of(&asset.reference))
            .collect(),
        exact_match: None,
    });
    rows.sort_by_key(|row| fixture_id(&row.declaration));
    let result = NativeSelftest {
        roster_sha256: sha256_hex(&super::super::declared_selftest::build_owned_roster()?),
        execution: inventory.execution.clone(),
        rows,
        graph,
        optimizer,
    };
    result.require_complete(inventory)?;
    Ok(result)
}

impl NativeSelftest {
    /// Emits only authenticated missing-binding facts, never an arithmetic or accuracy verdict.
    pub(in crate::process) fn unresolved_numerical(
        &self,
        inventory: &FixtureInventory,
        declaration: &ProtocolJsonValue,
        outputs: &[ArtifactContentObservation],
        tolerances: &[ArtifactContentIdentity],
    ) -> Result<Vec<ProtocolJsonValue>, String> {
        self.require_complete(inventory)?;
        unresolved_numerical(inventory, declaration, outputs, tolerances)
    }

    pub(in crate::process) fn report(
        &self,
        request: &kamerton_contracts::v1::EngineRequest,
        request_sha256: &str,
        provider: &mut kamerton_contracts::v1::SelftestNumericalProvider<'_>,
    ) -> Result<kamerton_contracts::v1::EngineReport, String> {
        use kamerton_host_runner::selftest::report::{
            SelftestBoundRow, compose_bound_selftest_report,
        };
        let rows = self
            .rows
            .iter()
            .map(|row| SelftestBoundRow {
                declaration: &row.declaration,
                outputs: &row.outputs,
                tolerances: &row.tolerances,
                is_numerical: row.exact_match.is_none(),
            })
            .collect::<Vec<_>>();
        let roster = super::super::declared_selftest::build_owned_roster()?;
        compose_bound_selftest_report(
            request,
            request_sha256,
            &self.execution,
            &roster,
            &rows,
            provider,
        )
    }

    pub(in crate::process) fn require_complete(
        &self,
        inventory: &FixtureInventory,
    ) -> Result<(), String> {
        let roster = super::super::declared_selftest::build_owned_roster()?;
        let declarations = json(&super::super::declared_selftest::selected_roster(
            &self.execution,
        )?)?;
        if self.roster_sha256 != sha256_hex(&roster)
            || self.rows.len() != 6
            || self.execution != inventory.execution
        {
            return Err("Burn full result roster differs".into());
        }
        super::super::selftest_graph::require_complete(
            inventory,
            &super::super::selftest_graph::manifest(inventory)?,
            &self.graph,
        )?;
        super::super::selftest_optimizer::require_complete(&self.optimizer)?;
        for (row, declaration) in self.rows.iter().zip(array(&declarations)?) {
            row.require_complete(declaration)?;
        }
        Ok(())
    }
}

impl RowResult {
    fn require_complete(&self, declaration: &ProtocolJsonValue) -> Result<(), String> {
        let (_, tolerances) = kamerton_host_runner::selftest::report::verify_row_closure(
            &self.declaration,
            declaration,
            &self.outputs,
            &self.tolerances,
        )?;
        // Numerical rows remain NoEvidence even when a pack happens to match retained bytes.
        if self.exact_match != (tolerances == 0).then(|| self.outputs[0].is_exact()) {
            return Err("Burn result evidence disposition differs".into());
        }
        Ok(())
    }
}

impl Sources {
    fn load(inventory: &FixtureInventory) -> Result<Self, String> {
        let manifest = super::super::selftest_graph::manifest(inventory)?;
        let mut sources = Self {
            graph: Vec::new(),
            optimizer: Vec::new(),
            graph_tolerances: Vec::new(),
            optimizer_tolerances: Vec::new(),
        };
        for phase in ["forward", "backward"] {
            sources.graph.push(load_artifact(
                inventory,
                &manifest,
                &format!("phase01_expected_{phase}"),
            )?);
            sources.graph_tolerances.push(load_artifact(
                inventory,
                &manifest,
                &format!("phase01_{phase}_tolerance"),
            )?);
        }
        let row = inventory.route_row("optimizer_apply_kat")?;
        let input = json(inventory.bytes(text(field(&row, "input_sha256")?)?)?)?;
        for reference in array(field(&input, "source_case_manifests")?)? {
            let manifest = json(inventory.reference_bytes(reference)?)?;
            for index in 1..=4 {
                for role in ["parameters", "optimizer_state_tensorpack"] {
                    sources.optimizer.push(load_artifact(
                        inventory,
                        &manifest,
                        &format!("apply{index:02}_next_{role}"),
                    )?);
                }
                sources.optimizer_tolerances.push(load_artifact(
                    inventory,
                    &manifest,
                    &format!("apply{index:02}_optimizer_tolerance"),
                )?);
            }
        }
        Ok(sources)
    }
}

fn unresolved_numerical(
    inventory: &FixtureInventory,
    declaration: &ProtocolJsonValue,
    outputs: &[ArtifactContentObservation],
    tolerances: &[ArtifactContentIdentity],
) -> Result<Vec<ProtocolJsonValue>, String> {
    let purpose = text(field(declaration, "purpose")?)?;
    let optimizer = purpose == "optimizer_apply_kat";
    if purpose != "graph_case1a_forward_backward" && !optimizer {
        return Err("Burn unresolved evidence requires a numerical row".into());
    }
    if inventory.route_row(purpose)? != *declaration {
        return Err("Burn unresolved evidence selected declaration differs".into());
    }
    let sources = Sources::load(inventory)?;
    let (expected, assets) = if optimizer {
        (sources.optimizer, sources.optimizer_tolerances)
    } else {
        (sources.graph, sources.graph_tolerances)
    };
    if outputs.len() != expected.len() || tolerances.len() != assets.len() {
        return Err("Burn unresolved evidence output or tolerance closure differs".into());
    }
    for (output, expected) in outputs.iter().zip(expected) {
        if *output.expected() != ArtifactContentIdentity::of(&expected.reference) {
            return Err("Burn unresolved evidence expected output identity differs".into());
        }
        super::super::selftest_case::require_inventory(&expected.bytes, output.bytes())?;
    }
    kamerton_contracts::v1::validate_selftest_row_tolerance(declaration, optimizer)
        .map_err(|error| error.to_string())?;
    // Admission fact: no Burn CPU or HIP elementary route is bound to the retained elementary catalog.
    // A canonical-strict-math binding describes canonical, not this native producer.
    assets
        .iter()
        .zip(tolerances)
        .map(|(asset, identity)| {
            if ArtifactContentIdentity::of(&asset.reference) != *identity {
                return Err("Burn unresolved evidence tolerance identity differs".into());
            }
            kamerton_contracts::v1::unresolved_selftest_envelopes(&asset.bytes, &asset.reference)
        })
        .collect()
}

fn bind_outputs(
    expected: Vec<RetainedArtifact>,
    observed: Vec<Vec<u8>>,
) -> Result<Vec<ArtifactContentObservation>, String> {
    if expected.is_empty() || expected.len() != observed.len() {
        return Err("Burn numerical output closure differs".into());
    }
    expected
        .into_iter()
        .zip(observed)
        .map(|(expected, observed)| {
            super::super::selftest_case::require_inventory(&expected.bytes, &observed)?;
            Ok(ArtifactContentObservation::new(
                ArtifactContentIdentity::of(&expected.reference),
                observed,
            ))
        })
        .collect()
}

fn fixture_id(declaration: &ProtocolJsonValue) -> String {
    field(declaration, "fixture_id")
        .and_then(text)
        .unwrap_or_default()
        .into()
}

#[cfg(test)]
#[path = "native/when_native_results_are_bound_tests.rs"]
mod when_native_results_are_bound_tests;
