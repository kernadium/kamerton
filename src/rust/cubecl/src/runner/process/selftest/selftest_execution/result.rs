//! Private result binding over actual returned bytes; no public codec or TOL-001 numerical PASS.

use kamerton_contracts::v1::{
    ArtifactContentIdentity, ArtifactContentObservation, CommonSelftestFixture,
    ExecutionConfiguration, ProtocolJsonValue, decode_common_selftest_rows,
};
use kamerton_cryptography::sha256_hex;
use kamerton_tensorpack::encode_tensorpack;

use super::super::selftest_assets;
use super::{ExecutedFixture, FixtureInventory, Observation, OperationFailure, field, text};

#[cfg(test)]
#[path = "result/when_selected_results_are_bound_tests.rs"]
mod when_selected_results_are_bound_tests;

pub(in crate::runner::process) struct BoundSelftest {
    roster_sha256: String,
    execution: ExecutionConfiguration,
    rows: Vec<FixtureResult>,
}

struct FixtureResult {
    declaration: ProtocolJsonValue,
    outputs: Vec<ArtifactContentObservation>,
    tolerance_identities: Vec<ArtifactContentIdentity>,
    disposition: Disposition,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Disposition {
    Passed,
    Failed,
    NoEvidence,
}

pub(super) fn bind(
    inventory: &FixtureInventory,
    execution: &ExecutionConfiguration,
    rows: Vec<ExecutedFixture>,
) -> Result<BoundSelftest, OperationFailure> {
    let declarations = inventory.applicable_rows(execution)?;
    if rows.len() != declarations.len()
        || rows
            .iter()
            .zip(&declarations)
            .any(|(row, declaration)| row.declaration != *declaration)
    {
        return Err(OperationFailure::failed(
            "selected selftest declaration closure differs",
        ));
    }
    let common = decode_common_selftest_rows(field(&inventory.document, "common_rows")?)
        .map_err(OperationFailure::io)?;
    let result = BoundSelftest {
        roster_sha256: super::super::declared_selftest::digest().map_err(OperationFailure::io)?,
        execution: execution.clone(),
        rows: rows
            .into_iter()
            .map(|row| bind_row(row, &common))
            .collect::<Result<_, _>>()?,
    };
    result.require_bound(inventory, execution)?;
    Ok(result)
}

impl BoundSelftest {
    pub(in crate::runner::process) fn report(
        &self,
        request: &kamerton_contracts::v1::EngineRequest,
        request_sha256: &str,
        provider: &mut kamerton_contracts::v1::SelftestNumericalProvider<'_>,
    ) -> Result<kamerton_contracts::v1::EngineReport, OperationFailure> {
        use kamerton_host_runner::selftest::report::{
            SelftestBoundRow, compose_bound_selftest_report,
        };
        let rows = self
            .rows
            .iter()
            .map(|row| SelftestBoundRow {
                declaration: &row.declaration,
                outputs: &row.outputs,
                tolerances: &row.tolerance_identities,
                is_numerical: row.disposition == Disposition::NoEvidence,
            })
            .collect::<Vec<_>>();
        let roster = super::super::declared_selftest::roster().map_err(OperationFailure::io)?;
        compose_bound_selftest_report(
            request,
            request_sha256,
            &self.execution,
            &roster,
            &rows,
            provider,
        )
        .map_err(OperationFailure::io)
    }

    pub(super) fn require_bound(
        &self,
        inventory: &FixtureInventory,
        execution: &ExecutionConfiguration,
    ) -> Result<(), OperationFailure> {
        let declarations = inventory.applicable_rows(execution)?;
        if self.execution != *execution
            || self.roster_sha256
                != super::super::declared_selftest::digest().map_err(OperationFailure::io)?
            || self.rows.len() != declarations.len()
        {
            return Err(OperationFailure::failed(
                "bound selftest route or roster differs",
            ));
        }
        for (row, declaration) in self.rows.iter().zip(declarations) {
            row.require_bound(&declaration)?;
        }
        Ok(())
    }
}

impl FixtureResult {
    fn require_bound(&self, declaration: &ProtocolJsonValue) -> Result<(), OperationFailure> {
        let exact = text(field(field(declaration, "comparison")?, "kind")?)? == "exact_bytes";
        if self.declaration != *declaration
            || self.outputs.is_empty()
            || !self.valid_disposition(exact)
        {
            return Err(OperationFailure::failed("bound selftest row differs"));
        }
        for output in &self.outputs {
            if output.bytes().is_empty() {
                return Err(OperationFailure::failed(
                    "bound selftest observed bytes absent",
                ));
            }
        }
        Ok(())
    }

    fn valid_disposition(&self, exact: bool) -> bool {
        if !exact {
            return !self.tolerance_identities.is_empty()
                && self.disposition == Disposition::NoEvidence;
        }
        self.tolerance_identities.is_empty()
            && self.outputs.len() == 1
            && self.disposition
                == if self.outputs[0].is_exact() {
                    Disposition::Passed
                } else {
                    Disposition::Failed
                }
    }
}

fn bind_row(
    row: ExecutedFixture,
    common: &[CommonSelftestFixture],
) -> Result<FixtureResult, OperationFailure> {
    selftest_assets::require_observable_join(row.comparison_material.as_ref(), &row.observation)?;
    let (outputs, tolerance_identities, disposition) = match row.observation {
        Observation::ExactBytes { expected, observed } => {
            if sha256_hex(&expected)
                != text(field(
                    field(&row.declaration, "comparison")?,
                    "expected_sha256",
                )?)?
            {
                return Err(OperationFailure::io("exact selftest expected bytes differ"));
            }
            let purpose = text(field(&row.declaration, "purpose")?)?;
            let common = common
                .iter()
                .find(|row| row.fixture_id() == purpose)
                .ok_or_else(|| OperationFailure::io("common output purpose differs"))?;
            let identity = common
                .output_identity(&expected)
                .map_err(OperationFailure::io)?;
            let output = ArtifactContentObservation::new(identity, observed);
            let disposition = if output.is_exact() {
                Disposition::Passed
            } else {
                Disposition::Failed
            };
            (vec![output], Vec::new(), disposition)
        }
        observation => bind_numerical(row.comparison_material, observation)?,
    };
    Ok(FixtureResult {
        declaration: row.declaration,
        outputs,
        tolerance_identities,
        disposition,
    })
}

fn bind_numerical(
    material: Option<selftest_assets::NumericalMaterial>,
    observation: Observation,
) -> Result<
    (
        Vec<ArtifactContentObservation>,
        Vec<ArtifactContentIdentity>,
        Disposition,
    ),
    OperationFailure,
> {
    let material = material.ok_or_else(|| OperationFailure::io("numerical material absent"))?;
    if let Observation::Optimizer(applies) = &observation
        && !super::complete_optimizer(applies)
    {
        return Err(OperationFailure::failed(
            "optimizer observation order or extent differs",
        ));
    }
    let (expected, observed) = match observation {
        Observation::Graph(graph) => (
            material.expected.iter().collect::<Vec<_>>(),
            [graph.forward, graph.backward]
                .into_iter()
                .map(|records| encode_tensorpack(records).map_err(OperationFailure::io))
                .collect::<Result<Vec<_>, _>>()?,
        ),
        Observation::Optimizer(applies) => (
            material
                .expected
                .iter()
                .enumerate()
                .filter_map(|(index, artifact)| matches!(index % 4, 0 | 2).then_some(artifact))
                .collect(),
            applies
                .into_iter()
                .flat_map(|apply| {
                    apply
                        .members
                        .into_iter()
                        .enumerate()
                        .filter_map(|(index, bytes)| matches!(index, 0 | 2).then_some(bytes))
                })
                .collect(),
        ),
        Observation::ExactBytes { .. } => {
            return Err(OperationFailure::io("numerical observation kind differs"));
        }
    };
    if expected.is_empty() || expected.len() != observed.len() {
        return Err(OperationFailure::failed("numerical output closure differs"));
    }
    let outputs = expected
        .into_iter()
        .zip(observed)
        .map(|(expected, bytes)| {
            ArtifactContentObservation::new(
                ArtifactContentIdentity::of(expected.reference()),
                bytes,
            )
        })
        .collect();
    let tolerances = material
        .tolerances
        .iter()
        .map(|artifact| ArtifactContentIdentity::of(artifact.reference()))
        .collect();
    // TOL-001 material is authenticated but unqualified: structural completeness is not accuracy.
    Ok((outputs, tolerances, Disposition::NoEvidence))
}
