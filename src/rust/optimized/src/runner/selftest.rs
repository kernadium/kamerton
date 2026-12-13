//! Six selected retained observations; numerical rows remain explicit unqualified NoEvidence.

mod graph;
mod optimizer;
mod sources;

use super::publication::Product;
use kamerton_contracts::v1::{
    ArtifactContentObservation, EngineRequest, SelftestReportRow, compose_selftest_report,
};
use kamerton_host_runner::{
    operation_error::OperationFailure,
    selftest::{
        common,
        fixtures::{FixtureInventory, field, text},
        observations::NumericalSources,
    },
};

pub(super) fn prepare(request: &EngineRequest, digest: &str) -> Result<Product, OperationFailure> {
    prepare_bound(request, digest).map_err(OperationFailure::io)
}

fn prepare_bound(request: &EngineRequest, digest: &str) -> Result<Product, String> {
    let routes = crate::engine::offered_executions()
        .map_err(|error| error.to_string())?
        .map(|route| route.to_protocol_execution());
    let inventory = FixtureInventory::load("rust_optimized", &routes)?;
    let declarations = inventory.applicable_rows(request.requested_execution())?;
    let common = common::execute(&inventory, initialize)?;
    let mut observations = Vec::new();
    let mut evidence = Vec::new();
    for declaration in &declarations {
        let purpose = text(field(declaration, "purpose")?)?;
        match purpose {
            "graph_case1a_forward_backward" | "optimizer_apply_kat" => {
                let optimizer = purpose == "optimizer_apply_kat";
                let independent = NumericalSources::load(&inventory, declaration, optimizer)?;
                let missing = independent.unresolved_evidence(declaration, optimizer)?;
                let actual = if optimizer {
                    optimizer::execute(&inventory, declaration, request.requested_execution())?
                } else {
                    graph::execute(&inventory, declaration, request.requested_execution())?
                };
                let (outputs, _) = independent.bind(actual)?;
                observations.push(outputs);
                evidence.push(missing);
            }
            _ => {
                let row = common
                    .iter()
                    .find(|row| row.declaration.fixture_id() == purpose)
                    .ok_or("common actual operation absent")?;
                observations.push(vec![ArtifactContentObservation::new(
                    row.declaration
                        .output_identity(&row.expected)
                        .map_err(|error| error.to_string())?,
                    row.observed.clone(),
                )]);
                evidence.push(Vec::new());
            }
        }
    }
    let rows = declarations
        .iter()
        .zip(&observations)
        .zip(evidence)
        .map(
            |((declaration, outputs), numerical_evidence)| SelftestReportRow {
                declaration,
                outputs,
                numerical_evidence,
            },
        )
        .collect();
    let report = compose_selftest_report(
        request,
        digest,
        request.requested_execution(),
        inventory.roster(),
        rows,
    )?;
    Ok(Product::Inline {
        members: Vec::new(),
        report: Box::new(report),
    })
}

fn initialize(
    configuration: &kamerton_configuration::AdmittedConfiguration,
    seed: &kamerton_configuration::AuthenticatedInitializationInput,
) -> Result<Vec<u8>, String> {
    let parameters = crate::engine::Parameters::initialize(
        *configuration.model_configuration(),
        seed.parameter_seed(),
    )
    .map_err(|error| error.to_string())?;
    parameters
        .dump()
        .map(|dump| dump.into_parts().0)
        .map_err(|error| error.to_string())
}
