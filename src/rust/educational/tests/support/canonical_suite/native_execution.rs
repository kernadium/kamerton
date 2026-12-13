//! Native `rust_educational` graph and optimizer phase runners feeding the ONE canonical judge.

mod graph_phase;
mod optimizer_phase;

use kamerton_educational::configuration::AdmittedConfiguration;

use crate::stored_answer_suite::GoldenCaseManifest;

pub(crate) use graph_phase::{
    evaluate_scenario_graph, execute_native_graph_phase, verified_graph_baseline,
};
pub(crate) use optimizer_phase::{
    evaluate_scenario_optimizer, execute_native_optimizer_phase, verified_optimizer_baseline,
};

pub(super) fn admit_bf16_configuration(
    context: &GoldenCaseManifest,
) -> Result<AdmittedConfiguration, String> {
    context.admit_bf16_configuration(|source| Ok(source.clone()))
}
