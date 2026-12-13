//! `reset-neurons` in the fresh-process training chain: each reset runs in its own executable
//! process on a state published by an earlier process, with the null workload a reset carries.

use std::error::Error;
use std::process::Output;

use super::process_fixture::request_with_execution;
use super::training_chain::{
    PROTOCOL, SOURCE, StatePaths, TrainingChain, WORKLOAD, declare, merge_sorted_inputs,
    state_output_declarations,
};

impl StatePaths {
    /// The next state reset `step` published.
    pub(crate) fn reset(step: usize) -> Self {
        let path = |role: &str| format!("outputs/reset-{step}-{role}.bin");
        Self {
            parameters: path("next_parameters"),
            optimizer_state: path("next_optimizer_state"),
            optimizer_state_tensorpack: path("next_optimizer_state_tensorpack"),
            neuron_reset_ledger: path("next_neuron_reset_ledger"),
        }
    }
}

/// The event and report paths of reset `step`.
pub(crate) fn reset_paths(step: usize) -> (String, String) {
    (
        format!("outputs/reset-{step}-neuron_reset_event.json"),
        format!("outputs/reset-{step}-report.json"),
    )
}

impl TrainingChain {
    /// Runs reset-neurons `step` from `state` on the canonical `selection` leaf text, with
    /// `extra` roles added or replacing the default path of a role.
    pub(crate) fn reset_leaf(
        &self,
        step: usize,
        state: &StatePaths,
        leaf: &str,
        extra: &[(&str, String)],
    ) -> Result<Output, Box<dyn Error>> {
        let selection = format!("reset-{step}-selection.json");
        self.directory.write(&selection, leaf.as_bytes())?;
        let mut inputs = vec![
            (
                "initialization_record",
                "outputs/initialization_record.bin".to_owned(),
            ),
            ("optimizer_state", state.optimizer_state.clone()),
            (
                "optimizer_state_tensorpack",
                state.optimizer_state_tensorpack.clone(),
            ),
            ("parameters", state.parameters.clone()),
            ("neuron_reset_ledger", state.neuron_reset_ledger.clone()),
            ("reset_selection", selection),
        ];
        merge_sorted_inputs(&mut inputs, extra);
        let after = StatePaths::reset(step);
        let (event, report) = reset_paths(step);
        let mut outputs = state_output_declarations(&after).to_vec();
        outputs.push(declare("neuron_reset_event", PROTOCOL, &event));
        let outputs = outputs.join(",");
        let request = request_with_execution(
            "reset-neurons",
            &self.training.replace(WORKLOAD, "null"),
            (&self.references(&inputs)?, &outputs, "outputs"),
            &self.execution,
        );
        Ok(self
            .directory
            .run_in("reset-neurons", &request, &report, &SOURCE)?)
    }

    /// Runs reset-neurons `step` from `state` on the selected `(block, intermediate)` pairs.
    pub(crate) fn reset(
        &self,
        step: usize,
        state: &StatePaths,
        selection: &[(u64, u64)],
        extra: &[(&str, String)],
    ) -> Result<Output, Box<dyn Error>> {
        self.reset_leaf(step, state, &selection_leaf(selection), extra)
    }
}

/// The canonical reset-selection leaf of `selection`.
pub(crate) fn selection_leaf(selection: &[(u64, u64)]) -> String {
    let coordinates = selection
        .iter()
        .map(|(block, index)| {
            format!(r#"{{"block_number":"{block}","intermediate_index":"{index}"}}"#)
        })
        .collect::<Vec<_>>()
        .join(",");
    format!(r#"{{"selected_coordinates":[{coordinates}]}}"#)
}
