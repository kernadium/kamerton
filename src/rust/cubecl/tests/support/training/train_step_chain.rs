//! The `train-step` request of the fresh-process training chain: the eight mandatory inputs of
//! one step, the seven mandatory outputs below `StatePaths::trained`, and optional roles on demand.

use std::error::Error;
use std::process::Output;

use super::process_fixture::request_with_execution;
use super::training_chain::{SOURCE, STATE, StatePaths, TENSORPACK, TrainingChain, declare};

impl TrainingChain {
    /// Runs train-step `step` from `state` with `frozen` and `extra` optional input roles.
    pub(crate) fn train_step(
        &self,
        step: usize,
        state: &StatePaths,
        frozen: &[u64],
        extra: &[(&str, String)],
    ) -> Result<Output, Box<dyn Error>> {
        let mut inputs = vec![
            ("freeze_selection", self.write_freeze(step, frozen)?),
            (
                "initialization_record",
                "outputs/initialization_record.bin".to_owned(),
            ),
            ("input", "input.bin".to_owned()),
            ("optimizer_state", state.optimizer_state.clone()),
            (
                "optimizer_state_tensorpack",
                state.optimizer_state_tensorpack.clone(),
            ),
            ("parameters", state.parameters.clone()),
            ("neuron_reset_ledger", state.neuron_reset_ledger.clone()),
            ("target", "target.bin".to_owned()),
        ];
        inputs.extend(extra.iter().cloned());
        inputs.sort_by_key(|(role, _)| *role);
        let trained = StatePaths::trained(step);
        let path = |role: &str| format!("outputs/train-{step}-{role}.bin");
        let mut outputs = vec![
            declare("backward_output", TENSORPACK, &path("backward_output")),
            declare("gradient_snapshot", TENSORPACK, &path("gradient_snapshot")),
            declare("next_optimizer_state", STATE, &trained.optimizer_state),
            declare(
                "next_optimizer_state_tensorpack",
                TENSORPACK,
                &trained.optimizer_state_tensorpack,
            ),
            declare("next_parameters", TENSORPACK, &trained.parameters),
            declare(
                "next_neuron_reset_ledger",
                STATE,
                &trained.neuron_reset_ledger,
            ),
            declare("output", TENSORPACK, &path("output")),
        ];
        if extra
            .iter()
            .any(|(role, _)| *role == "diagnostic_capture_selection")
        {
            outputs.push(declare(
                "diagnostic_capture",
                TENSORPACK,
                &path("diagnostic_capture"),
            ));
        }
        let request = request_with_execution(
            "train-step",
            &self.training,
            (&self.references(&inputs)?, &outputs.join(","), "outputs"),
            &self.execution,
        );
        let report = format!("outputs/train-{step}-report.json");
        Ok(self
            .directory
            .run_in("train-step", &request, &report, &SOURCE)?)
    }
}
