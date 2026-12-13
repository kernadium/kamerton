//! The `train` request of the fresh-process training chain: the six shared roles, one
//! `step_NNNNNNNN_input`/`_target` pair per step, and the four final-state outputs below
//! `StatePaths::sequence`.

use std::error::Error;
use std::process::Output;

use kamerton_cryptography::sha256_hex;
use kamerton_tensorpack::{TensorPackResourceBudget, decode_tensorpack};

use super::process_fixture::request_with_execution;
use super::training_chain::{SOURCE, STATE, StatePaths, TENSORPACK, TrainingChain, declare};

impl StatePaths {
    /// The final state train `label` published.
    pub(crate) fn sequence(label: usize) -> Self {
        let path = |role: &str| format!("outputs/sequence-{label}-{role}.bin");
        Self {
            parameters: path("next_parameters"),
            optimizer_state: path("next_optimizer_state"),
            optimizer_state_tensorpack: path("next_optimizer_state_tensorpack"),
            neuron_reset_ledger: path("next_neuron_reset_ledger"),
        }
    }
}

/// The report path of train `label`.
pub(crate) fn sequence_report(label: usize) -> String {
    format!("outputs/sequence-{label}-report.json")
}

impl TrainingChain {
    /// Runs train `label` from `state` with `steps` batches of the chain's input and target, the
    /// `frozen` cohorts written as freeze leaf `label`, and `extra` roles added.
    pub(crate) fn train(
        &self,
        label: usize,
        state: &StatePaths,
        (steps, frozen): (usize, &[u64]),
        extra: &[(&str, String)],
    ) -> Result<Output, Box<dyn Error>> {
        let batches = vec![("input.bin", "target.bin"); steps];
        self.train_batches(label, state, (&batches, frozen), extra)
    }

    /// Runs train `label` like [`Self::train`] with one `(input, target)` path pair per step.
    pub(crate) fn train_batches(
        &self,
        label: usize,
        state: &StatePaths,
        (batches, frozen): (&[(&str, &str)], &[u64]),
        extra: &[(&str, String)],
    ) -> Result<Output, Box<dyn Error>> {
        let request = self.prepare_train_batches(label, state, (batches, frozen), extra)?;
        Ok(self
            .directory
            .run_in("train", &request, &sequence_report(label), &SOURCE)?)
    }

    /// Prepares the same request and freeze fixture, without launching a training process.
    pub(crate) fn prepare_train_batches(
        &self,
        label: usize,
        state: &StatePaths,
        (batches, frozen): (&[(&str, &str)], &[u64]),
        extra: &[(&str, String)],
    ) -> Result<String, Box<dyn Error>> {
        let roles = batches
            .iter()
            .enumerate()
            .flat_map(|(step, (input, target))| {
                [
                    (format!("step_{step:08}_input"), (*input).to_owned()),
                    (format!("step_{step:08}_target"), (*target).to_owned()),
                ]
            })
            .collect::<Vec<_>>();
        let mut inputs = vec![
            ("freeze_selection", self.write_freeze(label, frozen)?),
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
        ];
        inputs.extend(
            roles
                .iter()
                .map(|(role, path)| (role.as_str(), path.clone())),
        );
        inputs.extend(extra.iter().cloned());
        inputs.sort_by_key(|(role, _)| *role);
        let after = StatePaths::sequence(label);
        let outputs = [
            declare("next_optimizer_state", STATE, &after.optimizer_state),
            declare(
                "next_optimizer_state_tensorpack",
                TENSORPACK,
                &after.optimizer_state_tensorpack,
            ),
            declare("next_parameters", TENSORPACK, &after.parameters),
            declare(
                "next_neuron_reset_ledger",
                STATE,
                &after.neuron_reset_ledger,
            ),
        ]
        .join(",");
        Ok(request_with_execution(
            "train",
            &self.training,
            (&self.references(&inputs)?, &outputs, "outputs"),
            &self.execution,
        ))
    }

    /// Returns the bits of the scalar FP32 `loss` record of one backward output TensorPack.
    pub(crate) fn loss_bits(&self, path: &str) -> Result<u32, Box<dyn Error>> {
        let bytes = self.read(path)?;
        let budget = TensorPackResourceBudget::new(1 << 20, 64, 1 << 20);
        let records = decode_tensorpack(&bytes, &sha256_hex(&bytes), budget)?;
        let record = records
            .iter()
            .find(|record| record.name().as_str() == "loss")
            .ok_or("loss record is absent")?;
        let word: [u8; 4] = record.payload().try_into()?;
        Ok(u32::from_le_bytes(word))
    }
}

/// Returns the bits of each `train_steps` record's loss, read back as FP32, in record order.
pub(crate) fn reported_loss_bits(report: &str) -> Result<Vec<u32>, Box<dyn Error>> {
    let start = report
        .find("\"train_steps\":[")
        .ok_or("train_steps is absent")?;
    let records = &report[start..];
    let mut bits = Vec::new();
    for piece in records.split("\"loss\":").skip(1) {
        let lexeme = piece
            .split([',', '}'])
            .next()
            .ok_or("loss lexeme is absent")?;
        let (wide, narrow) = (lexeme.parse::<f64>()?, lexeme.parse::<f32>()?);
        if f64::from(narrow).to_bits() != wide.to_bits() {
            return Err("reported loss is not an exactly widened FP32 value".into());
        }
        bits.push(narrow.to_bits());
    }
    Ok(bits)
}
