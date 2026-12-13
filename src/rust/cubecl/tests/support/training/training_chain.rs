//! A fresh-process training chain: init, then backward and apply-optimizer, each in its own
//! executable process, every artifact passed between them by bytes on disk.

use std::error::Error;
use std::process::Output;

use kamerton_contracts::v1::ElementDataType;
use kamerton_cryptography::sha256_hex;
use kamerton_tensorpack::{TensorName, TensorRecord, encode_tensorpack};

use super::graph_fixture::{SOURCE_COMMIT, SOURCE_TREE};
use super::process_fixture::{
    ProcessDirectory, REQUESTED_EXECUTION, configuration, init_outputs, input_reference,
    output_declaration, request_with_execution, seed_input,
};

/// The orchestrator-supplied source identity every producer binds.
pub(super) const SOURCE: [(&str, &str); 2] = [
    ("KAMERTON_SOURCE_COMMIT", SOURCE_COMMIT),
    ("KAMERTON_SOURCE_TREE", SOURCE_TREE),
];

pub(super) const WORKLOAD: &str = r#"{"batch_size":1,"loss_identity":"mean_squared_error"}"#;
pub(super) const TENSORPACK: (&str, &str) = (
    "kamerton:tensorpack:1.0",
    "application/vnd.kamerton.tensorpack.v1",
);
pub(super) const STATE: (&str, &str) = ("kamerton:optimizer_state:1.0", "application/json");
pub(super) const PROTOCOL: (&str, &str) = ("kamerton:engine_protocol:1.0", "application/json");
const RECORD: (&str, &str) = ("kamerton:initialization:1.0", "application/json");
/// Update cohorts of the fixture model: 2*2 + 2*(2+3) + 2.
pub(crate) const COHORT_COUNT: u64 = 16;

/// Merges `extra` role paths into `inputs`, replacing existing roles and sorting by role name.
pub(super) fn merge_sorted_inputs<'role>(
    inputs: &mut Vec<(&'role str, String)>,
    extra: &[(&'role str, String)],
) {
    for (role, path) in extra {
        match inputs.iter_mut().find(|(name, _)| name == role) {
            Some(input) => input.1.clone_from(path),
            None => inputs.push((role, path.clone())),
        }
    }
    inputs.sort_by_key(|(role, _)| *role);
}

/// Declares the four next-state output artifacts for `after`.
pub(super) fn state_output_declarations(after: &StatePaths) -> [String; 4] {
    [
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
}

/// Initializes a training chain and runs one successful `train-step` from the initial state.
pub(super) fn initialized_one_step_chain(
    optimizer_json: &str,
) -> Result<TrainingChain, Box<dyn Error>> {
    let chain = TrainingChain::initialized(optimizer_json)?;
    let first = chain.train_step(1, &StatePaths::initial(), &[], &[])?;
    assert_eq!(first.status.code(), Some(0));
    Ok(chain)
}

/// Paths of one complete training state inside the chain directory.
pub(crate) struct StatePaths {
    pub parameters: String,
    pub optimizer_state: String,
    pub optimizer_state_tensorpack: String,
    pub neuron_reset_ledger: String,
}

impl StatePaths {
    /// The state init published.
    pub(crate) fn initial() -> Self {
        Self {
            parameters: "outputs/initial_parameters.bin".into(),
            optimizer_state: "outputs/initial_optimizer_state.bin".into(),
            optimizer_state_tensorpack: "outputs/initial_optimizer_state_tensorpack.bin".into(),
            neuron_reset_ledger: "outputs/initial_neuron_reset_ledger.bin".into(),
        }
    }

    /// The next state train-step `step` published.
    pub(crate) fn trained(step: usize) -> Self {
        let path = |role: &str| format!("outputs/train-{step}-{role}.bin");
        Self {
            parameters: path("next_parameters"),
            optimizer_state: path("next_optimizer_state"),
            optimizer_state_tensorpack: path("next_optimizer_state_tensorpack"),
            neuron_reset_ledger: path("next_neuron_reset_ledger"),
        }
    }

    /// The next state apply `step` published.
    pub(crate) fn after(step: usize) -> Self {
        let path = |role: &str| format!("outputs/apply-{step}-{role}.bin");
        Self {
            parameters: path("next_parameters"),
            optimizer_state: path("next_optimizer_state"),
            optimizer_state_tensorpack: path("next_optimizer_state_tensorpack"),
            neuron_reset_ledger: path("next_neuron_reset_ledger"),
        }
    }
}

/// One initialized chain directory with its training configuration and requested execution.
pub(crate) struct TrainingChain {
    pub directory: ProcessDirectory,
    pub training: String,
    pub execution: String,
}

impl TrainingChain {
    /// Initializes a fresh host fp32 training lineage for `optimizer` and writes one batch.
    pub(crate) fn initialized(optimizer: &str) -> Result<Self, Box<dyn Error>> {
        Self::initialized_in(optimizer, REQUESTED_EXECUTION)
    }

    /// Initializes a fresh lineage whose every request and configuration carry `execution`.
    pub(crate) fn initialized_in(optimizer: &str, execution: &str) -> Result<Self, Box<dyn Error>> {
        let bind = |configuration: String| configuration.replace(REQUESTED_EXECUTION, execution);
        let directory = ProcessDirectory::new()?;
        let seed = seed_input(0x123);
        directory.write("seed.json", &seed)?;
        let roles = ["initial_parameters", "initialization_record"];
        let outputs = [
            init_outputs(&roles),
            declare(
                "initial_optimizer_state_tensorpack",
                TENSORPACK,
                "outputs/initial_optimizer_state_tensorpack.bin",
            ),
            declare(
                "initial_neuron_reset_ledger",
                STATE,
                "outputs/initial_neuron_reset_ledger.bin",
            ),
            declare(
                "initial_optimizer_state",
                STATE,
                "outputs/initial_optimizer_state.bin",
            ),
        ]
        .join(",");
        let init = request_with_execution(
            "init",
            &bind(configuration(optimizer, "null")),
            (
                &input_reference("initialization_input", "seed.json", &seed),
                &outputs,
                "outputs",
            ),
            execution,
        );
        let output = directory.run_reporting("init", &init, "outputs/init-report.json")?;
        if output.status.code() != Some(0) {
            return Err("fixture init failed".into());
        }
        directory.write("input.bin", &pack("input", &[0.75, -0.5])?)?;
        directory.write("target.bin", &pack("target", &[-0.25, 0.5])?)?;
        Ok(Self {
            directory,
            training: bind(configuration(optimizer, WORKLOAD)),
            execution: execution.to_owned(),
        })
    }

    /// Runs backward `step` on `parameters`, optionally adopting a later generation.
    pub(crate) fn backward(
        &self,
        step: usize,
        parameters: &str,
        parameter_state_report: Option<&str>,
    ) -> Result<Output, Box<dyn Error>> {
        let report = parameter_state_report.map(|path| ("parameter_state_report", path.to_owned()));
        self.backward_with(step, parameters, report.as_slice())
    }

    /// Runs backward `step` on `parameters` with `extra` input roles added.
    pub(crate) fn backward_with(
        &self,
        step: usize,
        parameters: &str,
        extra: &[(&str, String)],
    ) -> Result<Output, Box<dyn Error>> {
        let mut inputs = vec![
            ("input", "input.bin".to_owned()),
            ("parameters", parameters.to_owned()),
            ("target", "target.bin".to_owned()),
        ];
        inputs.extend(extra.iter().cloned());
        inputs.sort_by_key(|(role, _)| *role);
        let outputs = [
            declare(
                "backward_output",
                TENSORPACK,
                &format!("outputs/backward-{step}-output.bin"),
            ),
            declare(
                "gradient_snapshot",
                TENSORPACK,
                &format!("outputs/backward-{step}-gradient_snapshot.bin"),
            ),
        ]
        .join(",");
        let request = request_with_execution(
            "backward",
            &self.training,
            (&self.references(&inputs)?, &outputs, "outputs"),
            &self.execution,
        );
        let report = format!("outputs/backward-{step}-report.json");
        Ok(self
            .directory
            .run_in("backward", &request, &report, &SOURCE)?)
    }

    /// Runs apply-optimizer `step` from `state` with backward `step`'s gradients and `frozen`.
    pub(crate) fn apply(
        &self,
        step: usize,
        state: &StatePaths,
        frozen: &[u64],
    ) -> Result<Output, Box<dyn Error>> {
        self.apply_with(step, state, frozen, &[])
    }

    /// Runs apply-optimizer `step` like [`Self::apply`], with `extra` roles added or replacing
    /// the default path of a role.
    pub(crate) fn apply_with(
        &self,
        step: usize,
        state: &StatePaths,
        frozen: &[u64],
        extra: &[(&str, String)],
    ) -> Result<Output, Box<dyn Error>> {
        let mut inputs = vec![
            ("freeze_selection", self.write_freeze(step, frozen)?),
            (
                "gradient_snapshot",
                format!("outputs/backward-{step}-gradient_snapshot.bin"),
            ),
            (
                "gradient_snapshot_report",
                format!("outputs/backward-{step}-report.json"),
            ),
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
        merge_sorted_inputs(&mut inputs, extra);
        let after = StatePaths::after(step);
        let outputs = state_output_declarations(&after).join(",");
        let request = request_with_execution(
            "apply-optimizer",
            &self.training,
            (&self.references(&inputs)?, &outputs, "outputs"),
            &self.execution,
        );
        let report = format!("outputs/apply-{step}-report.json");
        Ok(self
            .directory
            .run_in("apply-optimizer", &request, &report, &SOURCE)?)
    }

    /// Writes the freeze leaf of step `step` and returns its path.
    pub(super) fn write_freeze(
        &self,
        step: usize,
        frozen: &[u64],
    ) -> Result<String, Box<dyn Error>> {
        let ordinals = frozen
            .iter()
            .map(|ordinal| format!("\"{ordinal}\""))
            .collect::<Vec<_>>()
            .join(",");
        let path = format!("freeze-{step}.json");
        self.directory.write(
            &path,
            format!("{{\"frozen_cohort_ordinals\":[{ordinals}]}}").as_bytes(),
        )?;
        Ok(path)
    }

    /// Returns one published artifact of the chain.
    pub(crate) fn read(&self, path: &str) -> Result<Vec<u8>, Box<dyn Error>> {
        Ok(self
            .directory
            .read(path)
            .map_err(|error| format!("{path}: {error}"))?)
    }

    /// Returns one report of the chain as text.
    pub(crate) fn report(&self, path: &str) -> Result<String, Box<dyn Error>> {
        Ok(String::from_utf8(self.read(path)?)?)
    }

    /// Returns the canonical content identity of one chain artifact under `role`.
    pub(crate) fn identity(&self, role: &str, path: &str) -> Result<String, Box<dyn Error>> {
        let bytes = self.read(path)?;
        let (contract, media) = role_identity(role.strip_prefix("next_").unwrap_or(role));
        Ok(format!(
            r#"{{"byte_count":"{}","contract_id":"{contract}","media_type":"{media}","name":"{role}","sha256":"{}"}}"#,
            bytes.len(),
            sha256_hex(&bytes)
        ))
    }

    /// Returns the canonical update evidence apply `step` must report when it read `before`,
    /// with the before and after generations and update counts.
    pub(crate) fn update_evidence(
        &self,
        step: usize,
        before: &StatePaths,
        generations: [&str; 2],
        counts: [u64; 2],
    ) -> Result<String, Box<dyn Error>> {
        self.update_evidence_between(
            step,
            [before, &StatePaths::after(step)],
            generations,
            counts,
        )
    }

    /// Returns the canonical update evidence from `states[0]` to `states[1]` for step `step`.
    pub(crate) fn update_evidence_between(
        &self,
        step: usize,
        states: [&StatePaths; 2],
        generations: [&str; 2],
        counts: [u64; 2],
    ) -> Result<String, Box<dyn Error>> {
        let side = |prefix: &str, paths: &StatePaths, generation: &str, count: u64| {
            let role = |name: &str| format!("{prefix}{name}");
            Ok::<_, Box<dyn Error>>(format!(
                r#"{{"neuron_reset_ledger":{},"optimizer_state":{},"optimizer_state_tensorpack":{},"parameter_generation_id":"{generation}","parameters":{},"update_count":"{count}"}}"#,
                self.identity(&role("neuron_reset_ledger"), &paths.neuron_reset_ledger)?,
                self.identity(&role("optimizer_state"), &paths.optimizer_state)?,
                self.identity(
                    &role("optimizer_state_tensorpack"),
                    &paths.optimizer_state_tensorpack
                )?,
                self.identity(&role("parameters"), &paths.parameters)?,
            ))
        };
        Ok(format!(
            r#""update_evidence":{{"after":{},"before":{},"freeze_selection_artifact_identity":{}}}"#,
            side("next_", states[1], generations[1], counts[1])?,
            side("", states[0], generations[0], counts[0])?,
            self.identity("freeze_selection", &format!("freeze-{step}.json"))?,
        ))
    }

    pub(super) fn references(&self, inputs: &[(&str, String)]) -> Result<String, Box<dyn Error>> {
        let mut references = Vec::with_capacity(inputs.len());
        for (role, path) in inputs {
            let bytes = self
                .directory
                .read(path)
                .map_err(|error| format!("{path}: {error}"))?;
            let (contract, media) = role_identity(role);
            references.push(format!(
                r#"{{"byte_count":"{}","contract_id":"{contract}","media_type":"{media}","name":"{role}","path":"{path}","sha256":"{}"}}"#,
                bytes.len(),
                sha256_hex(&bytes)
            ));
        }
        Ok(references.join(","))
    }
}

fn role_identity(role: &str) -> (&'static str, &'static str) {
    match role {
        "optimizer_state" | "neuron_reset_ledger" => STATE,
        "initialization_record" => RECORD,
        "diagnostic_capture_selection"
        | "freeze_selection"
        | "gradient_snapshot_report"
        | "diagnostic_capture_report"
        | "activation_cache_report"
        | "last_reset_event"
        | "parameter_state_report"
        | "neuron_reset_event"
        | "reset_selection"
        | "train_sequence_control" => PROTOCOL,
        _ => TENSORPACK,
    }
}

pub(super) fn declare(role: &str, (contract, media): (&str, &str), path: &str) -> String {
    output_declaration(role, contract, media, path)
}

pub(super) fn pack(name: &str, values: &[f32]) -> Result<Vec<u8>, Box<dyn Error>> {
    let record = TensorRecord::new(
        TensorName::parse(name)?,
        ElementDataType::Binary32,
        vec![1, u64::try_from(values.len())?],
        values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect(),
    )?;
    Ok(encode_tensorpack(vec![record])?)
}
