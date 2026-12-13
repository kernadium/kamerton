//! Forward with its activation cache and `backward-from-cache` in the fresh-process training chain:
//! the chain's batch, the chain's configuration unless one is given, and the orchestrator source
//! unless another is given.

use std::error::Error;
use std::process::Output;

use super::process_fixture::request_with_execution;
use super::training_chain::{
    SOURCE, TENSORPACK, TrainingChain, WORKLOAD, declare, merge_sorted_inputs,
};

/// One cache-chain process's overrides: another configuration or orchestrator source.
#[derive(Clone, Copy, Default)]
pub(crate) struct Overrides<'a> {
    pub configuration: Option<&'a str>,
    pub source: Option<&'a [(&'a str, &'a str)]>,
}

impl TrainingChain {
    /// Runs a lawful prediction-only forward: null loss identity, no target, output plus cache.
    pub(crate) fn prediction_cache(&self, parameters: &str) -> Result<Output, Box<dyn Error>> {
        let configuration = self.training.replace(
            "\"loss_identity\":\"mean_squared_error\"",
            "\"loss_identity\":null",
        );
        let inputs = [
            ("input", "input.bin".to_owned()),
            ("parameters", parameters.to_owned()),
        ];
        let outputs = [
            declare(
                "activation_cache",
                TENSORPACK,
                "outputs/prediction-cache.bin",
            ),
            declare("output", TENSORPACK, "outputs/prediction-output.bin"),
        ]
        .join(",");
        let request = request_with_execution(
            "forward",
            &configuration,
            (&self.references(&inputs)?, &outputs, "outputs"),
            &self.execution,
        );
        Ok(self.directory.run_in(
            "forward",
            &request,
            "outputs/prediction-report.json",
            &SOURCE,
        )?)
    }

    /// Republishes exact cache bytes with the original forward report and a null dump workload.
    pub(crate) fn dump_cache(
        &self,
        label: usize,
        cache: &str,
        report: &str,
        keep_workload: bool,
    ) -> Result<Output, Box<dyn Error>> {
        let inputs = [
            ("activation_cache", cache.to_owned()),
            ("activation_cache_report", report.to_owned()),
        ];
        let output = declare(
            "activation_cache",
            TENSORPACK,
            &format!("outputs/dump-{label}-cache.bin"),
        );
        let configuration = if keep_workload {
            self.training.clone()
        } else {
            self.training.replace(
                &format!("\"workload_configuration\":{WORKLOAD}"),
                "\"workload_configuration\":null",
            )
        };
        let request = request_with_execution(
            "dump-activations",
            &configuration,
            (&self.references(&inputs)?, &output, "outputs"),
            &self.execution,
        );
        Ok(self.directory.run_in(
            "dump-activations",
            &request,
            &format!("outputs/dump-{label}-report.json"),
            &SOURCE,
        )?)
    }

    /// Runs forward `label` on `parameters` with the chain's input and target, publishing the
    /// output and loss, and the activation cache when `with_cache`.
    pub(crate) fn forward_run(
        &self,
        label: usize,
        parameters: &str,
        with_cache: bool,
    ) -> Result<Output, Box<dyn Error>> {
        self.forward_with(label, parameters, with_cache, &[])
    }

    /// Runs ordinary forward with explicit optional producer-authority inputs.
    pub(crate) fn forward_with(
        &self,
        label: usize,
        parameters: &str,
        with_cache: bool,
        extra: &[(&str, String)],
    ) -> Result<Output, Box<dyn Error>> {
        let mut inputs = vec![
            ("input", "input.bin".to_owned()),
            ("parameters", parameters.to_owned()),
            ("target", "target.bin".to_owned()),
        ];
        inputs.extend_from_slice(extra);
        let path = |role: &str| format!("outputs/forward-{label}-{role}.bin");
        let mut outputs = vec![
            declare("loss", TENSORPACK, &path("loss")),
            declare("output", TENSORPACK, &path("output")),
        ];
        if with_cache {
            outputs.insert(
                0,
                declare("activation_cache", TENSORPACK, &path("activation_cache")),
            );
        }
        let request = request_with_execution(
            "forward",
            &self.training,
            (&self.references(&inputs)?, &outputs.join(","), "outputs"),
            &self.execution,
        );
        let report = format!("outputs/forward-{label}-report.json");
        Ok(self
            .directory
            .run_in("forward", &request, &report, &SOURCE)?)
    }

    /// Runs backward-from-cache `label` on forward `cache`'s cache and report with `parameters`,
    /// the chain's target, `extra` roles added or replaced, and `overrides`.
    pub(crate) fn backward_from_cache(
        &self,
        (label, cache): (usize, usize),
        parameters: &str,
        extra: &[(&str, String)],
        overrides: Overrides<'_>,
    ) -> Result<Output, Box<dyn Error>> {
        let mut inputs = vec![
            (
                "activation_cache",
                format!("outputs/forward-{cache}-activation_cache.bin"),
            ),
            (
                "activation_cache_report",
                format!("outputs/forward-{cache}-report.json"),
            ),
            ("parameters", parameters.to_owned()),
            ("target", "target.bin".to_owned()),
        ];
        merge_sorted_inputs(&mut inputs, extra);
        let path = |role: &str| format!("outputs/cached-{label}-{role}.bin");
        let mut outputs = vec![
            declare("backward_output", TENSORPACK, &path("backward_output")),
            declare("gradient_snapshot", TENSORPACK, &path("gradient_snapshot")),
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
            "backward-from-cache",
            overrides.configuration.unwrap_or(&self.training),
            (&self.references(&inputs)?, &outputs.join(","), "outputs"),
            &self.execution,
        );
        let report = format!("outputs/cached-{label}-report.json");
        let source = overrides.source.unwrap_or(&SOURCE);
        Ok(self
            .directory
            .run_in("backward-from-cache", &request, &report, source)?)
    }
}
