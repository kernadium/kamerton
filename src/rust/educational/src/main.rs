//! Process entry point for the Rust educational engine.

use std::process::ExitCode;

fn main() -> ExitCode {
    ExitCode::from(kamerton_educational::runner::run_process_with_source(
        std::env::args_os().skip(1),
        kamerton_runner_support::SourceContext::from_embedded(include_bytes!(concat!(
            env!("OUT_DIR"),
            "/source-binding.json"
        ))),
    ))
}
