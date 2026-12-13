//! Closed shell-free native rust_optimized process entry point.

fn main() -> std::process::ExitCode {
    std::process::ExitCode::from(kamerton_optimized::runner::run_process_with_source(
        std::env::args_os().skip(1),
        kamerton_runner_support::SourceContext::from_embedded(include_bytes!(concat!(
            env!("OUT_DIR"),
            "/source-binding.json"
        ))),
    ))
}
