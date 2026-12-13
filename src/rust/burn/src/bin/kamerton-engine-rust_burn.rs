//! Ordinary Burn engine process adapter; registration and physical evidence remain external.

fn main() {
    std::process::exit(i32::from(kamerton_burn::run_process_with_source(
        std::env::args_os().skip(1),
        kamerton_runner_support::SourceContext::from_embedded(include_bytes!(concat!(
            env!("OUT_DIR"),
            "/source-binding.json"
        ))),
    )));
}
