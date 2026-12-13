//! Process entry point for the rust_cubecl CubeCL engine.
//!
//! CubeCL runtimes exist only on native targets, so a wasm build carries no entry point.

#![cfg_attr(target_family = "wasm", no_main)]

#[cfg(not(target_family = "wasm"))]
fn main() -> std::process::ExitCode {
    std::process::ExitCode::from(kamerton_cubecl::run_process_with_source(
        std::env::args_os().skip(1),
        kamerton_runner_support::SourceContext::from_embedded(include_bytes!(concat!(
            env!("OUT_DIR"),
            "/source-binding.json"
        ))),
    ))
}
