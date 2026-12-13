//! Host route of the selected Rust engine: one request envelope on standard input, one
//! result envelope on standard output, and exit code 0 once the result envelope is written.
//!
//! It runs exactly the code the WebAssembly module runs, compiled for the host, so the two
//! routes can be compared byte for byte. The protocol outcome is inside the result envelope.

use std::io::{Read, Write};
use std::process::ExitCode;

use kamerton_contracts::v1::IO_OR_FORMAT_ERROR_EXIT_CODE;

fn main() -> ExitCode {
    execute(&mut std::io::stdin().lock(), &mut std::io::stdout().lock())
}

fn execute(input: &mut impl Read, output: &mut impl Write) -> ExitCode {
    let unreadable = ExitCode::from(u8::try_from(IO_OR_FORMAT_ERROR_EXIT_CODE).unwrap_or(1));
    let mut request_envelope = Vec::new();
    if input.read_to_end(&mut request_envelope).is_err() {
        return unreadable;
    }
    let result_envelope = kamerton_wasm::execute_envelope(&request_envelope);
    if output
        .write_all(&result_envelope)
        .and_then(|()| output.flush())
        .is_err()
    {
        return unreadable;
    }
    ExitCode::SUCCESS
}

#[cfg(test)]
#[path = "../when_memory_host_io_fails_tests.rs"]
mod when_memory_host_io_fails_tests;
