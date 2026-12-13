//! Execute the actual selected native host binary; module/browser proof remains independent.

use std::io::Write;
use std::process::{Command, Stdio};

#[test]
fn should_emit_the_engine_envelope_when_the_actual_executable_receives_stdin()
-> Result<(), Box<dyn std::error::Error>> {
    // Given: the binary built for this exact exclusive feature selection.
    let mut child = Command::new(env!("CARGO_BIN_EXE_kamerton-memory"))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()?;
    // When: a malformed request traverses actual process stdin/stdout.
    child
        .stdin
        .take()
        .ok_or("child stdin absent")?
        .write_all(b"bad")?;
    let output = child.wait_with_output()?;
    // Then: transport succeeds and preserves the selected engine's format-class envelope.
    assert!(output.status.success());
    assert!(output.stderr.is_empty());
    assert_eq!(output.stdout, kamerton_wasm::execute_envelope(b"bad"));
    Ok(())
}
