//! Descriptor redirection executes only in an isolated child, never the test runner.

use super::*;
use std::{
    error::Error,
    io::{Read, Write},
    process::{Command, Stdio},
};

const CHILD_MARKER: &str = "KAMERTON_TEST_SESSION_CHANNEL_CHILD";
const ISOLATION_TEST_PATH: &str = concat!(
    "ordinary_session::when_protocol_channels_are_isolated_tests::",
    "should_capture_protocol_channels_in_child_without_leaking_native_stdout",
);

#[test]
fn should_capture_protocol_channels_in_child_without_leaking_native_stdout()
-> Result<(), Box<dyn Error>> {
    // Given: this exact test executable, run either as the isolated child or the parent observer.
    if std::env::var(CHILD_MARKER).as_deref() == Ok("1") {
        return emit_protocol_only_from_captured_child_channel();
    }
    let mut child = Command::new(std::env::current_exe()?)
        .args(["--exact", ISOLATION_TEST_PATH, "--nocapture"])
        .env(CHILD_MARKER, "1")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()?;
    child
        .stdin
        .take()
        .ok_or("child stdin absent")?
        .write_all(b"controller-byte")?;
    // When: the child captures descriptors and redirects its native stdout.
    let output = child.wait_with_output()?;
    // Then: the protocol sentinel survives on original stdout; native output goes only to stderr.
    assert!(output.status.success(), "{output:?}");
    assert!(
        output
            .stdout
            .windows(b"framed-protocol-only".len())
            .any(|bytes| bytes == b"framed-protocol-only")
    );
    assert!(
        !output
            .stdout
            .windows(b"native-provider-log".len())
            .any(|bytes| bytes == b"native-provider-log")
    );
    assert!(
        output
            .stderr
            .windows(b"native-provider-log".len())
            .any(|bytes| bytes == b"native-provider-log")
    );
    Ok(())
}

fn emit_protocol_only_from_captured_child_channel() -> Result<(), Box<dyn Error>> {
    let mut channels = ProcessChannels::capture().map_err(|_| "channel capture refused")?;
    let mut input = Vec::new();
    channels.input.read_to_end(&mut input)?;
    assert_eq!(input, b"controller-byte");
    println!("native-provider-log");
    std::io::stdout().flush()?;
    channels.output.write_all(b"framed-protocol-only")?;
    channels.output.flush()?;
    Ok(())
}
