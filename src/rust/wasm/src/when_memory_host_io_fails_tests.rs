//! Real host I/O control flow, including flush failures, without a replacement engine.

use super::*;
use std::io::{self, Cursor};

struct BrokenIo;

impl Read for BrokenIo {
    fn read(&mut self, _: &mut [u8]) -> io::Result<usize> {
        Err(io::Error::other("planted read failure"))
    }
}

impl Write for BrokenIo {
    fn write(&mut self, _: &[u8]) -> io::Result<usize> {
        Err(io::Error::other("planted write failure"))
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

struct BrokenFlush(Vec<u8>);

impl Write for BrokenFlush {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.0.extend_from_slice(bytes);
        Ok(bytes.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        Err(io::Error::other("planted flush failure"))
    }
}

#[test]
fn should_preserve_engine_envelope_when_real_host_io_succeeds() {
    // Given: a malformed envelope, which the selected engine reports inside its result.
    let request = b"bad";
    let mut output = Vec::new();
    // When: the actual host control flow reads, executes, writes and flushes it.
    let code = execute(&mut Cursor::new(request), &mut output);
    // Then: transport succeeds and bytes are exactly those of the selected real engine.
    assert_eq!(code, ExitCode::SUCCESS);
    assert_eq!(output, kamerton_wasm::execute_envelope(request));
}

#[test]
fn should_return_io_class_when_input_output_or_flush_fails() {
    // Given: separate failures at each real I/O boundary.
    let expected = ExitCode::from(u8::try_from(IO_OR_FORMAT_ERROR_EXIT_CODE).unwrap_or(1));
    // When: the host control flow encounters broken input, output, or flush.
    // Then: no failed boundary is mistaken for successful transport.
    assert_eq!(execute(&mut BrokenIo, &mut Vec::new()), expected);
    assert_eq!(execute(&mut Cursor::new(b"bad"), &mut BrokenIo), expected);
    let mut output = BrokenFlush(Vec::new());
    assert_eq!(execute(&mut Cursor::new(b"bad"), &mut output), expected);
    assert!(!output.0.is_empty());
}
