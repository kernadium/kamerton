//! The factored rust_educational/rust_cubecl byte boundary retains its original extent and exact-read law.

use super::*;
use crate::artifact_publication_typed_test_support::TestDirectory;
use rstest::rstest;
use std::{cell::Cell, error::Error, fs, path::PathBuf};

const UNADMITTED_REQUEST: &[u8] = br#"{"contract_id":"kamerton:engine_protocol:1.0","request_id":"unadmitted-1","verb":"capabilities","output_directory":"outputs","requested_execution":{"engine_id":"unadmitted_engine","backend_id":"unadmitted_backend","provider_id":"unadmitted_provider","configuration_id":"unadmitted_recipe","target_id":"cpu","device_id":"host_cpu","master_dtype":"fp32","compute_dtype":"fp32","accumulation_dtype":"fp32","storage_dtype":"fp32","materialization_permission":"forbid"},"allow_substitution":false,"configuration":{},"inputs":[],"expected_outputs":[]}"#;

#[test]
fn should_return_exact_bytes_when_request_extent_is_inside_the_existing_bound()
-> Result<(), Box<dyn Error>> {
    // Given: a bounded local file whose content is not interpreted by this I/O boundary.
    let directory = TestDirectory::new()?;
    let path = directory.path().join("request.json");
    let bytes = b"{\"unparsed\":true}\n";
    fs::write(&path, bytes)?;
    // When: the shared reader applies the existing extent checks and limited read.
    let observed = read_bounded_request(&path)?;
    // Then: neither canonicalization nor request admission alters the captured bytes.
    assert_eq!(observed, bytes);
    Ok(())
}

#[rstest]
#[case::empty(Some(0), io::ErrorKind::InvalidData)]
#[case::over_bound(Some(MAXIMUM_REQUEST_BYTE_COUNT as u64 + 1), io::ErrorKind::InvalidData)]
#[case::absent(None, io::ErrorKind::NotFound)]
fn should_refuse_byte_boundary_when_extent_is_empty_oversized_or_absent(
    #[case] extent: Option<u64>,
    #[case] expected: io::ErrorKind,
) -> Result<(), Box<dyn Error>> {
    // Given: a separate empty, oversized sparse, or absent request file.
    let directory = TestDirectory::new()?;
    let path = directory.path().join("request.json");
    if let Some(extent) = extent {
        File::create(&path)?.set_len(extent)?;
    }
    // When: the reader inspects metadata before allocating or parsing the request.
    let observed = read_bounded_request(&path);
    // Then: the old pre-report I/O refusal survives without executing any engine route.
    assert_eq!(observed.err().map(|error| error.kind()), Some(expected));
    Ok(())
}

#[rstest]
#[case::malformed("[", false)]
#[case::wrong_envelope("{}", true)]
fn should_preserve_parser_classification_when_bounded_request_is_not_admitted(
    #[case] bytes: &str,
    #[case] usage: bool,
) -> Result<(), Box<dyn Error>> {
    // Given: a byte-readable request with malformed JSON or the wrong closed envelope.
    let directory = TestDirectory::new()?;
    let path = directory.path().join("request.json");
    fs::write(&path, bytes)?;
    let callback_reached = Cell::new(false);
    // When: the common byte/format phase precedes any engine envelope or operation admission.
    let observed = request_process_exit(Ok(path), PathBuf::as_path, |_, _| {
        callback_reached.set(true);
        Ok(0)
    });
    // Then: format and closed-envelope failures retain their distinct existing classifications.
    assert_eq!(observed, if usage { 2 } else { 4 });
    assert!(!callback_reached.get());
    Ok(())
}

#[test]
fn should_leave_engine_admission_and_exit_choice_to_the_callback() -> Result<(), Box<dyn Error>> {
    // Given: a structurally complete request naming no engine-owned admitted route.
    let directory = TestDirectory::new()?;
    let path = directory.path().join("request.json");
    fs::write(&path, UNADMITTED_REQUEST)?;
    let callback_reached = Cell::new(false);
    // When: the mechanical adapter supplies the parsed DTO to the engine-owned callback.
    let observed = request_process_exit(Ok(path), PathBuf::as_path, |_, document| {
        assert_eq!(
            document.request.requested_execution().engine_id(),
            "unadmitted_engine"
        );
        callback_reached.set(true);
        Ok(5)
    });
    // Then: no route admission/substitution is invented and the callback's exit remains unchanged.
    assert!(callback_reached.get());
    assert_eq!(observed, 5);
    Ok(())
}

#[test]
fn should_not_read_request_or_admit_engine_when_invocation_was_rejected() {
    // Given: the engine's own invocation parser already rejected its shell-free arguments.
    let invocation: Result<PathBuf, InvocationError> = Err(InvocationError);
    let callback_reached = Cell::new(false);
    // When: the mechanical adapter projects the pre-report usage failure.
    let observed = request_process_exit(invocation, PathBuf::as_path, |_, _| {
        callback_reached.set(true);
        Ok(0)
    });
    // Then: it neither opens an input request nor invokes the engine's admission callback.
    assert_eq!(observed, 2);
    assert!(!callback_reached.get());
}
