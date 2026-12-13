//! A named tuning store belongs to the ROCm route, whose CubeCL autotuner keeps its choices there;
//! the CPU routes never examine it.

use super::*;
use kamerton_runner_support::TUNING_STORE_VARIABLE;

/// A store the harness rules refuse, because it is not an absolute path.
const UNUSABLE_STORE: &str = "relative-tuning-store";

/// Initializes the engine on `execution` while the unusable store is named, in a fresh process directory.
/// Returns the directory, the canonical request and the finished process.
fn initialize_with_unusable_store(
    execution: Option<&str>,
) -> Result<(ProcessDirectory, Vec<u8>, Output), Box<dyn Error>> {
    let mut request = request();
    if let Some(execution) = execution {
        request = request.replace(EXECUTION, execution);
    }
    let request = request.replace(
        "\"workload_configuration\":{\"batch_size\":1,\"loss_identity\":null}",
        "\"workload_configuration\":null",
    );
    let request = canonicalize_protocol_json(&parse_json(request.as_bytes())?)?;
    let directory = ProcessDirectory::new()?;
    fs::write(
        directory.root.join("seed.json"),
        br#"{"parameter_seed":"0x0000000000000123"}"#,
    )?;
    let output = directory.run_with_environment(
        "init",
        std::str::from_utf8(&request)?,
        &[(TUNING_STORE_VARIABLE, UNUSABLE_STORE)],
    )?;
    Ok((directory, request, output))
}

#[cfg(feature = "cpu")]
#[test]
fn should_initialize_on_the_cpu_route_when_the_named_tuning_store_is_unusable()
-> Result<(), Box<dyn Error>> {
    // Given: a CPU initialization request, and a named store that the ROCm route would refuse.
    let execution = Some(CPU_EXECUTION);

    // When: the CPU process initializes with that store named (the helper builds the request and runs it).
    let (directory, request, output) = initialize_with_unusable_store(execution)?;

    // Then: the store is never examined, and the initialization is published.
    assert_eq!(output.status.code(), Some(0));
    assert!(output.stdout.is_empty() && output.stderr.is_empty());
    assert_native_initialization(&directory, &request)?;
    Ok(())
}

#[test]
fn should_refuse_as_usage_before_any_device_when_the_rocm_route_names_an_unusable_store()
-> Result<(), Box<dyn Error>> {
    // Given: a ROCm initialization request, and a named store that is not absolute.
    let execution = None;

    // When: the ROCm process starts with that store named (the helper builds the request and runs it).
    let (directory, _request, output) = initialize_with_unusable_store(execution)?;

    // Then: it refuses as usage before the device starts, names the store, and publishes nothing.
    assert_eq!(output.status.code(), Some(2));
    assert!(String::from_utf8(output.stderr)?.contains(TUNING_STORE_VARIABLE));
    assert_eq!(fs::read_dir(directory.root.join("out"))?.count(), 0);
    Ok(())
}
