//! Host-only SDK selectors; fake commands never load HIP or enumerate a device.

use super::*;
use std::{
    error::Error,
    fs,
    sync::{Mutex, MutexGuard},
};

/// Serialises writing a fake `hipconfig` against every process spawn in these tests.
///
/// A child forked by one test thread inherits the script's write descriptor until it execs; if the
/// writing thread then executes the script, Linux refuses with `ETXTBSY` ("Text file busy"). A
/// rename would not help, because the child holds the inode, not the name. Holding this lock
/// around the write and around each spawn keeps forks and open write descriptors apart.
static SPAWN_AND_WRITE: Mutex<()> = Mutex::new(());

fn serialise_spawn_and_write() -> MutexGuard<'static, ()> {
    SPAWN_AND_WRITE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

struct Fixture {
    root: PathBuf,
}

impl Fixture {
    fn new() -> Result<Self, Box<dyn Error>> {
        let root = kamerton_contracts::v1::create_unique_temp_dir("kamerton-hip-inputs")?;
        fs::create_dir(root.join("bin"))?;
        fs::create_dir(root.join("include"))?;
        fs::write(root.join("include/fixture.h"), b"header-v1")?;
        let fixture = Self { root };
        fixture.script(&format!("printf '%s' '{}'", fixture.root.display()))?;
        Ok(fixture)
    }

    fn script(&self, body: &str) -> Result<(), Box<dyn Error>> {
        let _serialised = serialise_spawn_and_write();
        let path = self.root.join("bin/hipconfig");
        fs::write(&path, format!("#!/bin/sh\n{body}\n"))?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(path, fs::Permissions::from_mode(0o755))?;
        }
        Ok(())
    }

    fn observe(&self) -> Result<HipCompilationInputs, String> {
        let _serialised = serialise_spawn_and_write();
        authenticate(&self.root, self.root.join("bin").as_os_str(), &[])
    }

    fn observe_sdk(&self) -> Result<HipSdkInputs, String> {
        let _serialised = serialise_spawn_and_write();
        authenticate_sdk(&self.root, self.root.join("bin").as_os_str(), &[])
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _cleanup = fs::remove_dir_all(&self.root);
    }
}

#[test]
fn should_record_exact_observed_headers_when_the_selected_sdk_is_consistent()
-> Result<(), Box<dyn Error>> {
    // Given: one SDK and one PATH-selected executable, without HIP libraries or a device.
    let fixture = Fixture::new()?;
    // When: upstream's exact -p input selection is authenticated by the project boundary.
    let observed = fixture.observe()?;
    // Then: canonical locations and all bytes are observed, never declared approved hashes.
    assert_eq!(observed.header_file_count, 1);
    assert_eq!(observed.header_byte_count, 9);
    assert_eq!(
        observed.include_root,
        fixture.root.join("include").to_string_lossy()
    );
    let mut expected = kamerton_cryptography::Sha256::new();
    expected.update(&9_u64.to_le_bytes());
    expected.update(b"fixture.h");
    expected.update(&9_u64.to_le_bytes());
    expected.update(b"header-v1");
    assert_eq!(observed.headers_sha256, expected.finalize_hex());
    fs::write(fixture.root.join("include/fixture.h"), b"header-v2")?;
    assert_ne!(fixture.observe()?.headers_sha256, observed.headers_sha256);
    Ok(())
}

#[test]
fn should_refuse_before_upstream_exec_when_path_selects_a_foreign_sdk() -> Result<(), Box<dyn Error>>
{
    // Given: two complete SDK fixtures with distinct executable bytes and roots.
    let selected = Fixture::new()?;
    let foreign = Fixture::new()?;
    // When: authenticate a PATH that selects the foreign SDK.
    // Then: refuse before calling upstream's panic/println helper.
    assert_eq!(
        authenticate(&selected.root, foreign.root.join("bin").as_os_str(), &[])
            .err()
            .ok_or("foreign PATH admitted")?,
        "PATH selects hipconfig outside the explicit SDK"
    );
    Ok(())
}

#[test]
fn should_refuse_without_printing_when_hipconfig_is_missing() -> Result<(), Box<dyn Error>> {
    // Given: selected SDK bytes exist but its executable is not on runtime PATH.
    let fixture = Fixture::new()?;
    // When: authenticate without the selected SDK executable on PATH.
    // Then: return the missing selection without upstream's stdout cargo warning.
    assert_eq!(
        authenticate(&fixture.root, fixture.root.join("include").as_os_str(), &[])
            .err()
            .ok_or("missing hipconfig admitted")?,
        "hipconfig is absent from the runtime PATH"
    );
    Ok(())
}

#[rstest::rstest]
#[case::stderr("printf 'broken-sdk' >&2", "stderr=broken-sdk")]
#[case::failed_status("exit 7", "exit status: 7")]
fn should_refuse_when_hipconfig_reports_failed_status_or_stderr(
    #[case] script: &str,
    #[case] expected: &str,
) -> Result<(), Box<dyn Error>> {
    // Given: independently named stderr and unsuccessful-status command failures.
    let fixture = Fixture::new()?;
    fixture.script(script)?;
    // When: authenticate the selected script without any device or JIT work.
    let refusal = fixture.observe().err().ok_or("failed hipconfig admitted")?;
    // Then: preserve the specific captured failure instead of printing or panicking.
    assert!(refusal.contains(expected));
    Ok(())
}

#[test]
fn should_refuse_when_hipconfig_reports_a_foreign_include_root() -> Result<(), Box<dyn Error>> {
    // Given: a selected executable that reports another existing SDK.
    let fixture = Fixture::new()?;
    let other = Fixture::new()?;
    fixture.script(&format!("printf '%s' '{}'", other.root.display()))?;
    // When: authenticate an executable reporting the other SDK.
    // Then: refuse the runtime/compile SDK split instead of adopting compatibility.
    assert_eq!(
        fixture
            .observe()
            .err()
            .ok_or("foreign include root admitted")?,
        "hipconfig include SDK differs from the selected runtime SDK"
    );
    Ok(())
}

#[test]
#[cfg(unix)]
fn should_refuse_when_a_header_symlink_escapes_the_selected_sdk() -> Result<(), Box<dyn Error>> {
    // Given: a compile-visible header symlink names bytes under a different SDK root.
    let fixture = Fixture::new()?;
    let other = Fixture::new()?;
    std::os::unix::fs::symlink(
        other.root.join("include/fixture.h"),
        fixture.root.join("include/foreign.h"),
    )?;
    // When: authenticate the compile-visible header inventory.
    // Then: refuse the foreign transitive input without loading any device.
    assert_eq!(
        fixture.observe().err().ok_or("foreign header admitted")?,
        "HIP header escapes the selected SDK"
    );
    Ok(())
}

#[test]
#[cfg(unix)]
fn should_refuse_in_a_new_process_when_the_sdk_changed_after_an_earlier_process_authenticated()
-> Result<(), Box<dyn Error>> {
    // Given: one process that authenticated the SDK, then a header symlink planted outside it.
    let fixture = Fixture::new()?;
    let other = Fixture::new()?;
    let earlier_process = ProcessHipCompilationInputs::new();
    let earlier = earlier_process.authenticate_with(
        || crate::native_configuration_inputs::authenticate(&fixture.root, std::iter::empty()),
        || fixture.observe_sdk(),
    )?;
    std::os::unix::fs::symlink(
        other.root.join("include/fixture.h"),
        fixture.root.join("include/foreign.h"),
    )?;
    // When: the earlier process asks again and a new process authenticates for the first time.
    let repeated = earlier_process.authenticate_with(
        || crate::native_configuration_inputs::authenticate(&fixture.root, std::iter::empty()),
        || fixture.observe_sdk(),
    );
    let new_process = ProcessHipCompilationInputs::new().authenticate_with(
        || crate::native_configuration_inputs::authenticate(&fixture.root, std::iter::empty()),
        || fixture.observe_sdk(),
    );
    // Then: the earlier process keeps its one result; the new process sees the change and refuses.
    assert_eq!(repeated?, earlier);
    assert_eq!(
        new_process.err().ok_or("changed SDK admitted")?,
        "HIP header escapes the selected SDK"
    );
    Ok(())
}

#[test]
fn should_refuse_on_second_call_when_a_runtime_configuration_file_appears()
-> Result<(), Box<dyn Error>> {
    // Given: one process cache that first authenticates in a clean temporary working directory.
    let fixture = Fixture::new()?;
    let work_dir = fixture.root.join("work");
    fs::create_dir(&work_dir)?;
    let process = ProcessHipCompilationInputs::new();
    let mut sdk_observations = 0_u32;
    let first = process.authenticate_with(
        || crate::native_configuration_inputs::authenticate(&work_dir, std::iter::empty()),
        || {
            sdk_observations += 1;
            fixture.observe_sdk()
        },
    )?;
    let second = process.authenticate_with(
        || crate::native_configuration_inputs::authenticate(&work_dir, std::iter::empty()),
        || {
            sdk_observations += 1;
            fixture.observe_sdk()
        },
    )?;
    assert_eq!(first, second);
    assert_eq!(sdk_observations, 1);
    assert_eq!(
        first.native_configuration.checked_directory,
        work_dir.to_string_lossy()
    );
    // When: an ambient runtime configuration file appears before the next call in the same process.
    let config_file = work_dir.join("burn.toml");
    fs::write(&config_file, b"[autotune]\n")?;
    let refusal = process
        .authenticate_with(
            || crate::native_configuration_inputs::authenticate(&work_dir, std::iter::empty()),
            || {
                sdk_observations += 1;
                fixture.observe_sdk()
            },
        )
        .err()
        .ok_or("ambient burn.toml admitted after cached SDK call")?;
    // Then: the live configuration guard refuses it without re-observing the cached SDK snapshot.
    assert_eq!(
        refusal,
        format!(
            "ambient native runtime configuration refused: {}",
            config_file.display()
        )
    );
    assert_eq!(sdk_observations, 1);
    Ok(())
}

#[test]
#[cfg(unix)]
fn should_admit_in_sdk_symlinks_and_refuse_directory_symlinks_when_walking_headers()
-> Result<(), Box<dyn Error>> {
    // Given: a nested regular header and an in-SDK file symlink under include/.
    let fixture = Fixture::new()?;
    let nested = fixture.root.join("include/nested");
    fs::create_dir(&nested)?;
    fs::write(nested.join("inner.h"), b"inner")?;
    std::os::unix::fs::symlink(nested.join("inner.h"), fixture.root.join("include/alias.h"))?;
    // When: the header inventory is observed.
    let observed = fixture.observe()?;
    // Then: all three files are counted and framed deterministically.
    assert_eq!(observed.header_file_count, 3);
    assert_eq!(observed.header_byte_count, 9 + 5 + 5);
    // And: a directory symlink or dangling symlink inside include/ is refused.
    let dir_link = fixture.root.join("include/dir_link");
    std::os::unix::fs::symlink(&nested, &dir_link)?;
    assert_eq!(
        fixture
            .observe()
            .err()
            .ok_or("directory symlink admitted")?,
        "HIP header tree contains a non-file or directory symlink"
    );
    fs::remove_file(&dir_link)?;
    std::os::unix::fs::symlink(
        fixture.root.join("include/missing.h"),
        fixture.root.join("include/broken.h"),
    )?;
    assert!(fixture.observe().is_err());
    Ok(())
}
