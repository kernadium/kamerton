//! Observed HIP C++ inputs selected by the explicit SDK, never approval hashes.

use std::{
    env,
    path::{Path, PathBuf},
    process::Command,
    sync::OnceLock,
};

mod headers;
#[cfg(test)]
mod when_hip_compilation_inputs_are_selected_tests;

/// Canonical selected compile inputs. Expected artifact identities belong to image freeze.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct HipCompilationInputs {
    /// Actual native config absence guard and explicitly retained benign diagnostics.
    pub native_configuration: crate::NativeConfigurationInputs,
    /// Canonical explicit SDK root used by the dynamic runtime loader.
    pub sdk_root: String,
    /// Canonical executable, SHA-256 and bytes of the PATH-selected hipconfig.
    pub hipconfig: (String, String, u64),
    /// Canonical include root actually returned by that executable.
    pub include_root: String,
    /// Framed sorted relative-header paths, lengths and actual contents.
    pub headers_sha256: String,
    /// Number of regular header-tree files included in the digest.
    pub header_file_count: u64,
    /// Total actual header-tree content bytes.
    pub header_byte_count: u64,
    /// Actual canonical runtime libraries, SHA-256 and lengths, not approval claims.
    pub runtime_libraries: Vec<(String, String, u64)>,
}

impl HipCompilationInputs {
    /// Projects observed compiler inputs without inventing expected image-freeze identities.
    #[must_use]
    pub fn protocol_json(&self) -> kamerton_contracts::v1::ProtocolJsonValue {
        use kamerton_contracts::v1::snapshot_json::{array, object, string};
        let file = |(path, hash, count): &(String, String, u64)| {
            object(vec![
                ("canonical_path", string(path)),
                ("sha256", string(hash)),
                ("byte_count", string(count)),
            ])
        };
        object(vec![
            (
                "native_configuration",
                self.native_configuration.protocol_json(),
            ),
            ("sdk_root", string(&self.sdk_root)),
            ("hipconfig", file(&self.hipconfig)),
            ("include_root", string(&self.include_root)),
            ("headers_sha256", string(&self.headers_sha256)),
            ("header_file_count", string(self.header_file_count)),
            ("header_byte_count", string(self.header_byte_count)),
            (
                "loaded_runtime_libraries",
                array(self.runtime_libraries.iter().map(file)),
            ),
            (
                "identity_status",
                string("observed_not_image_freeze_approval"),
            ),
        ])
    }
}

/// Authenticate the executable/include inputs the pinned upstream JIT will select.
///
/// # Errors
/// Refuses a missing, foreign, noisy or failed hipconfig before upstream can panic or print
/// its cargo warning to the engine protocol's stdout. No PATH or process environment is changed.
pub fn authenticate_hip_compilation_inputs(
    libraries: &[PathBuf],
) -> Result<HipCompilationInputs, String> {
    let native_configuration = crate::authenticate_native_configuration_inputs()?;
    let sdk = authenticate_sdk_inputs(libraries)?;
    Ok(sdk.with_native_configuration(native_configuration))
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct HipSdkInputs {
    sdk_root: String,
    hipconfig: (String, String, u64),
    include_root: String,
    headers_sha256: String,
    header_file_count: u64,
    header_byte_count: u64,
    runtime_libraries: Vec<(String, String, u64)>,
}

impl HipSdkInputs {
    fn with_native_configuration(
        self,
        native_configuration: crate::NativeConfigurationInputs,
    ) -> HipCompilationInputs {
        HipCompilationInputs {
            native_configuration,
            sdk_root: self.sdk_root,
            hipconfig: self.hipconfig,
            include_root: self.include_root,
            headers_sha256: self.headers_sha256,
            header_file_count: self.header_file_count,
            header_byte_count: self.header_byte_count,
            runtime_libraries: self.runtime_libraries,
        }
    }
}

/// One engine process's HIP SDK authentication: the first call hashes the SDK executable, header
/// tree and loaded runtime libraries, and later calls in the same process reuse that SDK snapshot
/// while still re-checking live native runtime configuration on every call.
///
/// Re-hashing the SDK in the same process adds nothing: the HIP runtime libraries are loaded once
/// per process and stay loaded, and the SDK root, `hipconfig` and include tree selected from them
/// are the same for every call. Live working-directory and ancestor configuration checks remain
/// uncached so a newly appearing `burn.toml` or `cubecl.toml` is refused immediately. A new
/// process starts empty and authenticates again; nothing is kept across processes or on disk.
pub struct ProcessHipCompilationInputs {
    authenticated: OnceLock<Result<HipSdkInputs, String>>,
}

impl ProcessHipCompilationInputs {
    /// Creates the empty per-process record, for a `static` in the engine that owns the process.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            authenticated: OnceLock::new(),
        }
    }

    /// Re-checks live native runtime configuration and returns the process-cached SDK snapshot
    /// for `libraries`, authenticating the SDK on the first call.
    ///
    /// # Errors
    /// Returns any live native configuration refusal or the first SDK authentication's refusal.
    pub fn authenticate(&self, libraries: &[PathBuf]) -> Result<HipCompilationInputs, String> {
        self.authenticate_with(crate::authenticate_native_configuration_inputs, || {
            authenticate_sdk_inputs(libraries)
        })
    }

    fn authenticate_with(
        &self,
        authenticate_configuration: impl FnOnce() -> Result<crate::NativeConfigurationInputs, String>,
        authenticate_sdk: impl FnOnce() -> Result<HipSdkInputs, String>,
    ) -> Result<HipCompilationInputs, String> {
        let native_configuration = authenticate_configuration()?;
        let sdk = self.authenticated.get_or_init(authenticate_sdk).clone()?;
        Ok(sdk.with_native_configuration(native_configuration))
    }
}

impl Default for ProcessHipCompilationInputs {
    fn default() -> Self {
        Self::new()
    }
}

fn authenticate_sdk_inputs(libraries: &[PathBuf]) -> Result<HipSdkInputs, String> {
    let selected = env::var_os("ROCM_PATH").ok_or("Explicit ROCM_PATH is required")?;
    let path = env::var_os("PATH").ok_or("HIP compiler PATH is absent")?;
    authenticate_sdk(Path::new(&selected), &path, libraries)
}

#[cfg(test)]
fn authenticate(
    selected: &Path,
    path: &std::ffi::OsStr,
    libraries: &[PathBuf],
) -> Result<HipCompilationInputs, String> {
    let native_configuration = crate::authenticate_native_configuration_inputs()?;
    let sdk = authenticate_sdk(selected, path, libraries)?;
    Ok(sdk.with_native_configuration(native_configuration))
}

fn authenticate_sdk(
    selected: &Path,
    path: &std::ffi::OsStr,
    libraries: &[PathBuf],
) -> Result<HipSdkInputs, String> {
    let root = selected.canonicalize().map_err(|error| error.to_string())?;
    let expected = root
        .join("bin/hipconfig")
        .canonicalize()
        .map_err(|error| error.to_string())?;
    if !expected.starts_with(&root) {
        return Err("HIP compiler executable escapes the selected SDK".into());
    }
    let executable = env::split_paths(path)
        .map(|directory| directory.join("hipconfig"))
        .find(|candidate| is_executable(candidate))
        .ok_or("hipconfig is absent from the runtime PATH")?
        .canonicalize()
        .map_err(|error| error.to_string())?;
    if executable != expected {
        return Err("PATH selects hipconfig outside the explicit SDK".into());
    }
    let output = Command::new(&executable)
        .arg("-p")
        .output()
        .map_err(|error| error.to_string())?;
    if !output.status.success() || !output.stderr.is_empty() {
        return Err(format!(
            "selected hipconfig failed: status={} stderr={}",
            output.status,
            String::from_utf8_lossy(&output.stderr)
        ));
    }
    let reported = std::str::from_utf8(&output.stdout)
        .map_err(|error| error.to_string())?
        .trim();
    let reported = Path::new(reported)
        .canonicalize()
        .map_err(|error| error.to_string())?;
    if reported != root {
        return Err("hipconfig include SDK differs from the selected runtime SDK".into());
    }
    let include = root
        .join("include")
        .canonicalize()
        .map_err(|error| error.to_string())?;
    if !include.starts_with(&root) || !include.is_dir() {
        return Err("HIP compiler include root escapes the selected SDK".into());
    }
    let (headers_sha256, header_file_count, header_byte_count) = headers::observe(&include, &root)?;
    let runtime_libraries = libraries
        .iter()
        .map(|path| {
            let actual = path.canonicalize().map_err(|error| error.to_string())?;
            if !actual.starts_with(&root) {
                return Err("HIP compiler runtime library escapes the selected SDK".into());
            }
            headers::file_identity(&actual)
        })
        .collect::<Result<Vec<_>, String>>()?;
    Ok(HipSdkInputs {
        sdk_root: root.to_string_lossy().into_owned(),
        hipconfig: headers::file_identity(&executable)?,
        include_root: include.to_string_lossy().into_owned(),
        headers_sha256,
        header_file_count,
        header_byte_count,
        runtime_libraries,
    })
}

fn is_executable(path: &Path) -> bool {
    let Ok(metadata) = path.metadata() else {
        return false;
    };
    if !metadata.is_file() {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        metadata.permissions().mode() & 0o111 != 0
    }
    #[cfg(not(unix))]
    true
}
