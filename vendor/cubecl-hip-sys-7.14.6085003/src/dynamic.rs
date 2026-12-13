use libloading::{Library, Symbol};
use std::{env, path::PathBuf, sync::OnceLock};

struct Libraries {
    hip: Library,
    hiprtc: Library,
    paths: [PathBuf; 2],
    runtime_version: i32,
}

static LIBRARIES: OnceLock<Result<Libraries, String>> = OnceLock::new();

/// Returns whether both HIP runtime libraries can be loaded.
pub fn is_available() -> bool {
    libraries().is_ok()
}

/// Returns canonical files actually selected by the explicit runtime loader.
pub fn loaded_library_paths() -> Result<[PathBuf; 2], String> {
    libraries()
        .as_ref()
        .map(|libraries| libraries.paths.clone())
        .map_err(Clone::clone)
}

/// Report the loaded runtime's actual version after the selected ABI/API preflight.
pub fn runtime_version() -> Result<i32, String> {
    libraries()
        .as_ref()
        .map(|libraries| libraries.runtime_version)
        .map_err(Clone::clone)
}

/// Resolve a HIP symbol without making the HIP libraries link-time dependencies.
///
/// This function is called by the generated bindings. A missing runtime is a
/// runtime error because the public binding functions cannot return one common
/// error type for all of their C signatures.
pub(crate) unsafe fn load<T: Copy>(name: &[u8]) -> T {
    let libraries = libraries()
        .as_ref()
        .unwrap_or_else(|error| panic!("{error}"));
    let library = if name.starts_with(b"hiprtc") {
        &libraries.hiprtc
    } else {
        &libraries.hip
    };

    let symbol: Symbol<'_, T> = unsafe { library.get(name) }.unwrap_or_else(|error| {
        let symbol_name = name.strip_suffix(&[0]).unwrap_or(name);
        let symbol = String::from_utf8_lossy(symbol_name);
        panic!("HIP symbol `{symbol}` is unavailable: {error}");
    });
    *symbol
}

fn libraries() -> &'static Result<Libraries, String> {
    LIBRARIES.get_or_init(|| unsafe { load_libraries() })
}

unsafe fn load_libraries() -> Result<Libraries, String> {
    let root = env::var_os("ROCM_PATH").ok_or("Explicit ROCM_PATH is required")?;
    let root = PathBuf::from(root)
        .canonicalize()
        .map_err(|error| error.to_string())?;
    if let Some(other) = env::var_os("HIP_PATH") {
        let other = PathBuf::from(other)
            .canonicalize()
            .map_err(|error| error.to_string())?;
        if other != root {
            return Err("HIP_PATH differs from the selected ROCM_PATH".into());
        }
    }
    let search_paths = [root.join("lib"), root.clone()];
    let (hip, hip_path) = load_library("amdhip64", &search_paths, &root)?;
    let (hiprtc, hiprtc_path) = load_library("hiprtc", &search_paths, &root)?;
    // A crate version is not a runtime constraint. Check actual required API exports and the
    // SDK-selected ABI major; no unproved minor/patch equality or compatibility range is inferred.
    for &symbol in REQUIRED_HIP_APIS {
        unsafe { hip.get::<unsafe extern "C" fn()>(symbol) }.map_err(|error| error.to_string())?;
    }
    for &symbol in REQUIRED_HIPRTC_APIS {
        unsafe { hiprtc.get::<unsafe extern "C" fn()>(symbol) }
            .map_err(|error| error.to_string())?;
    }
    let query: Symbol<'_, unsafe extern "C" fn(*mut i32) -> u32> =
        unsafe { hip.get(b"hipRuntimeGetVersion\0") }.map_err(|error| error.to_string())?;
    let mut runtime_version = 0;
    let status = unsafe { query(&mut runtime_version) };
    validate_runtime_version(status, runtime_version, sdk_major()?)?;
    Ok(Libraries {
        hip,
        hiprtc,
        paths: [hip_path, hiprtc_path],
        runtime_version,
    })
}

fn sdk_major() -> Result<u32, String> {
    env!("KAMERTON_HIP_SDK_ABI_MAJOR")
        .parse::<u32>()
        .ok()
        .filter(|major| *major > 0)
        .ok_or("HIP SDK ABI major was not observed at build time".into())
}

fn validate_runtime_version(status: u32, observed: i32, selected_major: u32) -> Result<(), String> {
    if status != 0 || observed <= 0 || observed / 10_000_000 != selected_major as i32 {
        return Err(format!("HIP runtime version/SDK ABI mismatch: status={status} observed={observed} selected_major={selected_major}"));
    }
    Ok(())
}

unsafe fn load_library(
    name: &str,
    search_paths: &[PathBuf],
    root: &std::path::Path,
) -> Result<(Library, PathBuf), String> {
    let names = library_names(name);
    let mut errors = Vec::new();

    for path in search_paths {
        for library_name in &names {
            let unresolved = path.join(library_name);
            let candidate = match unresolved.canonicalize() {
                Ok(candidate) if candidate.starts_with(root) => candidate,
                Ok(_) => {
                    return Err(format!(
                        "HIP library escapes selected root: {}",
                        unresolved.display()
                    ))
                }
                Err(error) => {
                    errors.push(format!("{}: {error}", unresolved.display()));
                    continue;
                }
            };
            match unsafe { Library::new(&candidate) } {
                Ok(library) => return Ok((library, candidate)),
                Err(error) => errors.push(format!("{}: {error}", candidate.display())),
            }
        }
    }

    Err(format!(
        "Could not load HIP library `{name}` inside the explicit ROCM_PATH; ambient loader fallback is refused.\n{}",
        errors.join("\n")
    ))
}

fn library_names(name: &str) -> Vec<String> {
    if cfg!(target_os = "windows") {
        vec![format!("{name}.dll")]
    } else if cfg!(target_os = "macos") {
        vec![format!("lib{name}.dylib")]
    } else {
        // The SDK ABI determines the soname request, not ambient unversioned aliases.
        sdk_major()
            .map(|major| vec![format!("lib{name}.so.{major}")])
            .unwrap_or_default()
    }
}

// Actual calls of pinned cubecl-hip 0.11.4; optional unused binding declarations are not
// required merely because bindgen emitted them. Presence is necessary, not a full ABI proof.
const REQUIRED_HIP_APIS: &[&[u8]] = &[
    b"hipDeviceGetPCIBusId\0",
    b"hipEventCreateWithFlags\0",
    b"hipEventDestroy\0",
    b"hipEventElapsedTime\0",
    b"hipEventRecord\0",
    b"hipEventSynchronize\0",
    b"hipFree\0",
    b"hipFreeHost\0",
    b"hipGetDeviceCount\0",
    b"hipGetDevicePropertiesR0600\0",
    b"hipGraphDestroy\0",
    b"hipGraphExecDestroy\0",
    b"hipGraphGetNodes\0",
    b"hipGraphInstantiate\0",
    b"hipGraphLaunch\0",
    b"hipGraphNodeGetType\0",
    b"hipGraphUpload\0",
    b"hipHostMalloc\0",
    b"hipMalloc\0",
    b"hipMemGetInfo\0",
    b"hipMemPoolTrimTo\0",
    b"hipMemcpy2DAsync\0",
    b"hipMemcpyDtoDAsync\0",
    b"hipMemcpyDtoHAsync\0",
    b"hipMemcpyHtoDAsync\0",
    b"hipModuleGetFunction\0",
    b"hipModuleLaunchKernel\0",
    b"hipModuleLoadData\0",
    b"hipSetDevice\0",
    b"hipSetDeviceFlags\0",
    b"hipStreamBeginCapture\0",
    b"hipStreamCreateWithFlags\0",
    b"hipStreamDestroy\0",
    b"hipStreamEndCapture\0",
    b"hipStreamSynchronize\0",
    b"hipStreamWaitEvent\0",
];
const REQUIRED_HIPRTC_APIS: &[&[u8]] = &[
    b"hiprtcCompileProgram\0",
    b"hiprtcCreateProgram\0",
    b"hiprtcDestroyProgram\0",
    b"hiprtcGetCode\0",
    b"hiprtcGetCodeSize\0",
    b"hiprtcGetProgramLog\0",
    b"hiprtcGetProgramLogSize\0",
];

#[cfg(test)]
mod when_runtime_abi_is_selected_tests {
    use super::validate_runtime_version;

    #[test]
    fn should_refuse_failed_query_unknown_version_or_foreign_abi_before_device_selection() {
        // Given: the SDK selected ABI major seven, not a crate-version equality.
        // When: actual query results are failed, unknown, or a different ABI major.
        let failed = validate_runtime_version(1, 71_526_333, 7);
        let unknown = validate_runtime_version(0, 0, 7);
        let foreign = validate_runtime_version(0, 81_526_333, 7);
        // Then: all three refuse; minor/patch are not falsely treated as exact ABI identities.
        assert!(failed.is_err());
        assert!(unknown.is_err());
        assert!(foreign.is_err());
        assert_eq!(validate_runtime_version(0, 71_526_333, 7), Ok(()));
        assert_eq!(validate_runtime_version(0, 71_400_001, 7), Ok(()));
    }
}
