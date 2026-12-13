//! Keeps CubeCL's environment directory inside a named store when configured.
//!
//! `rust_cubecl` launches project-owned kernels directly without invoking CubeCL's `LocalTuner`,
//! so it declares no saved-choice root in `benchmarks/tuning-choice-roots.json`. When
//! `KAMERTON_TUNING_STORE` is set, this process still redirects CubeCL's `environment.path` to
//! `<store>/cubecl-autotune` before any CubeCL runtime starts so CubeCL never falls back to a
//! Cargo target directory or user cache directory.

use std::path::{Path, PathBuf};

use cubecl::config::{CubeClRuntimeConfig, RuntimeConfig, cache::CacheConfig};
use kamerton_runner_support::{
    TUNING_STORE_VARIABLE, TuningStoreError, configure_declared_tuning_root,
};

/// Subdirectory under `KAMERTON_TUNING_STORE` isolating CubeCL's environment path for `rust_cubecl`.
pub(super) const CUBECL_TUNING_ROOT: &str = "cubecl-autotune";

/// Points CubeCL's environment directory inside the named store when configured.
///
/// # Errors
/// Refuses an unusable store, and a CubeCL configuration already loaded with another directory.
pub(super) fn keep_tuning_choices_in_declared_root() -> Result<Option<PathBuf>, TuningStoreError> {
    configure_declared_tuning_root(
        std::env::var_os(TUNING_STORE_VARIABLE).as_deref(),
        CUBECL_TUNING_ROOT,
        install_environment_directory,
    )
}

/// CubeCL's own configuration (its files and `CUBECL_*` overrides) with the environment directory
/// replaced by `directory`.
fn configuration_in(directory: &Path) -> CubeClRuntimeConfig {
    let mut configuration = CubeClRuntimeConfig::from_current_dir().override_from_env();
    configuration.environment.path = CacheConfig::Directory(directory.to_path_buf());
    configuration
}

/// Installs the configuration once per process; one CubeCL already loaded counts only when it
/// names the same directory.
fn install_environment_directory(directory: &Path) -> bool {
    CubeClRuntimeConfig::try_set(configuration_in(directory))
        || matches!(
            &CubeClRuntimeConfig::get().environment.path,
            CacheConfig::Directory(loaded) if loaded == directory
        )
}

#[cfg(test)]
mod when_tuning_root_is_configured_tests;
