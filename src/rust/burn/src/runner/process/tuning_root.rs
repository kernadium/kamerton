//! Keeps the ROCm backend's CubeCL environment directory inside a named store when configured.
//!
//! `rust_burn` is built without Burn's `autotune` or persistent CubeCL tuning-cache features, so
//! it declares no saved-choice root in `benchmarks/tuning-choice-roots.json`. When
//! `KAMERTON_TUNING_STORE` is set, this process still redirects CubeCL's `environment.path` to
//! `<store>/burn-cubecl-autotune` before any Burn ROCm device starts so CubeCL never falls back
//! to a Cargo target directory or user cache directory.

use std::path::{Path, PathBuf};

use burn_cubecl::cubecl::config::{CubeClRuntimeConfig, RuntimeConfig, cache::CacheConfig};
use kamerton_contracts::v1::ExecutionConfiguration;
use kamerton_runner_support::{
    TUNING_STORE_VARIABLE, TuningStoreError, configure_declared_tuning_root,
};

/// Subdirectory under `KAMERTON_TUNING_STORE` isolating CubeCL's environment path for `rust_burn`.
/// Separate from `rust_cubecl`'s directory so neither engine shares CubeCL environment state.
pub(super) const BURN_CUBECL_TUNING_ROOT: &str = "burn-cubecl-autotune";

/// Points Burn's CubeCL runtime at the declared root before the ROCm route's device starts. The
/// CPU routes never start CubeCL, so they leave its configuration, and any named store, alone.
///
/// # Errors
/// As [`keep_tuning_choices_in_declared_root`], for the ROCm route only.
pub(super) fn keep_route_tuning_choices_in_declared_root(
    execution: &ExecutionConfiguration,
) -> Result<(), TuningStoreError> {
    if *execution == super::execution::admitted_execution() {
        keep_tuning_choices_in_declared_root()?;
    }
    Ok(())
}

/// Points Burn's CubeCL runtime at the declared root when the process names a tuning store.
///
/// # Errors
/// Refuses an unusable store, and a CubeCL configuration already loaded with another directory.
fn keep_tuning_choices_in_declared_root() -> Result<Option<PathBuf>, TuningStoreError> {
    configure_declared_tuning_root(
        std::env::var_os(TUNING_STORE_VARIABLE).as_deref(),
        BURN_CUBECL_TUNING_ROOT,
        install_environment_directory,
    )
}

/// CubeCL's own configuration (its files and `CUBECL_*` overrides) with only the environment
/// directory replaced by `directory`.
fn configuration_in(directory: &Path) -> CubeClRuntimeConfig {
    let mut configuration = CubeClRuntimeConfig::from_current_dir().override_from_env();
    configuration.environment.path = CacheConfig::Directory(directory.to_path_buf());
    configuration
}

/// Installs the configuration once per process. A configuration CubeCL loaded earlier is
/// accepted only when it already names this directory.
fn install_environment_directory(directory: &Path) -> bool {
    if CubeClRuntimeConfig::try_set(configuration_in(directory)) {
        return true;
    }
    let loaded = CubeClRuntimeConfig::get();
    matches!(&loaded.environment.path, CacheConfig::Directory(existing) if existing == directory)
}

#[cfg(test)]
mod when_tuning_root_is_configured_tests;
