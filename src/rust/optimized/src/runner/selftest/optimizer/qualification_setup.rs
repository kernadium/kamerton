//! Explicit test-workflow inputs; no observer, verdict or optional-success behavior.

use std::{
    ffi::OsString,
    path::{Path, PathBuf},
};

pub(super) fn existing_file(value: Option<OsString>) -> Result<PathBuf, String> {
    let path = explicit_path(value)?;
    if !path.is_file() {
        return Err("explicit qualification input file is absent".into());
    }
    Ok(path)
}

pub(super) fn explicit_path(value: Option<OsString>) -> Result<PathBuf, String> {
    // Cargo executes tests from the package; input paths are repository-relative.
    // Path::join preserves an absolute locator instead of selecting a fallback.
    Ok(Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../..")
        .join(selected_path(value)?))
}

fn selected_path(value: Option<OsString>) -> Result<PathBuf, String> {
    value
        .filter(|value| !value.is_empty())
        .map(PathBuf::from)
        .ok_or_else(|| "explicit qualification setup path is required".into())
}

pub(super) fn run_owned_retention_path(
    value: Option<OsString>,
    scratch: Option<OsString>,
) -> Result<PathBuf, String> {
    let selected = selected_path(value)?;
    if selected.is_absolute() {
        return Ok(selected);
    }
    let scratch = selected_path(scratch)?;
    if !scratch.is_absolute() || !scratch.is_dir() {
        return Err("qualification requires an existing absolute run scratch directory".into());
    }
    if selected
        .components()
        .any(|part| matches!(part, std::path::Component::ParentDir))
    {
        return Err("qualification retention path leaves the run scratch directory".into());
    }
    Ok(scratch.join(selected))
}

#[cfg(feature = "qualification")]
pub(super) fn retention_directory(variable: &str) -> Result<PathBuf, String> {
    run_owned_retention_path(std::env::var_os(variable), std::env::var_os("TMPDIR"))
}

#[cfg(feature = "qualification")]
pub(super) fn interpreter() -> Result<PathBuf, String> {
    existing_file(std::env::var_os("KAMERTON_TEST_CANONICAL_INTERPRETER"))
}

#[cfg(feature = "qualification")]
pub(super) fn fresh_retention(variable: &str) -> Result<(), String> {
    let directory = retention_directory(variable)?;
    require_fresh_retention(&directory)?;
    eprintln!(
        "RUST_OPTIMIZED_QUALIFICATION_RETENTION {variable} {}",
        directory.display()
    );
    Ok(())
}

pub(super) fn require_fresh_retention(directory: &Path) -> Result<(), String> {
    std::fs::create_dir_all(directory).map_err(|error| error.to_string())?;
    if std::fs::read_dir(directory)
        .map_err(|error| error.to_string())?
        .next()
        .is_some()
    {
        return Err("qualification retention directory is not fresh".into());
    }
    Ok(())
}

#[cfg(feature = "qualification")]
pub(super) fn retained_optimizer_root() -> Result<PathBuf, String> {
    let path = retention_directory("KAMERTON_RUST_OPTIMIZED_OPTIMIZER_CAPTURE_DIR")?;
    if !path.is_dir() {
        return Err("explicit optimizer qualification input directory is absent".into());
    }
    Ok(path)
}
