//! The harness-named tuning store where an engine keeps its saved tuning choices.
//!
//! The benchmark harness names one store, `KAMERTON_TUNING_STORE`, identically for a route's
//! checked and timed runs, and hashes the files under the roots that route declares in
//! `benchmarks/tuning-choice-roots.json`. An engine whose library keeps persistent tuning choices
//! prepares its declared root here and hands it to its own callback, which points the library at
//! it. A store that is named but unusable refuses the process: the library's default location
//! would keep the choices outside the harness's view, which is exactly what the declaration
//! exists to prevent. With no store named, the library keeps its own default location.

use std::{
    ffi::OsStr,
    fmt, fs, io,
    path::{Component, Path, PathBuf},
};

/// The environment variable naming the tuning store; the harness reads the same name.
pub const TUNING_STORE_VARIABLE: &str = "KAMERTON_TUNING_STORE";

/// The named tuning store, or its declared root, cannot hold this process's tuning choices.
#[derive(Debug)]
pub enum TuningStoreError {
    /// The store is relative or climbs with `..`, so it could name another directory per run.
    NotAbsolute(PathBuf),
    /// The store or one of its ancestors is a symbolic link the harness would refuse to hash.
    SymlinkComponent(PathBuf),
    /// The declared root exists as something other than a directory.
    NotDirectory(PathBuf),
    /// The declared root could not be created, inspected or written.
    Unusable {
        /// The directory that failed.
        path: PathBuf,
        /// The operating-system failure.
        source: io::Error,
    },
    /// The library had already loaded a configuration that keeps its choices elsewhere.
    LibraryConfiguredElsewhere(PathBuf),
}

impl fmt::Display for TuningStoreError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotAbsolute(path) => write!(
                formatter,
                "{TUNING_STORE_VARIABLE} must be an absolute path without '..': {}",
                path.display()
            ),
            Self::SymlinkComponent(path) => write!(
                formatter,
                "{TUNING_STORE_VARIABLE} has a symbolic-link component: {}",
                path.display()
            ),
            Self::NotDirectory(path) => {
                write!(
                    formatter,
                    "tuning root is not a directory: {}",
                    path.display()
                )
            }
            Self::Unusable { path, source } => {
                write!(
                    formatter,
                    "tuning root {} is unusable: {source}",
                    path.display()
                )
            }
            Self::LibraryConfiguredElsewhere(path) => write!(
                formatter,
                "the tuning library was configured before its choices could be kept in {}",
                path.display()
            ),
        }
    }
}

impl std::error::Error for TuningStoreError {}

/// Prepares the declared root and lets the engine point its library at it.
///
/// `store` is the value of [`TUNING_STORE_VARIABLE`]; unset or empty means no store is named and
/// `install` is not called. `install` receives `<store>/<root_name>` once that directory exists
/// and is writable, and returns whether the library now keeps its choices there.
///
/// # Errors
/// Refuses the store or root as described by [`prepare_declared_tuning_root`], and refuses with
/// [`TuningStoreError::LibraryConfiguredElsewhere`] when `install` reports another location.
pub fn configure_declared_tuning_root(
    store: Option<&OsStr>,
    root_name: &str,
    install: impl FnOnce(&Path) -> bool,
) -> Result<Option<PathBuf>, TuningStoreError> {
    let Some(root) = prepare_declared_tuning_root(store, root_name)? else {
        return Ok(None);
    };
    if install(&root) {
        Ok(Some(root))
    } else {
        Err(TuningStoreError::LibraryConfiguredElsewhere(root))
    }
}

/// Returns `<store>/<root_name>`, created and proven writable, or `None` with no store named.
///
/// The store rules are the harness's own (`tuning_store` in `same_computation.py`): absolute,
/// without `..`, and with no symbolic link in the store or any ancestor.
///
/// # Errors
/// Refuses a relative or climbing store, a symbolic-link component, a root that is not a
/// directory, and a root that cannot be created or written.
pub fn prepare_declared_tuning_root(
    store: Option<&OsStr>,
    root_name: &str,
) -> Result<Option<PathBuf>, TuningStoreError> {
    let Some(store) = store.filter(|value| !value.is_empty()).map(Path::new) else {
        return Ok(None);
    };
    if !store.is_absolute()
        || store
            .components()
            .any(|component| component == Component::ParentDir)
    {
        return Err(TuningStoreError::NotAbsolute(store.to_path_buf()));
    }
    refuse_symlink_components(store)?;
    let root = store.join(root_name);
    let unusable = |source| TuningStoreError::Unusable {
        path: root.clone(),
        source,
    };
    fs::create_dir_all(&root).map_err(unusable)?;
    if !fs::symlink_metadata(&root).map_err(unusable)?.is_dir() {
        return Err(TuningStoreError::NotDirectory(root));
    }
    prove_writable(&root).map_err(unusable)?;
    Ok(Some(root))
}

fn refuse_symlink_components(store: &Path) -> Result<(), TuningStoreError> {
    for ancestor in store.ancestors() {
        match fs::symlink_metadata(ancestor) {
            Ok(metadata) if metadata.file_type().is_symlink() => {
                return Err(TuningStoreError::SymlinkComponent(ancestor.to_path_buf()));
            }
            // A missing part is created below as a plain directory.
            Ok(_) => {}
            Err(error) if error.kind() == io::ErrorKind::NotFound => {}
            Err(source) => {
                return Err(TuningStoreError::Unusable {
                    path: ancestor.to_path_buf(),
                    source,
                });
            }
        }
    }
    Ok(())
}

/// Creates and removes one probe file, because a library that cannot write its store degrades to
/// a read-only or in-memory cache without saying so.
fn prove_writable(root: &Path) -> io::Result<()> {
    let probe = root.join(format!(".kamerton-write-probe-{}", std::process::id()));
    fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&probe)?;
    fs::remove_file(probe)
}

#[cfg(test)]
mod when_tuning_store_is_prepared_tests;
