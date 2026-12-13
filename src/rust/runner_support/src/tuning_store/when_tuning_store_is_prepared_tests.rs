//! The declared tuning root is used when a store is named and refused when it is unusable.

use super::*;
use rstest::rstest;
use std::{
    cell::RefCell,
    error::Error,
    ffi::OsString,
    sync::atomic::{AtomicU64, Ordering},
};

static SCRATCH_SEQUENCE: AtomicU64 = AtomicU64::new(0);
const ROOT_NAME: &str = "library-autotune";

/// A fresh directory under the system temporary directory, removed when dropped.
struct Scratch {
    path: PathBuf,
}

impl Scratch {
    fn new() -> io::Result<Self> {
        let sequence = SCRATCH_SEQUENCE.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "kamerton-rust-tuning-store-{}-{sequence}",
            std::process::id()
        ));
        fs::create_dir(&path)?;
        Ok(Self { path })
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

#[test]
fn should_hand_the_library_the_declared_root_when_a_store_is_named() -> Result<(), Box<dyn Error>> {
    // Given: a named store that does not hold the declared root yet.
    let scratch = Scratch::new()?;
    let store = scratch.path.join("store");
    let installed = RefCell::new(None);
    // When: the engine configures its library through the shared preparation.
    let configured = configure_declared_tuning_root(Some(store.as_os_str()), ROOT_NAME, |root| {
        *installed.borrow_mut() = Some(root.to_path_buf());
        true
    })?;
    // Then: the library receives the created root inside the store, and nothing else.
    let expected = store.join(ROOT_NAME);
    assert_eq!(configured.as_ref(), Some(&expected));
    assert_eq!(installed.into_inner(), Some(expected.clone()));
    assert!(fs::symlink_metadata(&expected)?.is_dir());
    assert_eq!(fs::read_dir(&expected)?.count(), 0);
    Ok(())
}

#[rstest]
#[case::unset(None)]
#[case::empty(Some(OsString::new()))]
fn should_leave_the_library_default_when_no_store_is_named(
    #[case] store: Option<OsString>,
) -> Result<(), Box<dyn Error>> {
    // Given: a process launched without a tuning store.
    let mut called = false;
    // When: the engine asks for its declared root.
    let configured = configure_declared_tuning_root(store.as_deref(), ROOT_NAME, |_| {
        called = true;
        true
    })?;
    // Then: no root is prepared and the library is not reconfigured.
    assert_eq!(configured, None);
    assert!(!called);
    Ok(())
}

/// One unusable store layout, built inside a fresh scratch directory.
#[derive(Clone, Copy, Debug)]
enum UnusableStore {
    Relative,
    ClimbingAncestor,
    SymlinkedStore,
    RootIsAFile,
    RootIsASymlink,
}

impl UnusableStore {
    fn build(self, scratch: &Path) -> io::Result<PathBuf> {
        Ok(match self {
            Self::Relative => PathBuf::from("relative/store"),
            Self::ClimbingAncestor => scratch.join("store/../elsewhere"),
            Self::SymlinkedStore => {
                fs::create_dir(scratch.join("target"))?;
                std::os::unix::fs::symlink(scratch.join("target"), scratch.join("store"))?;
                scratch.join("store")
            }
            Self::RootIsAFile => {
                fs::create_dir(scratch.join("store"))?;
                fs::write(scratch.join("store").join(ROOT_NAME), b"not a directory")?;
                scratch.join("store")
            }
            Self::RootIsASymlink => {
                fs::create_dir_all(scratch.join("store"))?;
                fs::create_dir(scratch.join("elsewhere"))?;
                std::os::unix::fs::symlink(
                    scratch.join("elsewhere"),
                    scratch.join("store").join(ROOT_NAME),
                )?;
                scratch.join("store")
            }
        })
    }

    fn matches(self, error: &TuningStoreError) -> bool {
        matches!(
            (self, error),
            (
                Self::Relative | Self::ClimbingAncestor,
                TuningStoreError::NotAbsolute(_)
            ) | (Self::SymlinkedStore, TuningStoreError::SymlinkComponent(_))
                | (Self::RootIsAFile, TuningStoreError::Unusable { .. })
                | (Self::RootIsASymlink, TuningStoreError::NotDirectory(_))
        )
    }
}

#[rstest]
#[case::relative(UnusableStore::Relative)]
#[case::climbing_ancestor(UnusableStore::ClimbingAncestor)]
#[case::symlinked_store(UnusableStore::SymlinkedStore)]
#[case::root_is_a_file(UnusableStore::RootIsAFile)]
#[case::root_is_a_symlink(UnusableStore::RootIsASymlink)]
fn should_refuse_without_reaching_the_library_when_the_named_store_is_unusable(
    #[case] layout: UnusableStore,
) -> Result<(), Box<dyn Error>> {
    // Given: a named store the harness could not hash as the route's declared root.
    let scratch = Scratch::new()?;
    let store = layout.build(&scratch.path)?;
    let mut called = false;
    // When: the engine asks for its declared root.
    let outcome = configure_declared_tuning_root(Some(store.as_os_str()), ROOT_NAME, |_| {
        called = true;
        true
    });
    // Then: the process is refused for that reason and the library keeps no other location.
    let Err(error) = outcome else {
        return Err(format!("{layout:?} store was accepted").into());
    };
    assert!(layout.matches(&error), "{layout:?} refused as {error}");
    assert!(!called);
    Ok(())
}

#[test]
fn should_refuse_when_the_library_already_keeps_its_choices_elsewhere() -> Result<(), Box<dyn Error>>
{
    // Given: a usable store and a library whose configuration was loaded before this call.
    let scratch = Scratch::new()?;
    let store = scratch.path.join("store");
    // When: the library reports that it cannot move to the declared root.
    let outcome = configure_declared_tuning_root(Some(store.as_os_str()), ROOT_NAME, |_| false);
    // Then: the process is refused instead of tuning into the library's earlier location.
    assert!(matches!(
        outcome,
        Err(TuningStoreError::LibraryConfiguredElsewhere(root)) if root == store.join(ROOT_NAME)
    ));
    Ok(())
}
