//! Test-only temporary directory for publication cases, shared by the family's crate tests through
//! the `test-support` feature.
use std::{
    fs, io,
    path::{Path, PathBuf},
    process,
    sync::atomic::{AtomicU64, Ordering},
};
static TEST_DIRECTORY_SEQUENCE: AtomicU64 = AtomicU64::new(0);
/// One fresh temporary directory with an `outputs` folder, removed when dropped.
pub struct TestDirectory {
    path: PathBuf,
}

impl TestDirectory {
    /// Creates the directory and its `outputs` folder under the system temporary directory.
    ///
    /// # Errors
    /// Returns the I/O error of either creation.
    pub fn new() -> io::Result<Self> {
        let sequence = TEST_DIRECTORY_SEQUENCE.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "kamerton-rust-typed-publish-{}-{sequence}",
            process::id()
        ));
        fs::create_dir(&path)?;
        fs::create_dir(path.join("outputs"))?;
        Ok(Self { path })
    }

    /// Returns the directory's path.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TestDirectory {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}
