//! Exact, local-only identity check for the installed Rust native LLVM build prerequisite.

use std::path::{Path, PathBuf};
use tracel_llvm_bundler::{build_support::checksums, config};

// Retained upstream v23.1.0-4 linux-x64 archive and checksum sidecar, plus its
// defined regular-file content set. Changing any identity requires retaining
// and checking the replacement dependency evidence; these are not tuning knobs.
const ARCHIVE_SHA256: &str = "c394bb1b10ac785f16d3d92d688a9343ba869f720e9cf9ca3f1abf2f401f165f";
const SIDECAR_SHA256: &str = "57780b96c702d2ac595c52da61961549450648b8d18f5b81b7a1d06afa83682d";
const CONTENT_SHA256: &str = "d1b44f818d17fd882d938a625017b31234fc8b726c190b2a5c324e2be3551bbf";
// Upstream creates its empty installation sentinel AFTER checking CONTENT_SHA256.
// This separately retained identity covers exactly that content plus the empty
// sentinel, using the same upstream tree-hash function (no mutable omission).
const INSTALLED_SHA256: &str = "88ce4c85783ee1e0e7e27ecdde0d6487f875ccff3922717ad081ef4d928ed383";

pub(crate) fn verify() -> Result<(), Box<dyn std::error::Error>> {
    println!("cargo::rerun-if-env-changed=XDG_DATA_HOME");
    println!("cargo::rerun-if-env-changed=KAMERTON_LLVM_BUNDLE_CACHE");
    if std::env::var("HOST")? != "x86_64-unknown-linux-gnu" {
        return Err("Rust native has no retained LLVM bundle identity for this build host".into());
    }
    let environment = config::Environment::current();
    let data = std::env::var_os("XDG_DATA_HOME")
        .map(PathBuf::from)
        .filter(|path| path.is_absolute())
        .ok_or("Rust native LLVM requires an explicit absolute XDG_DATA_HOME")?;
    let (archive, sidecar) = match std::env::var_os("KAMERTON_LLVM_BUNDLE_CACHE") {
        Some(cache) => {
            let cache = PathBuf::from(cache);
            if !cache.is_absolute() {
                return Err("Rust native LLVM artifact cache override must be absolute".into());
            }
            (
                cache.join("tracel-llvm-23.1.0-4-linux-x64.tar.xz"),
                cache.join("tracel-llvm-23.1.0-4-linux-x64.checksums.json"),
            )
        }
        None => return Err("Rust native LLVM requires an explicit artifact cache setting".into()),
    };
    verify_file(&archive, ARCHIVE_SHA256)?;
    verify_file(&sidecar, SIDECAR_SHA256)?;
    let prefix = config::llvm_path()?;
    if prefix != data.join("tracel/tracel-llvm-23.1.0-4") {
        return Err("Rust native LLVM configured data root differs from bundler resolution".into());
    }
    println!("cargo::rerun-if-changed={}", prefix.display());
    if !prefix.is_dir() {
        return Err(
            "Rust native pinned local LLVM prefix is absent; see src/rust/cubecl/LLVM-BUNDLE.md"
                .into(),
        );
    }
    let sentinel = environment.sentinel_path(&prefix);
    let expected = if sentinel.exists() {
        if std::fs::metadata(&sentinel)?.len() != 0 {
            return Err("Rust native local LLVM installation sentinel is not empty".into());
        }
        INSTALLED_SHA256
    } else {
        CONTENT_SHA256
    };
    if checksums::sha256_tree_content_hex(&prefix)? != expected {
        return Err("Rust native pinned local LLVM prefix identity mismatch".into());
    }
    Ok(())
}

fn verify_file(path: &Path, expected: &str) -> Result<(), Box<dyn std::error::Error>> {
    println!("cargo::rerun-if-changed={}", path.display());
    if !path.is_file() || checksums::sha256_file_hex(path)? != expected {
        return Err(format!(
            "Rust native pinned local LLVM artifact absent or mismatched: {}",
            path.display()
        )
        .into());
    }
    Ok(())
}
