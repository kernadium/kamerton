//! Standalone Cargo build entry point shared by the Rust engine crates.
//!
//! Each invocation observes that engine's Cargo-selected compiler and target, not ambient runtime
//! tools. It emits the existing identity variables without selecting a backend or source revision.

/// Bind the executing compiler version to the current build.
pub(crate) fn main() -> Result<(), Box<dyn std::error::Error>> {
    let source = std::path::Path::new(&std::env::var("CARGO_MANIFEST_DIR")?)
        .join("../runner_support/build_support/rustc_identity.rs");
    println!("cargo::rerun-if-changed={}", source.display());
    source_placeholder()?;
    let target = std::env::var("TARGET")?;
    println!("cargo::rustc-env=KAMERTON_RUST_TARGET_TRIPLE={target}");
    let compiler = std::process::Command::new(std::env::var("RUSTC")?)
        .arg("--version")
        .output()?;
    if !compiler.status.success() {
        return Err("compiler version query failed".into());
    }
    let version = String::from_utf8(compiler.stdout)?;
    println!(
        "cargo::rustc-env=KAMERTON_RUST_COMPILER_VERSION={}",
        version.trim()
    );
    Ok(())
}

/// Creates only an unbound development placeholder; the registered builder embeds verified data.
pub(crate) fn source_placeholder() -> Result<(), Box<dyn std::error::Error>> {
    const PHASE: &str = "KAMERTON_RUST_SOURCE_PHASE";
    println!("cargo::rerun-if-env-changed={PHASE}");
    let path = std::path::Path::new(&std::env::var("OUT_DIR")?).join("source-binding.json");
    if std::env::var(PHASE).as_deref() != Ok("verified-builder") || !path.exists() {
        std::fs::write(path, b"null")?;
    }
    Ok(())
}
