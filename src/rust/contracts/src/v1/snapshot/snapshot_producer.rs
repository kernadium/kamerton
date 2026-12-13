//! Backend-free snapshot producer metadata projection from explicit captured facts.

use super::{
    ProtocolJsonValue,
    snapshot_json::{array, object, string},
};

/// Already admitted facts supplied by the engine that actually executed the producer.
///
/// This DTO neither discovers source facts nor selects an engine, executable, roots or packages.
pub struct SnapshotProducerValues<'facts> {
    /// Engine-owned closed implementation identity.
    pub implementation: ProtocolJsonValue,
    /// Orchestrator-supplied exact source commit.
    pub commit: Option<&'facts str>,
    /// Orchestrator-supplied exact source tree.
    pub tree: &'facts str,
    /// Engine-selected ordered source-root inventory.
    pub roots: &'facts [&'facts str],
    /// Complete engine-selected compiler/runtime package identities.
    pub toolchain: ProtocolJsonValue,
    /// Digest of the exact Cargo lock embedded by the producer build.
    pub lock_sha256: &'facts str,
    /// Engine-admitted shipped executable name.
    pub executable: &'facts str,
    /// Digest of the actual running executable.
    pub executable_sha256: &'facts str,
}

/// Projects the closed producer object without introducing or interpreting authority.
#[must_use]
pub fn project_snapshot_producer(values: SnapshotProducerValues<'_>) -> ProtocolJsonValue {
    object(vec![
        ("implementation", values.implementation),
        (
            "source",
            object(vec![
                (
                    "commit",
                    values.commit.map_or(ProtocolJsonValue::Null, string),
                ),
                ("tree", string(values.tree)),
                ("roots", array(values.roots.iter().map(string))),
            ]),
        ),
        ("toolchain", values.toolchain),
        (
            "dependency_locks",
            files("src/rust/Cargo.lock", values.lock_sha256),
        ),
        (
            "build_artifacts",
            files(values.executable, values.executable_sha256),
        ),
    ])
}

/// Projects Cargo-locked runtime packages and the build-captured compiler, sorted by name.
///
/// # Errors
/// Refuses non-UTF8 lock bytes or any requested package not present exactly once. The caller owns
/// the package selection and error classification; this never queries a runtime tool or network.
pub fn locked_rust_toolchain(
    lock: &[u8],
    compiler: &str,
    packages: &[&str],
) -> Result<ProtocolJsonValue, &'static str> {
    let lock = std::str::from_utf8(lock).map_err(|_| "Cargo lock is not UTF-8")?;
    let mut rows = Vec::with_capacity(packages.len() + 1);
    for package in packages {
        rows.push((
            (*package).to_owned(),
            locked_version(lock, package)?.to_owned(),
        ));
    }
    rows.push(("rustc".to_owned(), compiler.to_owned()));
    rows.sort_unstable();
    Ok(array(rows.iter().map(|(name, version)| {
        object(vec![("name", string(name)), ("version", string(version))])
    })))
}

fn locked_version<'lock>(lock: &'lock str, package: &str) -> Result<&'lock str, &'static str> {
    let name = format!("name = \"{package}\"");
    let mut versions = lock.split("[[package]]").filter_map(|entry| {
        let mut lines = entry
            .lines()
            .map(str::trim)
            .skip_while(|line| line.is_empty());
        (lines.next() == Some(name.as_str()))
            .then(|| lines.next())
            .flatten()
            .and_then(|line| line.strip_prefix("version = \""))
            .and_then(|line| line.strip_suffix('"'))
    });
    match (versions.next(), versions.next()) {
        (Some(version), None) => Ok(version),
        _ => Err("runtime package is not locked exactly once"),
    }
}

fn files(path: &str, sha256: &str) -> ProtocolJsonValue {
    object(vec![
        (
            "files",
            array([object(vec![
                ("path", string(path)),
                ("sha256", string(sha256)),
            ])]),
        ),
        ("absence_reason", ProtocolJsonValue::Null),
    ])
}

#[cfg(test)]
mod when_explicit_snapshot_producer_is_projected_tests {
    use super::{SnapshotProducerValues, locked_rust_toolchain, project_snapshot_producer};
    use crate::v1::{
        parse_json,
        snapshot_json::{array, object, string},
    };
    use std::error::Error;

    const LOCK: &[u8] = b"version = 4\n[[package]]\nname = \"zeta\"\nversion = \"1.2.3\"\n[[package]]\nname = \"alpha\"\nversion = \"4.5.6\"\n";

    #[test]
    fn should_project_only_explicit_locked_packages_and_captured_compiler()
    -> Result<(), Box<dyn Error>> {
        // Given: a lock whose package order differs from the selected sorted output.
        let expected = parse_json(br#"[{"name":"alpha","version":"4.5.6"},{"name":"rustc","version":"rustc captured"},{"name":"zeta","version":"1.2.3"}]"#)?;
        // When: locked-package projection reads only selected explicit compiler/package inputs.
        // Then: versions are sorted and absent/duplicate/nonUTF8 inputs refuse.
        assert_eq!(
            locked_rust_toolchain(LOCK, "rustc captured", &["zeta", "alpha"]),
            Ok(expected)
        );
        assert!(locked_rust_toolchain(LOCK, "captured", &["absent"]).is_err());
        assert!(locked_rust_toolchain(&[LOCK, LOCK].concat(), "captured", &["alpha"]).is_err());
        assert!(locked_rust_toolchain(&[255], "captured", &[]).is_err());
        Ok(())
    }

    #[test]
    fn should_preserve_closed_producer_values_without_discovering_or_selecting_authority() {
        // Given: deliberately explicit fixture facts, not an attestation about this test process.
        let implementation = object(vec![("fixture", string("caller selected"))]);
        let toolchain = array([]);
        // When: the value-only projection receives these supplied facts.
        let actual = project_snapshot_producer(SnapshotProducerValues {
            implementation: implementation.clone(),
            commit: Some("commit"),
            tree: "tree",
            roots: &["root"],
            toolchain: toolchain.clone(),
            lock_sha256: "lock",
            executable: "binary",
            executable_sha256: "bytes",
        });
        // Then: projection introduces no ambient source, package or implementation choices.
        let files = |path: &str, sha: &str| {
            object(vec![
                (
                    "files",
                    array([object(vec![
                        ("path", string(path)),
                        ("sha256", string(sha)),
                    ])]),
                ),
                ("absence_reason", crate::v1::ProtocolJsonValue::Null),
            ])
        };
        assert_eq!(
            actual,
            object(vec![
                ("implementation", implementation),
                (
                    "source",
                    object(vec![
                        ("commit", string("commit")),
                        ("tree", string("tree")),
                        ("roots", array([string("root")]))
                    ])
                ),
                ("toolchain", toolchain),
                ("dependency_locks", files("src/rust/Cargo.lock", "lock")),
                ("build_artifacts", files("binary", "bytes")),
            ])
        );
    }
}
