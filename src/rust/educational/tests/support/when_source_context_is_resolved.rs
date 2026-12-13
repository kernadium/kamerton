//! Runner locators never authorize source claims or broadening the test process PATH.

use crate::{fixture::Fixture, source_context::resolve_git_executable};
use kamerton_contracts::v1::{ProtocolJsonValue, canonicalize_protocol_json};
use rstest::rstest;
use std::{error::Error, fs, path::Path};

fn receipt(
    path: &Path,
    julia: Option<&Path>,
    node: Option<&Path>,
    rust: Option<ProtocolJsonValue>,
) -> Result<Vec<u8>, Box<dyn Error>> {
    let mut members = vec![
        (
            "git_executable".into(),
            ProtocolJsonValue::String(path.to_str().ok_or("UTF-8 path")?.into()),
        ),
        (
            "schema".into(),
            ProtocolJsonValue::String("kamerton.coverage-test-tools/v1".into()),
        ),
    ];
    if let Some(julia) = julia {
        members.push((
            "julia_executable".into(),
            ProtocolJsonValue::String(julia.to_str().ok_or("UTF-8 path")?.into()),
        ));
    }
    if let Some(node) = node {
        members.push((
            "node_executable".into(),
            ProtocolJsonValue::String(node.to_str().ok_or("UTF-8 path")?.into()),
        ));
    }
    if let Some(rust) = rust {
        members.push(("rust".into(), rust));
    }
    Ok(canonicalize_protocol_json(&ProtocolJsonValue::Object(
        members.into(),
    ))?)
}

fn rust_tools(executable: &Path, home: &Path) -> Result<ProtocolJsonValue, Box<dyn Error>> {
    let mut members = Vec::new();
    for key in [
        "cargo_executable",
        "rustc_executable",
        "rustup_executable",
        "native_linker_executable",
        "native_ld_executable",
        "c_compiler_executable",
    ] {
        members.push((
            key.into(),
            ProtocolJsonValue::String(executable.to_str().ok_or("UTF-8 host")?.into()),
        ));
    }
    for key in ["cargo_home", "rustup_home"] {
        members.push((
            key.into(),
            ProtocolJsonValue::String(home.to_str().ok_or("UTF-8 home")?.into()),
        ));
    }
    members.push((
        "channel".into(),
        ProtocolJsonValue::String("nightly-2026-08-27".into()),
    ));
    Ok(ProtocolJsonValue::Object(members.into()))
}

fn rust_field(
    value: ProtocolJsonValue,
    key: &str,
    replacement: ProtocolJsonValue,
) -> Result<ProtocolJsonValue, Box<dyn Error>> {
    let ProtocolJsonValue::Object(members) = value else {
        return Err("Rust fixture object required".into());
    };
    let mut members = members.into_vec();
    let (_, value) = members
        .iter_mut()
        .find(|(name, _)| name.as_ref() == key)
        .ok_or("Rust fixture field required")?;
    *value = replacement;
    Ok(ProtocolJsonValue::Object(members.into()))
}

#[test]
fn should_retain_path_lookup_when_coverage_receipt_is_absent() -> Result<(), Box<dyn Error>> {
    // Given: ordinary development with no staged coverage test-tool receipt.
    let fixture = Fixture::new(false, None)?;
    // When: test setup resolves its Git command without changing the process environment.
    let executable = resolve_git_executable(&fixture.root.join("absent.json"))?;
    // Then: the original development PATH behavior remains explicit.
    assert_eq!(executable, Path::new("git"));
    Ok(())
}

#[rstest]
#[case::git_only(false, false, false)]
#[case::git_and_julia(true, false, false)]
#[case::git_and_node(false, true, false)]
#[case::git_and_rust(false, false, true)]
#[case::git_julia_node_and_rust(true, true, true)]
fn should_use_exact_absolute_host_when_coverage_receipt_is_valid(
    #[case] include_julia: bool,
    #[case] include_node: bool,
    #[case] include_rust: bool,
) -> Result<(), Box<dyn Error>> {
    // Given: a canonical receipt naming an existing canonical executable, independent of PATH.
    let fixture = Fixture::new(false, None)?;
    let executable = std::env::current_exe()?.canonicalize()?;
    let original_path = std::env::var_os("PATH");
    let rust = if include_rust {
        Some(rust_tools(&executable, &fixture.root.canonicalize()?)?)
    } else {
        None
    };
    let path = fixture.root.join("test-tools.json");
    fs::write(
        &path,
        receipt(
            &executable,
            include_julia.then_some(executable.as_path()),
            include_node.then_some(executable.as_path()),
            rust,
        )?,
    )?;
    // When: the existing closed receipt is resolved.
    let actual = resolve_git_executable(&path)?;
    // Then: the exact host is retained, not a PATH lookup or substitute.
    assert_eq!(actual, executable);
    assert_eq!(std::env::var_os("PATH"), original_path);
    Ok(())
}

#[rstest]
#[case::malformed("{")]
#[case::empty_object("{}")]
#[case::wrong_schema(r#"{"git_executable":"/usr/bin/git","schema":"wrong"}"#)]
#[case::unknown_member(
    r#"{"extra":null,"git_executable":"/usr/bin/git","schema":"kamerton.coverage-test-tools/v1"}"#
)]
#[case::duplicate_member(r#"{"git_executable":"/usr/bin/git","git_executable":"/usr/bin/git","schema":"kamerton.coverage-test-tools/v1"}"#)]
#[case::relative_host(r#"{"git_executable":"git","schema":"kamerton.coverage-test-tools/v1"}"#)]
#[case::wrong_type(r#"{"git_executable":false,"schema":"kamerton.coverage-test-tools/v1"}"#)]
#[case::wrong_julia_type(r#"{"git_executable":"/usr/bin/git","julia_executable":false,"schema":"kamerton.coverage-test-tools/v1"}"#)]
#[case::wrong_node_type(
    r#"{"git_executable":"/usr/bin/git","node_executable":false,"schema":"kamerton.coverage-test-tools/v1"}"#
)]
#[case::julia_only(
    r#"{"julia_executable":"/usr/bin/git","schema":"kamerton.coverage-test-tools/v1"}"#
)]
#[case::node_only(
    r#"{"node_executable":"/usr/bin/git","schema":"kamerton.coverage-test-tools/v1"}"#
)]
#[case::noncanonical("{}\n")]
fn should_fail_closed_when_present_coverage_receipt_is_malformed(
    #[case] bytes: &str,
) -> Result<(), Box<dyn Error>> {
    // Given: a present receipt with one malformed or unadmitted closed-field value.
    let fixture = Fixture::new(false, None)?;
    let path = fixture.root.join("test-tools.json");
    fs::write(&path, bytes)?;
    // When: test setup consumes that receipt.
    let result = resolve_git_executable(&path);
    // Then: it refuses instead of silently trying an ambient Git executable.
    assert!(result.is_err());
    Ok(())
}

#[rstest]
#[case::missing_host(false)]
#[case::directory_host(true)]
fn should_fail_closed_when_receipt_host_is_not_a_regular_executable(
    #[case] directory: bool,
    #[values("git", "julia", "node", "rust")] tool: &str,
) -> Result<(), Box<dyn Error>> {
    // Given: canonical receipt bytes naming an absent host or a directory.
    let fixture = Fixture::new(false, None)?;
    let host = fixture.root.join("host");
    if directory {
        fs::create_dir(&host)?;
    }
    let path = fixture.root.join("test-tools.json");
    let git = std::env::current_exe()?.canonicalize()?;
    let bytes = match tool {
        "git" => receipt(&host, None, None, None)?,
        "julia" => receipt(&git, Some(&host), None, None)?,
        "node" => receipt(&git, None, Some(&host), None)?,
        "rust" => {
            let rust = rust_field(
                rust_tools(&git, &fixture.root.canonicalize()?)?,
                "cargo_executable",
                ProtocolJsonValue::String(host.to_str().ok_or("UTF-8 host")?.into()),
            )?;
            receipt(&git, None, None, Some(rust))?
        }
        _ => return Err("unknown tool mutation".into()),
    };
    fs::write(&path, bytes)?;
    // When: the named host is validated.
    let result = resolve_git_executable(&path);
    // Then: a present but unusable tool binding never falls back to PATH.
    assert!(result.is_err());
    Ok(())
}

#[rstest]
#[case::not_object("not-object", "coverage Rust fixture locator is not an object")]
#[case::missing_field("missing", "coverage Rust fixture locator fields differ")]
#[case::unknown_field("unknown", "coverage Rust fixture locator fields differ")]
#[case::wrong_value_type("value-type", "coverage Rust fixture locator value is not a string")]
fn should_fail_closed_when_nested_rust_locator_schema_is_malformed(
    #[case] mutation: &str,
    #[case] expected: &str,
) -> Result<(), Box<dyn Error>> {
    // Given: a canonical receipt whose optional Rust object violates one closed-schema rule.
    let fixture = Fixture::new(false, None)?;
    let executable = std::env::current_exe()?.canonicalize()?;
    let ProtocolJsonValue::Object(members) =
        rust_tools(&executable, &fixture.root.canonicalize()?)?
    else {
        return Err("Rust fixture object required".into());
    };
    let mut members = members.into_vec();
    let rust = match mutation {
        "not-object" => ProtocolJsonValue::Null,
        "missing" => {
            members.pop().ok_or("Rust fixture field required")?;
            ProtocolJsonValue::Object(members.into())
        }
        "unknown" => {
            members[0].0 = "unknown".into();
            ProtocolJsonValue::Object(members.into())
        }
        "value-type" => {
            members[0].1 = ProtocolJsonValue::Null;
            ProtocolJsonValue::Object(members.into())
        }
        _ => return Err("unknown schema mutation".into()),
    };
    let path = fixture.root.join("test-tools.json");
    fs::write(&path, receipt(&executable, None, None, Some(rust))?)?;
    // When: the real receipt reader validates the complete optional Rust object.
    let Err(error) = resolve_git_executable(&path) else {
        return Err("malformed Rust locator admitted".into());
    };
    // Then: the precise nested guard refuses; no earlier top-level schema check hides it.
    assert_eq!(error.to_string(), expected);
    Ok(())
}

#[rstest]
#[case::empty_channel("channel", "")]
#[case::invalid_channel("channel", "nightly/unsafe")]
#[case::relative_executable("cargo_executable", "relative-cargo")]
#[case::relative_root("cargo_home", ".")]
fn should_fail_closed_when_nested_rust_locator_value_is_invalid(
    #[case] field: &str,
    #[case] replacement: &str,
) -> Result<(), Box<dyn Error>> {
    // Given: otherwise valid optional Rust hosts/roots with one invalid channel or path value.
    let fixture = Fixture::new(false, None)?;
    let executable = std::env::current_exe()?.canonicalize()?;
    let rust = rust_field(
        rust_tools(&executable, &fixture.root.canonicalize()?)?,
        field,
        ProtocolJsonValue::String(replacement.into()),
    )?;
    let path = fixture.root.join("test-tools.json");
    let bytes = receipt(&executable, None, None, Some(rust))?;
    fs::write(&path, &bytes)?;
    // When: the existing receipt consumer inspects rather than ignores that optional object.
    let result = resolve_git_executable(&path);
    // Then: it refuses without repairing the receipt or choosing a PATH fallback.
    assert!(result.is_err());
    assert_eq!(fs::read(path)?, bytes);
    Ok(())
}

// Requires POSIX symlink creation (std::os::unix::fs::symlink) on Unix targets.
#[cfg(unix)]
#[rstest]
#[case::file_root(false)]
#[case::symlink_root(true)]
fn should_fail_closed_when_nested_rust_home_is_not_a_canonical_directory(
    #[case] symlink_root: bool,
) -> Result<(), Box<dyn Error>> {
    use std::os::unix::fs::symlink;
    // Given: the optional Rust map names a file or an alias instead of its exact directory.
    let fixture = Fixture::new(false, None)?;
    let executable = std::env::current_exe()?.canonicalize()?;
    let home = fixture.root.join("unsafe-home");
    if symlink_root {
        symlink(fixture.root.canonicalize()?, &home)?;
    } else {
        fs::write(&home, b"not a directory")?;
    }
    let rust = rust_field(
        rust_tools(&executable, &fixture.root.canonicalize()?)?,
        "rustup_home",
        ProtocolJsonValue::String(home.to_str().ok_or("UTF-8 root")?.into()),
    )?;
    let path = fixture.root.join("test-tools.json");
    fs::write(&path, receipt(&executable, None, None, Some(rust))?)?;
    // When: the reader validates the actual filesystem kind and canonical root identity.
    let result = resolve_git_executable(&path);
    // Then: a malformed unrelated optional tool map never authorizes the Git locator.
    assert!(result.is_err());
    Ok(())
}

// Requires POSIX symlink creation and mode bits (std::os::unix::fs) on Unix targets.
#[cfg(unix)]
#[rstest]
#[case::symlink_receipt("symlink_receipt")]
#[case::dangling_receipt("dangling_receipt")]
#[case::symlink_host("symlink_host")]
#[case::nonexecutable_host("nonexecutable_host")]
fn should_fail_closed_when_present_receipt_or_host_is_unsafe(
    #[case] mutation: &str,
) -> Result<(), Box<dyn Error>> {
    use std::os::unix::fs::{PermissionsExt, symlink};
    // Given: a present receipt or executable with a forbidden filesystem identity.
    let fixture = Fixture::new(false, None)?;
    let executable = std::env::current_exe()?.canonicalize()?;
    let path = fixture.root.join("test-tools.json");
    let host = fixture.root.join("host");
    match mutation {
        "symlink_receipt" => {
            fs::write(&host, receipt(&executable, None, None, None)?)?;
            symlink(&host, &path)?;
        }
        "dangling_receipt" => symlink(&host, &path)?,
        "symlink_host" => {
            symlink(&executable, &host)?;
            fs::write(&path, receipt(&host, None, None, None)?)?;
        }
        "nonexecutable_host" => {
            fs::write(&host, b"not executable")?;
            fs::set_permissions(&host, fs::Permissions::from_mode(0o600))?;
            fs::write(&path, receipt(&host, None, None, None)?)?;
        }
        _ => return Err("unknown mutation".into()),
    }
    // When: the receipt and its exact host are inspected without changing PATH.
    let result = resolve_git_executable(&path);
    // Then: neither a symlink nor an unusable executable silently enables fallback.
    assert!(result.is_err());
    Ok(())
}
