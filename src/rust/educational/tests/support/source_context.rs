//! Test-only consumption of the existing runner locator, not source or coverage authority.

use kamerton_contracts::v1::{ProtocolJsonValue, canonicalize_protocol_json};
use kamerton_educational::runner::RequestParseError;
use std::{
    error::Error,
    fs,
    io::ErrorKind,
    path::{Path, PathBuf},
};

pub(crate) fn parse_json(bytes: &[u8]) -> Result<ProtocolJsonValue, RequestParseError> {
    kamerton_contracts::v1::parse_json(bytes)
}

pub(crate) fn git_executable() -> Result<PathBuf, Box<dyn Error>> {
    resolve_git_executable(
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../build/coverage/tmp/test-tools.json"),
    )
}

pub(crate) fn resolve_git_executable(receipt: &Path) -> Result<PathBuf, Box<dyn Error>> {
    let metadata = match fs::symlink_metadata(receipt) {
        Ok(metadata) => metadata,
        Err(error) if error.kind() == ErrorKind::NotFound => return Ok("git".into()),
        Err(error) => return Err(error.into()),
    };
    if !metadata.is_file() || metadata.len() > 65_536 {
        return Err("coverage test-tools receipt is not a bounded regular file".into());
    }
    let bytes = fs::read(receipt)?;
    receipt_host(&bytes)
}

fn require_host(executable: &Path) -> Result<(), Box<dyn Error>> {
    require_executable(&require_path(executable, false)?)
}

fn require_path(executable: &Path, directory: bool) -> Result<fs::Metadata, Box<dyn Error>> {
    let metadata = fs::symlink_metadata(executable)?;
    let expected_kind = if directory {
        metadata.is_dir()
    } else {
        metadata.is_file()
    };
    if !executable.is_absolute() || executable.canonicalize()? != executable || !expected_kind {
        let message = if directory {
            "coverage tool root is not a canonical absolute directory"
        } else {
            "coverage tool host is not a canonical absolute regular file"
        };
        return Err(message.into());
    }
    Ok(metadata)
}

fn require_rust_tools(value: &ProtocolJsonValue) -> Result<(), Box<dyn Error>> {
    const FIELDS: &[&str] = &[
        "channel",
        "cargo_executable",
        "rustc_executable",
        "rustup_executable",
        "native_linker_executable",
        "native_ld_executable",
        "c_compiler_executable",
        "cargo_home",
        "rustup_home",
    ];
    let members = value
        .object_members()
        .ok_or("coverage Rust fixture locator is not an object")?;
    if members.len() != FIELDS.len() {
        return Err("coverage Rust fixture locator fields differ".into());
    }
    for (key, value) in members {
        if !FIELDS.contains(&key.as_ref()) {
            return Err("coverage Rust fixture locator fields differ".into());
        }
        let ProtocolJsonValue::String(value) = value else {
            return Err("coverage Rust fixture locator value is not a string".into());
        };
        require_rust_value(key, value)?;
    }
    Ok(())
}

fn require_rust_value(key: &str, value: &str) -> Result<(), Box<dyn Error>> {
    if value.is_empty() {
        return Err("coverage Rust fixture locator value is empty".into());
    }
    if key == "channel" {
        if !value
            .bytes()
            .all(|character| character.is_ascii_alphanumeric() || b"_.-".contains(&character))
        {
            return Err("coverage Rust fixture channel is invalid".into());
        }
    } else {
        let directory = key.ends_with("_home");
        let metadata = require_path(Path::new(value), directory)?;
        if !directory {
            require_executable(&metadata)?;
        }
    }
    Ok(())
}

fn receipt_host(bytes: &[u8]) -> Result<PathBuf, Box<dyn Error>> {
    let value = parse_json(bytes)?;
    if canonicalize_protocol_json(&value)? != bytes {
        return Err("coverage test-tools receipt is not canonical".into());
    }
    let members = value
        .object_members()
        .ok_or("coverage test-tools receipt is not an object")?;
    let Some(((schema_key, ProtocolJsonValue::String(schema)), hosts)) = members.split_last()
    else {
        return Err("coverage test-tools receipt fields differ".into());
    };
    const HOST_FIELDS: &[&str] = &["git_executable", "julia_executable", "node_executable"];
    if !(1..=HOST_FIELDS.len() + 1).contains(&hosts.len())
        || schema_key.as_ref() != "schema"
        || schema.as_ref() != "kamerton.coverage-test-tools/v1"
    {
        return Err("coverage test-tools receipt schema differs".into());
    }
    let mut git_host = None;
    for (key, value) in hosts {
        if key.as_ref() == "rust" {
            require_rust_tools(value)?;
            continue;
        }
        if !HOST_FIELDS.contains(&key.as_ref()) {
            return Err("coverage test-tools receipt fields differ".into());
        }
        let ProtocolJsonValue::String(path) = value else {
            return Err("coverage test-tools host is not a string".into());
        };
        let executable = PathBuf::from(path.as_ref());
        require_host(&executable)?;
        if key.as_ref() == "git_executable" {
            git_host = Some(executable);
        }
    }
    git_host.ok_or_else(|| "coverage Git host is absent".into())
}

fn require_executable(metadata: &fs::Metadata) -> Result<(), Box<dyn Error>> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if metadata.permissions().mode() & 0o111 == 0 {
            return Err("coverage tool host is not executable".into());
        }
    }
    #[cfg(not(unix))]
    let _ = metadata;
    Ok(())
}
