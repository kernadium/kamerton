//! Closed Rust producer metadata representation; engine identity and admission stay local.

use kamerton_contracts::v1::ProtocolJsonValue;
use kamerton_cryptography::is_lowercase_sha256_hex;

#[cfg(test)]
mod when_producer_shape_is_decoded_tests;

/// One explicit file identity, never read or replaced with ambient current-process facts.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SnapshotProducerFile {
    /// Producer-declared path; the engine checks the selected package/executable path.
    pub path: Box<str>,
    /// Authenticated lowercase content identity.
    pub sha256: Box<str>,
}

/// One explicitly named captured compiler/runtime package version.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SnapshotProducerToolchainEntry {
    /// Package/compiler name, interpreted by the engine consumer.
    pub name: Box<str>,
    /// Nonempty captured version; no ambient lookup or current-version substitution.
    pub version: Box<str>,
}

/// Complete metadata shape shared by Rust consumers. Shape validity is not producer authority.
#[derive(Clone, Debug, PartialEq)]
pub struct SnapshotProducerRecord {
    /// Closed four-field implementation value; consumer selects its engine and registration state.
    pub implementation: ProtocolJsonValue,
    /// Explicit nonzero Git commit identity.
    pub commit: Option<Box<str>>,
    /// Explicit nonzero Git tree identity.
    pub tree: Box<str>,
    /// Declared source roots, checked against the consumer-owned inventory.
    pub roots: Box<[Box<str>]>,
    /// Declared names and nonempty versions, checked against selected packages by the consumer.
    pub toolchain: Box<[SnapshotProducerToolchainEntry]>,
    /// Sole lock file identity.
    pub dependency_lock: SnapshotProducerFile,
    /// Sole executed artifact identity.
    pub build_artifact: SnapshotProducerFile,
}

impl SnapshotProducerRecord {
    /// Validates closed field types and source/file identities without selecting an engine.
    ///
    /// # Errors
    /// Rejects malformed producer representation. Callers own all semantic comparisons.
    pub fn decode(value: &ProtocolJsonValue) -> Result<Self, &'static str> {
        closed(
            value,
            &[
                "implementation",
                "source",
                "toolchain",
                "dependency_locks",
                "build_artifacts",
            ],
        )?;
        let implementation = member(value, "implementation")?;
        implementation_shape(implementation)?;
        let source = member(value, "source")?;
        if !crate::is_source_record(source) {
            return Err("producer source representation invalid");
        }
        closed(source, &["commit", "tree", "roots"])?;
        let commit = match member(source, "commit")? {
            ProtocolJsonValue::Null => None,
            ProtocolJsonValue::String(value) if crate::is_git_source_identity(value) => {
                Some(value.clone())
            }
            _ => return Err("producer public commit identity invalid"),
        };
        let tree = text(source, "tree")?;
        if !crate::is_git_source_identity(tree) {
            return Err("producer Git identity invalid");
        }
        let ProtocolJsonValue::Array(roots) = member(source, "roots")? else {
            return Err("producer source roots must be an array");
        };
        let roots = roots
            .iter()
            .map(|value| match value {
                ProtocolJsonValue::String(root) => Ok(root.clone()),
                _ => Err("producer source roots must be strings"),
            })
            .collect::<Result<Box<[_]>, _>>()?;
        Ok(Self {
            implementation: implementation.clone(),
            commit,
            tree: tree.into(),
            roots,
            toolchain: toolchain(member(value, "toolchain")?)?,
            dependency_lock: file(member(value, "dependency_locks")?)?,
            build_artifact: file(member(value, "build_artifacts")?)?,
        })
    }
}

fn implementation_shape(value: &ProtocolJsonValue) -> Result<(), &'static str> {
    closed(
        value,
        &["projection_id", "family_id", "engine_id", "registered"],
    )?;
    text(value, "projection_id")?;
    text(value, "family_id")?;
    if !matches!(
        member(value, "engine_id")?,
        ProtocolJsonValue::Null | ProtocolJsonValue::String(_)
    ) || !matches!(member(value, "registered")?, ProtocolJsonValue::Boolean(_))
    {
        return Err("producer implementation field type differs");
    }
    Ok(())
}

fn toolchain(
    value: &ProtocolJsonValue,
) -> Result<Box<[SnapshotProducerToolchainEntry]>, &'static str> {
    let ProtocolJsonValue::Array(rows) = value else {
        return Err("producer toolchain is not an array");
    };
    rows.iter()
        .map(|row| {
            closed(row, &["name", "version"])?;
            let version = text(row, "version")?;
            if version.is_empty() {
                return Err("producer toolchain identity invalid");
            }
            Ok(SnapshotProducerToolchainEntry {
                name: text(row, "name")?.into(),
                version: version.into(),
            })
        })
        .collect()
}

fn file(value: &ProtocolJsonValue) -> Result<SnapshotProducerFile, &'static str> {
    closed(value, &["files", "absence_reason"])?;
    let ProtocolJsonValue::Array(files) = member(value, "files")? else {
        return Err("producer file inventory is not an array");
    };
    if files.len() != 1 || member(value, "absence_reason")? != &ProtocolJsonValue::Null {
        return Err("producer file identity absent");
    }
    closed(&files[0], &["path", "sha256"])?;
    let sha = text(&files[0], "sha256")?;
    if !is_lowercase_sha256_hex(sha) {
        return Err("producer file digest invalid");
    }
    Ok(SnapshotProducerFile {
        path: text(&files[0], "path")?.into(),
        sha256: sha.into(),
    })
}

fn member<'a>(
    value: &'a ProtocolJsonValue,
    name: &str,
) -> Result<&'a ProtocolJsonValue, &'static str> {
    value
        .object_members()
        .and_then(|fields| fields.iter().find(|(key, _)| key.as_ref() == name))
        .map(|(_, value)| value)
        .ok_or("producer member absent")
}
fn text<'a>(value: &'a ProtocolJsonValue, name: &str) -> Result<&'a str, &'static str> {
    match member(value, name)? {
        ProtocolJsonValue::String(text) => Ok(text),
        _ => Err("producer string field type differs"),
    }
}
fn closed(value: &ProtocolJsonValue, names: &[&str]) -> Result<(), &'static str> {
    if value.object_members().map(<[_]>::len) != Some(names.len())
        || names.iter().any(|name| member(value, name).is_err())
    {
        return Err("producer object fields differ");
    }
    Ok(())
}
