//! Read-only exact CAS authentication. Callers own inventories, routes and evidence policy.

use std::ffi::OsStr;
use std::path::{Path, PathBuf};

use kamerton_contracts::v1::{ProtocolJsonValue, canonicalize_protocol_json, parse_json};
use kamerton_cryptography::{is_lowercase_sha256_hex, sha256_hex};

/// Locates current answer data while keeping logical references and source registries unchanged.
///
/// # Errors
/// Refuses foreign stores, missing data and nonabsolute or symlinked explicit placement.
pub fn answer_directory(repository: &Path, logical_root: &str) -> Result<PathBuf, String> {
    answer_directory_for_root(
        repository,
        logical_root,
        std::env::var_os("KAMERTON_ANSWERS_ROOT").as_deref(),
    )
}

fn answer_directory_for_root(
    repository: &Path,
    logical_root: &str,
    configured_root: Option<&OsStr>,
) -> Result<PathBuf, String> {
    if !matches!(
        logical_root,
        "docs/evidence/goldens/v1" | "docs/evidence/goldens/tolerance-calibration"
    ) {
        return Err("answer directory is outside the current answer stores".into());
    }
    let root = if let Some(configured) = configured_root {
        let root = PathBuf::from(configured);
        if !root.is_absolute() || root.canonicalize().map_err(|error| error.to_string())? != root {
            return Err(
                "KAMERTON_ANSWERS_ROOT must be an absolute directory without symlinks".into(),
            );
        }
        root
    } else {
        repository
            .canonicalize()
            .map_err(|error| error.to_string())?
    };
    let directory = root.join(logical_root);
    if directory
        .canonicalize()
        .map_err(|error| error.to_string())?
        != directory
        || !directory.is_dir()
    {
        return Err("answer directory must be a regular directory without symlinks".into());
    }
    Ok(directory)
}

/// Reads the build-consumed selftest inventory without choosing an engine route or running math.
///
/// # Errors
/// Refuses noncanonical data, absent generation metadata or incompatible consumed meanings.
pub fn read_selftest_inventory(bytes: &[u8], engine: &str) -> Result<ProtocolJsonValue, String> {
    // Inventory admission owns the canonicality check and its actionable diagnostic.
    let document = parse_json(bytes).map_err(|error| error.to_string())?;
    if canonicalize_protocol_json(&document).map_err(|error| error.to_string())? != bytes {
        return Err("build fixture inventory is not canonical; Why: declaration bytes must have one representation; Fix: regenerate the current selftest fixtures".into());
    }
    let generation = retained_field(&document, "generation_identity")
        .map_err(|_| "fixture generation identity absent; Why: consumed meanings cannot be checked; Fix: regenerate the current selftest fixtures")?;
    kamerton_contracts::v1::snapshot_decisions::verify_generation_identity(generation, engine)?;
    Ok(document)
}

/// Reads, never computes, an expected artifact from the current golden suite by case and role.
///
/// # Errors
/// Refuses missing/duplicate case roles, escaped paths or reference/content identity mismatches.
pub fn read_current_golden_artifact(
    repository: &Path,
    roster: &str,
    mode: &str,
    role: &str,
) -> Result<Vec<u8>, String> {
    let reference = read_current_golden_case(repository, roster, mode)?;
    let objects = answer_directory(repository, "docs/evidence/goldens/v1")?;
    let manifest = retained_json(&read_retained_cas_reference(&objects, &reference)?)?;
    let selected = retained_array(retained_field(&manifest, "artifacts")?)?
        .iter()
        .filter(|entry| {
            retained_field(entry, "role")
                .and_then(retained_text)
                .is_ok_and(|value| value == role)
        })
        .collect::<Vec<_>>();
    if selected.len() != 1 {
        return Err("current golden artifact absent or duplicated".into());
    }
    read_retained_cas_reference(&objects, selected[0])
}

/// Resolves the current semantic golden case through its authenticated suite reference.
///
/// # Errors
/// Refuses absent/duplicate case selectors or invalid retained manifest references.
pub fn read_current_golden_case(
    repository: &Path,
    roster: &str,
    mode: &str,
) -> Result<ProtocolJsonValue, String> {
    let status = retained_json(
        &std::fs::read(repository.join("spec/canonical-reference-status.json"))
            .map_err(|error| error.to_string())?,
    )?;
    let suite = read_retained_manifest(
        repository,
        "docs/evidence/goldens/v1",
        retained_field(&status, "suite_manifest")?,
    )?;
    let selected = retained_array(retained_field(&suite, "cases")?)?
        .iter()
        .filter(|case| {
            retained_field(case, "roster_id")
                .and_then(retained_text)
                .is_ok_and(|value| value == roster)
                && retained_field(case, "numeric_mode")
                    .and_then(retained_text)
                    .is_ok_and(|value| value == mode)
        })
        .collect::<Vec<_>>();
    if selected.len() != 1 {
        return Err("current golden case absent or duplicated".into());
    }
    Ok(retained_field(selected[0], "manifest")?.clone())
}

/// Immutable authenticated bytes under identities supplied by an engine-owned inventory.
pub struct RetainedCas {
    artifacts: Vec<(String, Vec<u8>)>,
}

impl RetainedCas {
    /// Reads each exact CAS path once, refusing duplicate identities or substituted bytes.
    ///
    /// # Errors
    /// Returns a reference, path, read, canonical-count or digest refusal.
    pub fn load(root: &Path, references: &[ProtocolJsonValue]) -> Result<Self, String> {
        let mut artifacts = Vec::new();
        for reference in references {
            let digest = retained_text(retained_field(reference, "sha256")?)?.to_owned();
            let bytes = read_retained_cas_reference(root, reference)?;
            if artifacts.iter().any(|(existing, _)| existing == &digest) {
                return Err("duplicate fixture CAS identity".into());
            }
            artifacts.push((digest, bytes));
        }
        Ok(Self { artifacts })
    }

    /// Returns existing retained bytes only; never synthesizes missing content.
    ///
    /// # Errors
    /// Returns a missing retained identity refusal.
    pub fn bytes(&self, digest: &str) -> Result<&[u8], String> {
        self.artifacts
            .iter()
            .find(|(identity, _)| identity == digest)
            .map(|(_, bytes)| bytes.as_slice())
            .ok_or_else(|| "fixture payload is not in the retained CAS".into())
    }

    /// Reauthenticates a caller's complete reference against retained bytes.
    ///
    /// # Errors
    /// Returns a missing identity, canonical-count or digest refusal.
    pub fn reference_bytes(&self, reference: &ProtocolJsonValue) -> Result<&[u8], String> {
        let bytes = self.bytes(retained_text(retained_field(reference, "sha256")?)?)?;
        authenticate_retained_reference(reference, bytes)?;
        Ok(bytes)
    }
}

/// Reads only the exact digest-derived relative CAS path, without caller path traversal.
///
/// # Errors
/// Returns a reference, path, read, canonical-count or digest refusal.
pub fn read_retained_cas_reference(
    root: &Path,
    reference: &ProtocolJsonValue,
) -> Result<Vec<u8>, String> {
    let digest = retained_text(retained_field(reference, "sha256")?)?;
    if !is_lowercase_sha256_hex(digest) {
        return Err("fixture reference digest is malformed".into());
    }
    let expected_path = format!("objects/sha256/{}/{digest}", &digest[..2]);
    if retained_text(retained_field(reference, "path")?)? != expected_path {
        return Err("fixture reference is not its exact CAS path".into());
    }
    let bytes = std::fs::read(root.join(expected_path)).map_err(|error| error.to_string())?;
    authenticate_retained_reference(reference, &bytes)?;
    Ok(bytes)
}

fn authenticate_retained_reference(
    reference: &ProtocolJsonValue,
    bytes: &[u8],
) -> Result<(), String> {
    let count = retained_text(retained_field(reference, "byte_count")?)?;
    let expected = count.parse::<u64>().map_err(|error| error.to_string())?;
    if expected == 0 || expected.to_string() != count {
        return Err("fixture byte count is not a positive canonical uint64".into());
    }
    if u64::try_from(bytes.len()).map_err(|error| error.to_string())? != expected
        || sha256_hex(bytes) != retained_text(retained_field(reference, "sha256")?)?
    {
        return Err("retained fixture identity differs".into());
    }
    Ok(())
}

/// Authenticates a retained manifest's numeric count and root-prefixed CAS path.
/// The caller supplies the only permitted relative root; this selects no suite or route.
///
/// # Errors
/// Returns a root/path, numeric-count, read, digest or canonical-JSON refusal.
pub fn read_retained_manifest(
    repository_root: &Path,
    relative_root: &str,
    reference: &ProtocolJsonValue,
) -> Result<ProtocolJsonValue, String> {
    let digest = retained_text(retained_field(reference, "sha256")?)?;
    if !is_lowercase_sha256_hex(digest) {
        return Err("retained suite manifest digest is malformed".into());
    }
    let path = format!("{relative_root}/objects/sha256/{}/{digest}", &digest[..2]);
    if retained_text(retained_field(reference, "path")?)? != path {
        return Err("retained suite manifest path differs".into());
    }
    let ProtocolJsonValue::Number(count) = retained_field(reference, "byte_count")? else {
        return Err("retained suite manifest count is not a JSON integer".into());
    };
    let extent = count.parse::<u64>().map_err(|error| error.to_string())?;
    if extent == 0 || extent.to_string() != count.as_ref() {
        return Err("retained suite manifest count is not canonical".into());
    }
    let source = if matches!(
        relative_root,
        "docs/evidence/goldens/v1" | "docs/evidence/goldens/tolerance-calibration"
    ) {
        answer_directory(repository_root, relative_root)?
            .join(format!("objects/sha256/{}/{digest}", &digest[..2]))
    } else {
        repository_root.join(path)
    };
    let bytes = std::fs::read(source).map_err(|error| error.to_string())?;
    if u64::try_from(bytes.len()).map_err(|error| error.to_string())? != extent
        || sha256_hex(&bytes) != digest
    {
        return Err("retained suite manifest identity differs".into());
    }
    retained_json(&bytes)
}

#[cfg(test)]
mod when_retained_bytes_are_authenticated_tests;

/// Decodes canonical protocol JSON bytes without deriving their semantic authority.
///
/// # Errors
/// Returns a JSON grammar or canonical-byte refusal.
pub fn retained_json(bytes: &[u8]) -> Result<ProtocolJsonValue, String> {
    let value = parse_json(bytes).map_err(|error| error.to_string())?;
    if canonicalize_protocol_json(&value).map_err(|error| error.to_string())? != bytes {
        return Err("fixture JSON is not canonical".into());
    }
    Ok(value)
}

/// Borrows one required field from retained JSON.
///
/// # Errors
/// Returns an absent field refusal.
pub fn retained_field<'value>(
    value: &'value ProtocolJsonValue,
    name: &str,
) -> Result<&'value ProtocolJsonValue, String> {
    value
        .object_members()
        .and_then(|members| members.iter().find(|(key, _)| key.as_ref() == name))
        .map(|(_, value)| value)
        .ok_or_else(|| "fixture field is absent".into())
}

/// Borrows a retained JSON string.
///
/// # Errors
/// Returns a non-string refusal.
pub fn retained_text(value: &ProtocolJsonValue) -> Result<&str, String> {
    if let ProtocolJsonValue::String(value) = value {
        Ok(value)
    } else {
        Err("fixture string is absent".into())
    }
}

/// Borrows a retained JSON array.
///
/// # Errors
/// Returns a non-array refusal.
pub fn retained_array(value: &ProtocolJsonValue) -> Result<&[ProtocolJsonValue], String> {
    if let ProtocolJsonValue::Array(values) = value {
        Ok(values)
    } else {
        Err("fixture array is absent".into())
    }
}
