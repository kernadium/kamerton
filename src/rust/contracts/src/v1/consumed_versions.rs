//! Semantic versions consumed by each Rust engine, not rule-file byte identities.

use super::{ProtocolJsonValue, canonicalize_protocol_json, parse_json, snapshot_json::field};
use std::sync::OnceLock;

#[cfg(test)]
mod when_generation_meanings_are_admitted_tests;

/// The three closed semantic version categories used in ordinary snapshots.
#[derive(Clone, Debug, PartialEq)]
pub struct ConsumedVersions {
    /// Numerical and state meanings.
    pub spec: ProtocolJsonValue,
    /// Persisted file representations.
    pub formats: ProtocolJsonValue,
    /// Engine wire protocol.
    pub protocol: ProtocolJsonValue,
}

const VERSIONS: &[u8] = include_bytes!("../../../../../spec/assets/consumed-versions.json");
const LAYOUT: &[u8] = include_bytes!("../../../../../spec/rust-package-layout.json");

const CATEGORIES: [&str; 3] = ["spec_versions", "file_format_versions", "protocol_versions"];

/// Uniform persisted-record meanings, distinct from each engine's actual producer subset.
#[derive(Clone, Copy, Debug)]
pub enum RecordMeaning {
    /// Ordinary initialization lineage.
    Initialization,
    /// Explicit neuron reset event and its state/lineage references.
    NeuronResetEvent,
}

fn declaration() -> Result<&'static ProtocolJsonValue, String> {
    static DECLARATION: OnceLock<Result<ProtocolJsonValue, String>> = OnceLock::new();
    DECLARATION
        .get_or_init(|| {
            let value = parse_json(VERSIONS).map_err(|error| error.to_string())?;
            validate_categories(&value)?;
            Ok(value)
        })
        .as_ref()
        .map_err(Clone::clone)
}

/// Reads one semantic law from the sole compiled neutral declaration, never a rule hash.
///
/// # Errors
/// Refuses a missing, unknown or nontext meaning.
pub fn spec_identity(key: &str) -> Result<&'static str, String> {
    let spec = declaration()?
        .object_members()
        .and_then(|rows| {
            rows.iter()
                .find(|(name, _)| name.as_ref() == "spec_versions")
        })
        .map(|(_, value)| value)
        .ok_or("spec version category absent")?;
    match spec
        .object_members()
        .and_then(|rows| rows.iter().find(|(name, _)| name.as_ref() == key))
    {
        Some((_, ProtocolJsonValue::String(value))) => Ok(value),
        _ => Err("spec meaning absent".into()),
    }
}

/// The explicit neuron reset law accepted by the family's private material providers.
///
/// # Errors
/// Refuses a missing neutral declaration; never substitutes a revision or rule fingerprint.
pub fn neuron_reset_prng_identity() -> Result<&'static str, &'static str> {
    spec_identity("neuron_reset_prng").map_err(|_| "neuron reset semantic identity unavailable")
}

/// Projects the exact PRNG successor's uniform record keysets from the neutral declaration.
///
/// # Errors
/// Refuses any missing or nontext meaning; no catalogue defaults or old-shape aliases exist.
pub fn for_record(record: RecordMeaning) -> Result<ConsumedVersions, String> {
    let (spec, formats): (&[&str], &[&str]) = match record {
        RecordMeaning::Initialization => (
            &["graph", "initialization", "parameter_roles"],
            &["configuration", "initialization_record", "tensorpack"],
        ),
        RecordMeaning::NeuronResetEvent => (
            &[
                "graph",
                "initialization",
                "neuron_reset_prng",
                "optimizer_age",
                "parameter_roles",
                "update_cohorts",
            ],
            &[
                "configuration",
                "initialization_record",
                "neuron_reset_event",
                "neuron_reset_generation_ledger",
                "optimizer_fp32",
                "optimizer_q8",
                "optimizer_state",
                "tensorpack",
            ],
        ),
    };
    let versions = declaration()?;
    Ok(ConsumedVersions {
        spec: project_names(versions, "spec_versions", spec)?,
        formats: project_names(versions, "file_format_versions", formats)?,
        protocol: project_names(versions, "protocol_versions", &["engine"])?,
    })
}

impl ConsumedVersions {
    /// Exact canonical spec/file/protocol map bytes for the family's closed streaming codecs.
    ///
    /// # Errors
    /// Refuses a representation outside the canonical JSON contract.
    pub fn canonical_maps(&self) -> Result<[Vec<u8>; 3], String> {
        let encode = |value| canonicalize_protocol_json(value).map_err(|error| error.to_string());
        Ok([
            encode(&self.spec)?,
            encode(&self.formats)?,
            encode(&self.protocol)?,
        ])
    }
}

fn project_names(
    versions: &ProtocolJsonValue,
    category: &str,
    names: &[&str],
) -> Result<ProtocolJsonValue, String> {
    let available = member(versions, category)?;
    let mut rows = Vec::new();
    for name in names {
        let value = member(&available, name)?;
        if !matches!(value, ProtocolJsonValue::String(_)) {
            return Err("record meaning is not text".into());
        }
        rows.push(((*name).into(), value));
    }
    Ok(ProtocolJsonValue::Object(rows.into()))
}

/// Validates semantic map representations without claiming their compatibility.
///
/// # Errors
/// Refuses revisions, opaque rule hashes, malformed identifiers and non-object categories.
pub fn validate_categories(value: &ProtocolJsonValue) -> Result<(), String> {
    for category in CATEGORIES {
        let map = member(value, category)?;
        let rows = map
            .object_members()
            .ok_or("version category is not an object")?;
        for (key, value) in rows {
            let ProtocolJsonValue::String(value) = value else {
                return Err("version meaning is not text".into());
            };
            let visible =
                |text: &str| !text.is_empty() && text.bytes().all(|c| (b'!'..=b'~').contains(&c));
            if !visible(key)
                || !visible(value)
                || value.bytes().all(|c| c.is_ascii_digit())
                || matches!(value.len(), 40 | 64) && value.bytes().all(|c| c.is_ascii_hexdigit())
            {
                return Err("version meaning is not a semantic identifier".into());
            }
        }
    }
    Ok(())
}

/// Checks required engine meanings while retaining known, unconsumed generation provenance.
///
/// # Errors
/// Refuses unknown keys, missing consumed meanings or changed consumed semantic versions.
pub fn verify_generation(value: &ProtocolJsonValue, engine: &str) -> Result<(), String> {
    validate_categories(value)?;
    let available = declaration()?;
    let expected = read(engine)?;
    for (category, consumed) in
        CATEGORIES
            .into_iter()
            .zip([expected.spec, expected.formats, expected.protocol])
    {
        let actual = member(value, category)?;
        let known = member(available, category)?;
        for (key, _) in actual.object_members().ok_or("version map absent")? {
            member(&known, key)?;
        }
        for (key, version) in consumed.object_members().ok_or("version map absent")? {
            if member(&actual, key)? != *version {
                return Err("consumed generation meaning differs".into());
            }
        }
    }
    Ok(())
}

/// Projects only the explicit source-owned keys consumed by the selected engine.
///
/// # Errors
/// Refuses an unknown engine, missing categories, duplicate/unsorted keys or unknown meanings.
pub fn read(engine: &str) -> Result<ConsumedVersions, String> {
    let versions = declaration()?;
    let layout = parse_json(LAYOUT).map_err(|error| error.to_string())?;
    let declarations = member(&layout, "consumed_inputs")?;
    let declaration = member(&declarations, engine)?;
    if member(&declaration, "versions_path")?
        != super::snapshot_json::string("spec/assets/consumed-versions.json")
    {
        return Err("Rust consumed version resource differs".into());
    }
    let keys = member(&declaration, "version_keys")?;
    Ok(ConsumedVersions {
        spec: project(versions, &keys, "spec_versions")?,
        formats: project(versions, &keys, "file_format_versions")?,
        protocol: project(versions, &keys, "protocol_versions")?,
    })
}

fn member(value: &ProtocolJsonValue, name: &str) -> Result<ProtocolJsonValue, String> {
    field(value, name).ok_or_else(|| "consumed version member absent".into())
}

fn project(
    versions: &ProtocolJsonValue,
    keys: &ProtocolJsonValue,
    category: &str,
) -> Result<ProtocolJsonValue, String> {
    let available = member(versions, category)?;
    let ProtocolJsonValue::Array(names) = member(keys, category)? else {
        return Err("consumed version keys are not an array".into());
    };
    let mut rows = Vec::new();
    let mut previous = None;
    for name in &names {
        let ProtocolJsonValue::String(name) = name else {
            return Err("consumed version key is not text".into());
        };
        if previous.is_some_and(|value: &str| value >= name.as_ref()) {
            return Err("consumed version keys are not sorted and unique".into());
        }
        let version = member(&available, name)?;
        if !matches!(version, ProtocolJsonValue::String(_)) {
            return Err("consumed version is not a semantic identifier".into());
        }
        rows.push((name.clone(), version));
        previous = Some(name.as_ref());
    }
    Ok(ProtocolJsonValue::Object(rows.into()))
}
