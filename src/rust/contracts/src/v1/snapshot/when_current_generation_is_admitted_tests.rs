//! Authored metadata controls independent of numerical expected answers.

use super::verify_generation_identity;
use crate::v1::{
    ProtocolJsonValue, canonicalize_protocol_json,
    consumed_versions::read,
    snapshot_json::{array, object, string},
};
use rstest::rstest;

type TestResult = Result<(), Box<dyn std::error::Error>>;

fn generation() -> Result<ProtocolJsonValue, String> {
    let versions = read("rust_cubecl")?;
    Ok(object(vec![
        ("spec_versions", versions.spec),
        ("file_format_versions", versions.formats),
        ("protocol_versions", versions.protocol),
        ("canonical_numerics_id", string("unit_numeric_v1")),
        ("generator_id", string("unit_schema_control")),
        (
            "input_files",
            array([
                string("spec/decisions/GRAPH-001.json"),
                string("spec/versions.json"),
            ]),
        ),
    ]))
}

fn replace(
    value: &mut ProtocolJsonValue,
    name: &str,
    replacement: Option<ProtocolJsonValue>,
) -> TestResult {
    let ProtocolJsonValue::Object(fields) = value else {
        return Err("fixture object absent".into());
    };
    let mut next = fields
        .iter()
        .filter(|(key, _)| key.as_ref() != name)
        .cloned()
        .collect::<Vec<_>>();
    if let Some(replacement) = replacement {
        next.push((name.into(), replacement));
    }
    *fields = next.into();
    Ok(())
}

#[rstest]
#[case::educational("rust_educational")]
#[case::optimized("rust_optimized")]
#[case::burn("rust_burn")]
#[case::cubecl("rust_cubecl")]
fn should_admit_current_provenance_when_used_meanings_agree(#[case] engine: &str) -> TestResult {
    // Given: an authored current schema with actual consumer meanings, not claimed output identity.
    let value = generation()?;
    let bytes = canonicalize_protocol_json(&value)?;
    // When: metadata is admitted for this engine's actual consumed meanings.
    verify_generation_identity(&value, engine)?;
    // Then: validation preserves the complete input without rewriting it.
    assert_eq!(canonicalize_protocol_json(&value)?, bytes);
    Ok(())
}

#[test]
fn should_refuse_missing_or_unknown_fields_when_current_generation_is_required() -> TestResult {
    // Given: the complete current generator metadata.
    let original = generation()?;
    let fields = original.object_members().ok_or("fields absent")?;
    // When: each required member is removed, or a noncurrent member is appended.
    let mut failures = Vec::new();
    for (name, _) in fields {
        let mut changed = original.clone();
        replace(&mut changed, name, None)?;
        failures.push(verify_generation_identity(&changed, "rust_educational").is_err());
    }
    let mut changed = original.clone();
    replace(&mut changed, "unknown_field", Some(string("unexpected")))?;
    // Then: no missing-field case is vacuous, and the current closed schema has no old-shape alias.
    assert_eq!(failures.len(), 6);
    assert!(failures.into_iter().all(|refused| refused));
    assert!(verify_generation_identity(&changed, "rust_educational").is_err());
    Ok(())
}

#[rstest]
#[case::generator("generator_id", "bad identifier".into())]
#[case::numerics("canonical_numerics_id", "".into())]
fn should_refuse_malformed_metadata_when_current_generation_is_read(
    #[case] field: &str,
    #[case] invalid: String,
) -> TestResult {
    // Given: complete metadata with one malformed identifier.
    let mut changed = generation()?;
    replace(&mut changed, field, Some(string(invalid)))?;
    // When: the same shared validator used by every Rust reader examines that record.
    let observed = verify_generation_identity(&changed, "rust_educational");
    // Then: malformed provenance cannot be laundered through otherwise matching semantic maps.
    assert!(observed.is_err(), "{field}");
    Ok(())
}

#[test]
fn should_check_only_used_meanings_when_known_unused_versions_differ() -> TestResult {
    // Given: current producer meanings plus a known unused suite representation.
    let mut value = generation()?;
    let mut formats = super::field(&value, "file_format_versions").ok_or("formats")?;
    replace(
        &mut formats,
        "suite_manifest",
        Some(string("kamerton:suite_manifest:99.0")),
    )?;
    replace(&mut value, "file_format_versions", Some(formats))?;
    // When: that unused meaning differs, then the graph meaning is changed or removed.
    let unused = verify_generation_identity(&value, "rust_educational");
    let mut spec = super::field(&value, "spec_versions").ok_or("spec")?;
    replace(&mut spec, "graph", Some(string("foreign_graph_v1")))?;
    replace(&mut value, "spec_versions", Some(spec.clone()))?;
    let changed = verify_generation_identity(&value, "rust_educational");
    replace(&mut spec, "graph", None)?;
    replace(&mut value, "spec_versions", Some(spec.clone()))?;
    let missing = verify_generation_identity(&value, "rust_educational");
    let mut unknown = generation()?;
    let mut spec = super::field(&unknown, "spec_versions").ok_or("spec")?;
    replace(&mut spec, "unknown", Some(string("unknown_v1")))?;
    replace(&mut unknown, "spec_versions", Some(spec))?;
    // Then: known unused provenance stays opaque; missing, changed and unknown used-map data refuse.
    assert!(unused.is_ok());
    assert!(changed.is_err());
    assert!(
        changed
            .as_ref()
            .err()
            .is_some_and(|message| message.contains("Non-waivable:"))
    );
    assert!(missing.is_err());
    assert!(verify_generation_identity(&unknown, "rust_educational").is_err());
    Ok(())
}

#[test]
fn should_preserve_engine_subsets_when_only_cubecl_consumes_a_meaning() -> TestResult {
    // Given: current semantics with a changed diagnostic-capture format used only by CubeCL.
    let mut value = generation()?;
    let mut formats = super::field(&value, "file_format_versions").ok_or("formats")?;
    replace(
        &mut formats,
        "diagnostic_capture",
        Some(string("diagnostic_capture_v99")),
    )?;
    replace(&mut value, "file_format_versions", Some(formats))?;
    // When: the same family validator checks independently declared educational and CubeCL subsets.
    let educational = verify_generation_identity(&value, "rust_educational");
    let cubecl = verify_generation_identity(&value, "rust_cubecl");
    // Then: known unused provenance is not promoted to an all-engine catalogue requirement.
    assert!(educational.is_ok());
    assert!(cubecl.is_err());
    Ok(())
}

#[rstest]
#[case::generator("generator_id")]
#[case::numerics("canonical_numerics_id")]
fn should_refuse_nontext_metadata_when_current_generation_is_admitted(
    #[case] name: &str,
) -> TestResult {
    // Given: a generator identifier with the wrong JSON type.
    let mut value = generation()?;
    replace(&mut value, name, Some(ProtocolJsonValue::Null))?;
    // When: the source-faithful validator examines the field's actual JSON type.
    let observed = verify_generation_identity(&value, "rust_educational");
    // Then: malformed types cannot substitute an absent traceability or producer identity.
    assert!(observed.is_err());
    Ok(())
}

#[rstest]
#[case::nonarray(ProtocolJsonValue::Null)]
#[case::empty(array([]))]
#[case::absolute(array([string("/spec/file")]))]
#[case::traversal(array([string("../file")]))]
#[case::backslash(array([string(r"spec\file")]))]
#[case::nontext(array([ProtocolJsonValue::Null]))]
#[case::duplicate(array([string("spec/a.json"), string("spec/a.json")]))]
#[case::unordered(array([string("spec/b.json"), string("spec/a.json")]))]
fn should_refuse_invalid_inputs_when_generation_provenance_is_admitted(
    #[case] inputs: ProtocolJsonValue,
) -> TestResult {
    // Given: a generator input-file list with one naming or ordering defect.
    let mut value = generation()?;
    replace(&mut value, "input_files", Some(inputs))?;
    // When: the shared validator examines every relative input filename.
    let observed = verify_generation_identity(&value, "rust_educational");
    // Then: malformed, duplicated or unordered input filenames refuse.
    let failure = observed
        .err()
        .ok_or("invalid generator inputs were admitted")?;
    assert!(failure.contains("generator input"));
    assert!(failure.contains("Why:") && failure.contains("Fix:"));
    assert!(failure.contains("Non-waivable:"));
    Ok(())
}
