//! Exact retained authentication and missing-evidence controls, without policy selection.

use super::*;
use crate::artifact_publication_typed_test_support::TestDirectory;
use rstest::rstest;

#[rstest]
#[case::suite("docs/evidence/goldens/v1")]
#[case::compact_centers("docs/evidence/goldens/tolerance-calibration")]
fn should_keep_source_registries_separate_when_external_answers_are_selected(
    #[case] logical_root: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    // Given: source-local and external stores under distinct actual directories.
    let directory = TestDirectory::new()?;
    let source = directory.path().join("source");
    let external = directory.path().join("answers");
    std::fs::create_dir_all(source.join(logical_root))?;
    std::fs::create_dir_all(external.join(logical_root))?;
    std::fs::create_dir_all(source.join("spec"))?;
    std::fs::write(source.join("spec/registry.json"), b"source registry")?;
    // When: the same logical store is located with and without explicit physical placement.
    let ordinary = answer_directory_for_root(&source, logical_root, None)?;
    let selected = answer_directory_for_root(&source, logical_root, Some(external.as_os_str()))?;
    // Then: only answer data moves; no registry is copied or borrowed from that location.
    assert_eq!(ordinary, source.join(logical_root));
    assert_eq!(selected, external.join(logical_root));
    assert_eq!(
        std::fs::read(source.join("spec/registry.json"))?,
        b"source registry"
    );
    assert!(!external.join("spec").exists());
    Ok(())
}

#[rstest]
#[case::empty("")]
#[case::relative("relative-answers")]
#[case::missing("missing")]
fn should_refuse_without_fallback_when_explicit_answer_root_is_invalid(
    #[case] selected: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    // Given: usable source-local data and a deliberately invalid explicit selection.
    let directory = TestDirectory::new()?;
    let logical = "docs/evidence/goldens/v1";
    std::fs::create_dir_all(directory.path().join(logical))?;
    let configured = if selected == "missing" {
        directory.path().join(selected)
    } else {
        PathBuf::from(selected)
    };
    // When: applying that explicit selection through the same resolver used by production.
    let result = answer_directory_for_root(directory.path(), logical, Some(configured.as_os_str()));
    // Then: existing source data cannot turn missing/invalid external data into success.
    assert!(result.is_err());
    Ok(())
}

// Requires POSIX symlink creation (std::os::unix::fs::symlink) on Unix targets.
#[cfg(unix)]
#[test]
fn should_refuse_parent_link_when_external_store_traverses_another_directory()
-> Result<(), Box<dyn std::error::Error>> {
    // Given: an external store whose docs parent is a real symlink.
    let directory = TestDirectory::new()?;
    let external = directory.path().join("answers");
    let outside = directory.path().join("outside");
    std::fs::create_dir(&external)?;
    std::fs::create_dir_all(outside.join("evidence/goldens/v1"))?;
    std::os::unix::fs::symlink(outside, external.join("docs"))?;
    // When: the requested logical store traverses that linked parent.
    let result = answer_directory_for_root(
        directory.path(),
        "docs/evidence/goldens/v1",
        Some(external.as_os_str()),
    );
    // Then: relocation cannot relax the no-symlink custody requirement.
    assert_eq!(
        result,
        Err("answer directory must be a regular directory without symlinks".into())
    );
    Ok(())
}

#[rstest]
#[case::unregistered_evidence("docs/evidence/unregistered/store")]
#[case::registry("spec/assets/tolerance/calibration.json")]
#[case::escape("../outside")]
fn should_refuse_foreign_store_when_answer_placement_is_requested(#[case] logical: &str) {
    // Given: a logical location outside current public answer data.
    // When: attempting to redirect that location through the data resolver.
    let result = answer_directory_for_root(Path::new("/nonexistent"), logical, None);
    // Then: policy and unregistered roots are not treated as answer directories.
    assert_eq!(
        result,
        Err("answer directory is outside the current answer stores".into())
    );
}

fn reference(count: &str, digest: &str) -> ProtocolJsonValue {
    ProtocolJsonValue::Object(
        [
            ("byte_count".into(), ProtocolJsonValue::String(count.into())),
            ("sha256".into(), ProtocolJsonValue::String(digest.into())),
        ]
        .into(),
    )
}

#[test]
fn should_accept_only_exact_positive_canonical_count_and_digest() {
    // Given: one retained stream with independently computed count and SHA-256.
    let bytes = b"retained-source";
    let digest = sha256_hex(bytes);
    let admitted = reference(&bytes.len().to_string(), &digest);
    // When: exact bytes and changed complete identities enter the byte-only join.
    assert!(authenticate_retained_reference(&admitted, bytes).is_ok());
    // Then: count aliases, absent bytes and substituted streams cannot authenticate.
    for count in ["0", "015", "+15", "16", "18446744073709551616"] {
        assert!(authenticate_retained_reference(&reference(count, &digest), bytes).is_err());
    }
    assert!(authenticate_retained_reference(&admitted, b"retained-sourcf").is_err());
    assert!(authenticate_retained_reference(&admitted, &[]).is_err());
}

#[test]
fn should_return_retained_identity_only_and_reauthenticate_each_reference()
-> Result<(), Box<dyn std::error::Error>> {
    // Given: an immutable store containing one exact authenticated source.
    let bytes = b"retained-source";
    let digest = sha256_hex(bytes);
    let store = RetainedCas {
        artifacts: vec![(digest.clone(), bytes.to_vec())],
    };
    // When: a matching reference, missing digest and conflicting count are requested.
    assert_eq!(store.reference_bytes(&reference("15", &digest))?, bytes);
    // Then: no missing evidence or conflicting reference is synthesized from the store.
    assert!(store.bytes(&"0".repeat(64)).is_err());
    assert!(store.reference_bytes(&reference("16", &digest)).is_err());
    Ok(())
}

#[test]
fn should_refuse_path_substitution_before_reading_any_caller_selected_file()
-> Result<(), Box<dyn std::error::Error>> {
    // Given: a complete-looking digest with a traversal path instead of its exact CAS path.
    let digest = sha256_hex(b"retained-source");
    let mut members = reference("15", &digest)
        .object_members()
        .ok_or("reference is not an object")?
        .to_vec();
    members.push(("path".into(), ProtocolJsonValue::String("../other".into())));
    let reference = ProtocolJsonValue::Object(members.into());
    // When: a fixed-root read sees the substituted reference.
    let Err(error) =
        read_retained_cas_reference(Path::new("/nonexistent-retained-root"), &reference)
    else {
        return Err("path-substitution control survived".into());
    };
    // Then: exact-path refusal occurs before an attempted file read or partial return.
    assert_eq!(error, "fixture reference is not its exact CAS path");
    Ok(())
}

#[test]
fn should_require_canonical_json_without_assigning_semantic_authority() {
    // Given: equal JSON values with exact canonical and whitespace-substituted encodings.
    let canonical = br#"{"value":"retained"}"#;
    let changed = br#"{ "value":"retained"}"#;
    // When: both streams enter the shared representation reader.
    assert!(retained_json(canonical).is_ok());
    // Then: the noncanonical source and missing source remain refused.
    assert!(retained_json(changed).is_err());
    assert!(retained_json(&[]).is_err());
}

#[rstest]
#[case::educational_leading("rust_educational", true)]
#[case::educational_trailing("rust_educational", false)]
#[case::optimized_leading("rust_optimized", true)]
#[case::optimized_trailing("rust_optimized", false)]
#[case::burn_leading("rust_burn", true)]
#[case::burn_trailing("rust_burn", false)]
#[case::cubecl_leading("rust_cubecl", true)]
#[case::cubecl_trailing("rust_cubecl", false)]
fn should_refuse_noncanonical_inventory_with_actionable_context_for_every_engine(
    #[case] engine: &str,
    #[case] leading_whitespace: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    // Given: the current canonical inventory and one named whitespace-only substitution.
    let canonical = kamerton_contracts::v1::SELFTEST_BUILD_INVENTORY;
    let mut changed = canonical.to_vec();
    if leading_whitespace {
        changed.insert(0, b' ');
    } else {
        changed.push(b'\n');
    }
    // When: this engine admits the original bytes and reads equivalent noncanonical bytes.
    let admitted = read_selftest_inventory(canonical, engine)?;
    assert_eq!(canonicalize_protocol_json(&admitted)?, canonical);
    let error = read_selftest_inventory(&changed, engine)
        .err()
        .ok_or("noncanonical inventory accepted")?;
    // Then: representation refusal retains inventory context and its remedy.
    assert!(error.starts_with("build fixture inventory is not canonical"));
    assert!(error.contains("Why:") && error.contains("Fix:"));
    Ok(())
}

#[test]
fn should_refuse_malformed_json_before_inventory_generation_admission() {
    // Given: an unterminated JSON object, not an admissible inventory representation.
    // When: it enters inventory admission, before generation metadata can be inspected.
    // Then: parsing refuses the malformed input rather than admitting an incomplete object.
    assert!(read_selftest_inventory(b"{", "rust_educational").is_err());
}

#[test]
fn should_refuse_canonical_inventory_without_generation_identity()
-> Result<(), Box<dyn std::error::Error>> {
    // Given: a canonical object with no generation identity.
    // When: the representation passes JSON parsing and canonicality admission.
    let error = read_selftest_inventory(b"{}", "rust_educational")
        .err()
        .ok_or("generationless inventory accepted")?;
    // Then: successful JSON parsing cannot replace consumed-meaning validation.
    assert!(error.starts_with("fixture generation identity absent"));
    assert!(error.contains("Why:") && error.contains("Fix:"));
    Ok(())
}
