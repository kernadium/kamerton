//! Family semantic admission controls, independent of stored-answer regeneration.
use super::{RecordMeaning, for_record, read, spec_identity, verify_generation};
use crate::v1::{
    ProtocolJsonValue, parse_json,
    snapshot_json::{field, object, string},
};
use std::error::Error;

#[test]
fn should_project_uniform_record_keysets_without_promoting_them_to_engine_catalogues()
-> Result<(), Box<dyn Error>> {
    // Given: the exact two uniform record projections in the PRNG semantic successor.
    let initialization = for_record(RecordMeaning::Initialization)?;
    let neuron_reset = for_record(RecordMeaning::NeuronResetEvent)?;
    let keys = |value: &ProtocolJsonValue| {
        value.object_members().map(|rows| {
            rows.iter()
                .map(|(name, _)| name.to_string())
                .collect::<Vec<_>>()
        })
    };
    // When: the single neutral reader supplies record meanings and actual engine subsets.
    let engine = read("rust_educational")?;
    // Then: exact record keys/unchanged IDs are explicit; known unused catalogue provenance stays out.
    assert_eq!(
        keys(&initialization.spec),
        Some(vec![
            "graph".into(),
            "initialization".into(),
            "parameter_roles".into()
        ])
    );
    assert_eq!(
        keys(&initialization.formats),
        Some(vec![
            "configuration".into(),
            "initialization_record".into(),
            "tensorpack".into()
        ])
    );
    assert_eq!(
        keys(&neuron_reset.spec),
        Some(vec![
            "graph".into(),
            "initialization".into(),
            "neuron_reset_prng".into(),
            "optimizer_age".into(),
            "parameter_roles".into(),
            "update_cohorts".into()
        ])
    );
    assert_eq!(
        keys(&neuron_reset.formats),
        Some(vec![
            "configuration".into(),
            "initialization_record".into(),
            "neuron_reset_event".into(),
            "neuron_reset_generation_ledger".into(),
            "optimizer_fp32".into(),
            "optimizer_q8".into(),
            "optimizer_state".into(),
            "tensorpack".into()
        ])
    );
    assert_eq!(keys(&initialization.protocol), Some(vec!["engine".into()]));
    assert_eq!(initialization.protocol, neuron_reset.protocol);
    assert_eq!(spec_identity("initialization")?, "h_fanin_d1_v1");
    assert_eq!(
        spec_identity("optimizer_age")?,
        "cohort_bias_correction_freeze_reset_v1"
    );
    assert_eq!(
        super::neuron_reset_prng_identity()?,
        "philox4x32_10_explicit_neuron_reset_v1"
    );
    assert!(spec_identity("unknown").is_err());
    assert!(field(&engine.formats, "suite_manifest").is_none());
    assert!(field(&engine.formats, "diagnostic_capture").is_none());
    for versions in [initialization, neuron_reset] {
        for bytes in versions.canonical_maps()? {
            let decoded = parse_json(&bytes)?;
            assert!(decoded.object_members().is_some());
        }
    }
    Ok(())
}

fn substitute(value: &mut ProtocolJsonValue, category: &str, key: &str, replacement: Option<&str>) {
    if let ProtocolJsonValue::Object(categories) = value {
        for (name, map) in categories.iter_mut() {
            if name.as_ref() == category
                && let ProtocolJsonValue::Object(rows) = map
            {
                let mut next = rows
                    .iter()
                    .filter(|(name, _)| name.as_ref() != key)
                    .cloned()
                    .collect::<Vec<_>>();
                if let Some(replacement) = replacement {
                    next.push((key.into(), string(replacement)));
                }
                *rows = next.into();
            }
        }
    }
}

#[test]
fn should_check_used_meanings_and_leave_known_unused_provenance_opaque()
-> Result<(), Box<dyn Error>> {
    // Given: the one core declaration and every explicit Rust consumer keyset.
    let original = parse_json(super::VERSIONS)?;
    for engine in [
        "rust_educational",
        "rust_optimized",
        "rust_burn",
        "rust_cubecl",
    ] {
        // When: a consumed key is absent, unknown or semantically changed.
        for (key, value) in [
            ("graph", None),
            ("unknown", Some("unknown_v1")),
            ("graph", Some("changed_graph_v2")),
        ] {
            let mut changed = original.clone();
            substitute(&mut changed, "spec_versions", key, value);
            // Then: actual used meanings are mandatory and unknown meanings cannot sneak in.
            assert!(verify_generation(&changed, engine).is_err());
        }
        let mut unused = original.clone();
        substitute(
            &mut unused,
            "file_format_versions",
            "suite_manifest",
            Some("suite_unused_v2"),
        );
        assert!(verify_generation(&unused, engine).is_ok());
        assert!(read(engine).is_ok());
    }
    Ok(())
}

#[test]
fn should_refuse_missing_version_maps_and_semantically_opaque_versions()
-> Result<(), Box<dyn Error>> {
    // Given: a foreign version object lacking the required version maps.
    let foreign = object(vec![("unknown_digest", string("a".repeat(64)))]);
    // When: current generation admission is requested without fallback aliases.
    // Then: foreign shapes, opaque hashes, absent categories and unknown engines all refuse.
    assert!(verify_generation(&foreign, "rust_educational").is_err());
    let mut opaque = parse_json(super::VERSIONS)?;
    substitute(&mut opaque, "spec_versions", "graph", Some(&"a".repeat(64)));
    assert!(verify_generation(&opaque, "rust_educational").is_err());
    assert!(read("unregistered").is_err());
    assert_eq!(
        field(&read("rust_cubecl")?.formats, "activation_cache"),
        Some(string("activation_cache_v1"))
    );
    Ok(())
}
