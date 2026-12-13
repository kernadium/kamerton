//! Authored source fixtures prove custody/refusal, never claim a real compiled producer.

use super::*;
use crate::SourceContext;
use kamerton_contracts::v1::{
    ProtocolJsonValue, canonicalize_protocol_json, consumed_versions,
    snapshot_json::{array, object, string},
};
use kamerton_cryptography::sha256_hex;
use std::{
    error::Error,
    fs,
    path::PathBuf,
    sync::atomic::{AtomicU64, Ordering},
};

static NEXT: AtomicU64 = AtomicU64::new(0);
struct SourceFixture(PathBuf);
impl SourceFixture {
    fn new() -> Result<Self, Box<dyn Error>> {
        let root = std::env::temp_dir().join(format!(
            "kamerton-session-source-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&root)?;
        Ok(Self(root))
    }
    fn reference(&self, bytes: &[u8]) -> Result<Vec<u8>, Box<dyn Error>> {
        fs::write(self.0.join("source-binding.json"), bytes)?;
        Ok(canonicalize_protocol_json(&object(vec![
            ("path", string("source-binding.json")),
            (
                "byte_count",
                ProtocolJsonValue::Number(bytes.len().to_string().into()),
            ),
            ("sha256", string(sha256_hex(bytes))),
        ]))?)
    }
}
impl Drop for SourceFixture {
    fn drop(&mut self) {
        if !std::thread::panicking() {
            let _result = fs::remove_dir_all(&self.0);
        }
    }
}

fn carrier() -> Result<Vec<u8>, Box<dyn Error>> {
    let versions = consumed_versions::read("rust_optimized")?;
    Ok(canonicalize_protocol_json(&object(vec![
        ("source_commit", ProtocolJsonValue::Null),
        ("source_tree", string("1".repeat(40))),
        ("source_object_format", string("sha1")),
        (
            "source_input_paths",
            array([string("src/rust/optimized/Cargo.toml")]),
        ),
        ("spec_versions", versions.spec),
        ("file_format_versions", versions.formats),
        ("protocol_versions", versions.protocol),
    ]))?)
}

fn source_payload(original: &[u8], mutation: Option<&str>) -> Result<Vec<u8>, Box<dyn Error>> {
    let text = std::str::from_utf8(original)?;
    let changed = match mutation {
        Some("tree") => text.replace(&"1".repeat(40), &"2".repeat(40)),
        Some("paths") => text.replace("optimized/Cargo.toml", "educational/Cargo.toml"),
        Some("version") => text.replace(
            "\"spec_versions\":{",
            "\"spec_versions\":{\"unknown_spec\":\"changed:1.0\",",
        ),
        Some("object_format") => text.replace("sha1", "sha256"),
        _ => text.to_owned(),
    };
    // Retain valid canonical JSON so the negative reaches source/version semantics, not ordering.
    Ok(canonicalize_protocol_json(
        &kamerton_contracts::v1::parse_json(changed.as_bytes())?,
    )?)
}

#[rstest::rstest]
#[case::valid(None)]
#[case::tree(Some("tree"))]
#[case::paths(Some("paths"))]
#[case::version(Some("version"))]
#[case::object_format(Some("object_format"))]
#[case::truncated(Some("truncated"))]
#[case::changed_bytes(Some("changed_bytes"))]
#[case::wrong_basename(Some("wrong_basename"))]
#[case::string_count(Some("string_count"))]
fn should_authenticate_complete_source_carrier_against_compiled_facts(
    #[case] mutation: Option<&str>,
) -> Result<(), Box<dyn Error>> {
    // Given: a valid null-public-commit fixture with real current consumed meanings.
    let fixture = SourceFixture::new()?;
    let original = carrier()?;
    let compiled =
        SourceContext::from_embedded(&original).ok_or("synthetic compiled carrier refused")?;
    let bytes = source_payload(&original, mutation)?;
    let reference = fixture.reference(&bytes)?;
    let reference = match mutation {
        Some("wrong_basename") => String::from_utf8(reference)?
            .replace("source-binding.json", "other.json")
            .into_bytes(),
        Some("string_count") => String::from_utf8(reference)?
            .replace(
                &format!("\"byte_count\":{}", bytes.len()),
                &format!("\"byte_count\":\"{}\"", bytes.len()),
            )
            .into_bytes(),
        _ => reference,
    };
    if mutation == Some("truncated") {
        fs::write(
            fixture.0.join("source-binding.json"),
            &bytes[..bytes.len() - 1],
        )?;
    }
    if mutation == Some("changed_bytes") {
        fs::write(
            fixture.0.join("source-binding.json"),
            vec![b' '; bytes.len()],
        )?;
    }
    // When: the real contained reader checks bytes, compiled paths/tree and version maps.
    let observed = authenticate_source_binding(
        &fixture.0.join("request.json"),
        &reference,
        &compiled,
        "rust_optimized",
    );
    // Then: only the exact carrier survives unchanged; no environment-only proof is accepted.
    if mutation.is_none() {
        assert_eq!(
            canonicalize_protocol_json(&observed.map_err(|_| "valid source refused")?)?,
            original
        );
    } else {
        assert!(observed.is_err(), "{mutation:?}");
    }
    Ok(())
}

// Requires POSIX symlink creation (std::os::unix::fs::symlink) on Unix targets.
#[cfg(unix)]
#[test]
fn should_refuse_symlinked_source_even_when_its_bytes_are_exact() -> Result<(), Box<dyn Error>> {
    // Given: the correct authenticated bytes behind a substituted symlink basename.
    let fixture = SourceFixture::new()?;
    let bytes = carrier()?;
    let reference = fixture.reference(&bytes)?;
    let compiled = SourceContext::from_embedded(&bytes).ok_or("source refused")?;
    fs::rename(
        fixture.0.join("source-binding.json"),
        fixture.0.join("real.json"),
    )?;
    std::os::unix::fs::symlink("real.json", fixture.0.join("source-binding.json"))?;
    // When: the existing non-symlink reader resolves the exact declared basename.
    let observed = authenticate_source_binding(
        &fixture.0.join("request.json"),
        &reference,
        &compiled,
        "rust_optimized",
    );
    // Then: exact foreign bytes do not replace authenticated custody.
    assert!(observed.is_err());
    Ok(())
}
