//! Build-owned source carrier controls, not provenance claims about these synthetic fixtures.
use super::SourceContext;
use kamerton_contracts::v1::{canonicalize_protocol_json, parse_json};
use std::error::Error;

fn fixture() -> String {
    format!(
        "{{\"file_format_versions\":{{}},\"protocol_versions\":{{}},\"source_commit\":null,\
         \"source_input_paths\":[\"src/rust/engine/Cargo.toml\"],\
         \"source_object_format\":\"sha1\",\"source_tree\":\"{}\",\"spec_versions\":{{}}}}",
        "1".repeat(40)
    )
}

#[test]
fn should_preserve_embedded_tree_when_no_public_commit_exists() -> Result<(), Box<dyn Error>> {
    // Given: canonical synthetic compiled fields with an explicit null public commit.
    let bytes = canonicalize_protocol_json(&parse_json(fixture().as_bytes())?)?;
    // When: the same entry-point decoder reads the complete seven-field carrier.
    let source = SourceContext::from_embedded(&bytes).ok_or("source refused")?;
    // Then: neither an internal commit nor a folder union is fabricated.
    assert_eq!(source.commit(), None);
    assert_eq!(source.tree(), "1".repeat(40));
    assert_eq!(source.roots(), ["src/rust/engine/Cargo.toml"]);
    assert!(super::is_source_record(&source.record()));
    Ok(())
}

#[test]
fn should_refuse_unbound_or_malformed_fields_when_compiled_source_is_decoded() {
    // Given: a development placeholder and independently malformed synthetic projections.
    let current = fixture();
    let cases = [
        "null".to_owned(),
        current.replace("sha1", "sha256"),
        current.replace("src/rust/engine/Cargo.toml", "../unowned"),
        current.replace("src/rust/engine/Cargo.toml", ""),
        current.replace("\"source_commit\":null", "\"source_commit\":\"arbitrary\""),
    ];
    // When: entry-point source admission sees each invalid value.
    // Then: no runtime source facts can be minted from it.
    for bytes in cases {
        assert!(SourceContext::from_embedded(bytes.as_bytes()).is_none());
    }
}

#[test]
fn should_refuse_noncanonical_paths_in_both_source_carriers() -> Result<(), Box<dyn Error>> {
    // Given: invalid array/type/path/order values at the same two source boundaries.
    for paths in [
        "null",
        "[]",
        "[7]",
        r#"["../unowned"]"#,
        r#"[""]"#,
        r#"["a","a"]"#,
        r#"["b","a"]"#,
    ] {
        let embedded = fixture().replace(r#"["src/rust/engine/Cargo.toml"]"#, paths);
        let record = format!(
            "{{\"commit\":null,\"roots\":{paths},\"tree\":\"{}\"}}",
            "1".repeat(40)
        );
        // When: both decoders apply their shared typed/canonical source-path admission.
        // Then: neither build-owned bytes nor a producer projection can relax the roster.
        assert!(SourceContext::from_embedded(embedded.as_bytes()).is_none());
        assert!(!super::is_source_record(&parse_json(record.as_bytes())?));
    }
    Ok(())
}

#[test]
fn should_ignore_runtime_claims_when_no_compiled_context_is_attached() -> Result<(), Box<dyn Error>>
{
    // Given: an ordinary request parser, which has no compiled entry-point context.
    // When: parsing succeeds independently of any source variables in the process environment.
    let invocation = crate::RunnerInvocation::parse(
        [
            "forward",
            "--request",
            "request.json",
            "--report",
            "report.json",
        ]
        .map(Into::into),
        |verb| verb == "forward",
    )
    .map_err(|_| "ordinary invocation fixture refused")?;
    // Then: environment claims do not become own-compiled-source proof.
    assert!(invocation.source_context().is_none());
    Ok(())
}
