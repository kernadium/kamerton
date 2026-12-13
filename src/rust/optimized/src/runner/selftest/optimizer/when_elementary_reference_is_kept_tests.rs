//! The run store reuses a judge verdict only for the identical question; no Python is started.

use super::elementary_reference_store::{ElementaryQuestion, ElementaryReferenceStore, identity};
use kamerton_contracts::v1::{ProtocolJsonValue, canonicalize_protocol_json};
use std::{error::Error, path::Path};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

// One elementary row: 1.0f32 / 2.0f32 observed as 0.5f32, and the same row with its result's
// lowest bit planted.
const OBSERVED: &[u8] =
    br#"[["layer.weight","corrected_first.divide",["3f800000","40000000"],"3f000000",1]]"#;
const PLANTED: &[u8] =
    br#"[["layer.weight","corrected_first.divide",["3f800000","40000000"],"3f000001",1]]"#;

fn question<'question>(
    manifest_reference: &'question ProtocolJsonValue,
    observations: &'question [u8],
) -> ElementaryQuestion<'question> {
    ElementaryQuestion {
        manifest_reference,
        numeric_mode: "bf16",
        apply_number: 1,
        observations,
    }
}

#[test]
fn should_reach_the_live_judge_when_one_observed_bit_differs_from_a_kept_verdict() -> Result<()> {
    // Given: a fresh run store keeping a passing verdict for the observed bytes, and no judge.
    let directory = std::env::temp_dir().join(format!(
        "kamerton-elementary-reference-store-{}",
        std::process::id()
    ));
    let store = ElementaryReferenceStore::open(directory.clone())?;
    let manifest = ProtocolJsonValue::Null;
    let passing = ProtocolJsonValue::String("kept passing verdict".into());
    store.keep(&identity(&question(&manifest, OBSERVED))?, &passing)?;
    let absent = Path::new(env!("CARGO_MANIFEST_DIR")).join("absent-elementary-reference-judge");
    assert!(!absent.exists());
    // When: the identical observation and the one-bit planted observation are judged.
    let identical = store.verdict(&question(&manifest, OBSERVED), &absent);
    let planted = store.verdict(&question(&manifest, PLANTED), &absent);
    // Then: only the identical bytes read the kept verdict; the planted bytes need the judge.
    assert_eq!(
        canonicalize_protocol_json(&identical?)?,
        canonicalize_protocol_json(&passing)?
    );
    assert!(planted.is_err_and(|error| error.contains("locked repository interpreter is absent")));
    std::fs::remove_dir_all(directory)?; // Only this test's own newly created temporary files.
    Ok(())
}
