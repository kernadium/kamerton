//! Authenticated file-bound state report controls; no runtime or tensor computation.

use super::super::when_producer_evidence_is_consumed_tests::authenticated_request;
use super::*;
use crate::process::when_ordinary_boundary_is_admitted_tests::{Fixture, base_request};
use kamerton_cryptography::sha256_hex;
use std::error::Error;

const GENERATION: &str = "cdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcd";

fn joined(
    omitted: &str,
    foreign: &str,
    generation: &str,
    event: bool,
) -> Result<Result<Option<BurnParameterGenerationId>, Failure>, Box<dyn Error>> {
    let fixture = Fixture::new()?;
    let text = producer()?;
    let report = SuccessfulProducerReport::decode(text.as_bytes()).map_err(|e| format!("{e:?}"))?;
    let mut inputs = Vec::new();
    for (role, output) in STATE {
        if role == omitted {
            continue;
        }
        let published = report.output(output).ok_or("fixture output absent")?;
        let digit = match role {
            "optimizer_state" => '5',
            "optimizer_state_tensorpack" => '6',
            "parameters" => '7',
            _ => '8',
        };
        let bytes = if role == foreign {
            "foreign!".to_owned()
        } else {
            digit.to_string().repeat(8)
        };
        std::fs::write(fixture.0.join(role), &bytes)?;
        inputs.push(ArtifactReference::new(
            role.into(),
            published.contract_id().into(),
            published.media_type().into(),
            role.into(),
            "8".into(),
            sha256_hex(bytes.as_bytes()).into(),
        ));
    }
    std::fs::write(fixture.0.join("producer.json"), &text)?;
    inputs.push(ArtifactReference::new(
        "parameter_state_report".into(),
        "kamerton:engine_protocol:1.0".into(),
        "application/json".into(),
        "producer.json".into(),
        text.len().to_string().into(),
        sha256_hex(text.as_bytes()).into(),
    ));
    if event {
        std::fs::write(fixture.0.join("event.json"), b"{}")?;
        inputs.push(ArtifactReference::new(
            "last_reset_event".into(),
            "kamerton:engine_protocol:1.0".into(),
            "application/json".into(),
            "event.json".into(),
            "2".into(),
            sha256_hex(b"{}").into(),
        ));
    }
    let base = base_request("null")?;
    let (request, authenticated) =
        authenticated_request(&fixture.0, &base, ("consume-state", "train-step"), inputs)?;
    Ok(adopt_state(&request, &authenticated, generation))
}

fn producer() -> Result<String, Box<dyn Error>> {
    let mut text = super::super::when_producer_evidence_is_consumed_tests::report()?;
    for digit in ['5', '6', '7', '8'] {
        text = text.replace(
            &digit.to_string().repeat(64),
            &sha256_hex(digit.to_string().repeat(8).as_bytes()),
        );
    }
    Ok(text)
}

#[test]
fn should_join_all_four_authenticated_outputs_and_descriptor_generation()
-> Result<(), Box<dyn Error>> {
    // Given: a successful update producer whose opaque generation is not a content fingerprint.
    assert_eq!(
        joined("", "", GENERATION, false)?,
        Ok(BurnParameterGenerationId::parse(GENERATION))
    );
    // When: omit one consumed state member from the producer join.
    for (role, _) in STATE {
        let observed = joined(role, "", GENERATION, false)?.err().map(|e| e.0);
        // Then: no missing or foreign member can borrow the producer's authority.
        assert_eq!(observed, Some(2));
        assert_eq!(
            joined("", role, GENERATION, false)?.err().map(|e| e.0),
            Some(2)
        );
    }
    assert_eq!(
        joined("", "", &"a".repeat(64), false)?.err().map(|e| e.0),
        Some(2)
    );
    Ok(())
}

#[test]
fn should_leave_saved_event_authentication_to_the_separate_state_lineage_join()
-> Result<(), Box<dyn Error>> {
    // Given: an update producer and an authenticated event role, unlike graph-only consumers.
    // When: join the producer while a separate saved event role is present.
    let observed = joined("", "", GENERATION, true)?;
    // Then: adoption succeeds without claiming to validate event bytes at this boundary.
    assert_eq!(observed, Ok(BurnParameterGenerationId::parse(GENERATION)));
    Ok(())
}
