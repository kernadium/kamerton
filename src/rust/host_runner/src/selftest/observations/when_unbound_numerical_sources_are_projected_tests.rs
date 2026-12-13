//! Structural missing-slot controls; synthetic assets are not numerical qualification.

use super::*;
use kamerton_contracts::v1::{ArtifactReference, parse_json};
use kamerton_cryptography::sha256_hex;
use std::error::Error;

fn sources() -> NumericalSources {
    let bytes = br#"{"contract_id":"kamerton:tolerance:1.0","payload":{"tolerance_decision_id":"TOL-001","route_envelope_requirements":[{"requirement_id":"z"},{"requirement_id":"a"}]}}"#.to_vec();
    let reference = ArtifactReference::new(
        "tolerance".into(),
        "kamerton:tolerance:1.0".into(),
        "application/json".into(),
        "synthetic-tolerance.json".into(),
        bytes.len().to_string().into(),
        sha256_hex(&bytes).into(),
    );
    NumericalSources {
        expected: Vec::new(),
        tolerances: vec![RetainedArtifact { bytes, reference }],
    }
}

fn declaration(optimizer: bool, generation: &str) -> Result<ProtocolJsonValue, String> {
    let comparisons =
        format!(r#"{{"comparisons":[{{"tolerance_decision":{{"decision_id":"{generation}"}}}}]}}"#);
    let comparison = if optimizer {
        format!(r#"{{"variants":[{{"steps":[{{"groups":[{comparisons}]}}]}}]}}"#)
    } else {
        comparisons
    };
    parse_json(format!(r#"{{"comparison":{comparison}}}"#).as_bytes())
        .map_err(|error| error.to_string())
}

#[rstest::rstest]
#[case::graph(false)]
#[case::optimizer(true)]
fn should_keep_exact_missing_slots_unqualified_when_the_original_policy_is_authenticated(
    #[case] optimizer: bool,
) -> Result<(), Box<dyn Error>> {
    // Given: synthetic original slots and a graph/optimizer row bound to their generating policy.
    let sources = sources();
    let declaration = declaration(optimizer, "TOL-001")?;
    // When: the shared transport projects missing bindings without evaluating any numerical value.
    let records = sources.unresolved_evidence(&declaration, optimizer)?;
    // Then: the original sorted slots and registered reason remain NoEvidence, never a PASS.
    assert_eq!(records.len(), 1);
    assert_eq!(text(field(&records[0], "status")?)?, "no_evidence");
    assert_eq!(
        text(field(&records[0], "reason_id")?)?,
        "unresolved_elementary_function_envelope"
    );
    assert_eq!(
        array(field(&records[0], "detail_ids")?)?
            .iter()
            .map(text)
            .collect::<Result<Vec<_>, _>>()?,
        ["a", "z"]
    );
    Ok(())
}

#[rstest::rstest]
#[case::asset_bytes(false, false, "TOL-001", "unresolved evidence asset identity differs")]
#[case::generation(false, true, "GRAPH-001", "generating tolerance decision differs")]
#[case::empty_closure(true, true, "TOL-001", "unbound numerical tolerance closure is empty")]
fn should_refuse_the_exact_binding_fault_when_unbound_numerical_sources_are_projected(
    #[case] empty: bool,
    #[case] intact: bool,
    #[case] generation: &str,
    #[case] reason: &str,
) -> Result<(), Box<dyn Error>> {
    // Given: one isolated source/policy corruption beside the structural positive fixture.
    let mut sources = sources();
    if empty {
        sources.tolerances.clear();
    } else if !intact {
        sources.tolerances[0].bytes[0] ^= 1;
    }
    let declaration = declaration(false, generation)?;
    // When: the same shared missing-binding path authenticates its exact inputs.
    let observed = sources.unresolved_evidence(&declaration, false);
    // Then: no changed bytes, policy or empty denominator authorizes an evidence row.
    assert_eq!(observed.err().as_deref(), Some(reason));
    Ok(())
}
