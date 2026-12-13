//! The executed resident probe on both CPU routes, and its authenticated place in the evidence.

use super::*;
use crate::runner::capability::capability_evidence_test_support::{
    given_product, reauthenticate, verify_evidence,
};
use kamerton_contracts::v1::{ProtocolJsonValue, parse_json};
use std::error::Error;

#[test]
fn should_record_each_cpu_route_only_after_its_actual_resident_run_when_capabilities_are_observed()
-> Result<(), Box<dyn Error>> {
    // Given: both offered CPU routes, with no injected success.
    COMPLETED_PROBES.with(|probes| probes.borrow_mut().clear());
    // When: the production probe runs two bound inputs through four ordinary predictions per route.
    let observed = observe().map_err(|error| error.message)?;
    // Then: every route is implemented, backed by counted forwards and projections, not a declaration.
    observed.require_denominator(&execution_resolution::admitted_executions())?;
    assert!(
        observed
            .rows()
            .iter()
            .all(|row| row.status() == TrainingStateResidencyStatus::Implemented)
    );
    COMPLETED_PROBES.with(|probes| {
        let probes = probes.borrow();
        assert_eq!(probes.len(), 2);
        for &(forwards, projections, blocks) in probes.iter() {
            assert_eq!(forwards, PROBE_FORWARD_COUNT as u64);
            // GRAPH-001: input and output projections plus up, gate and down per block.
            assert_eq!(projections, forwards * (2 + 3 * blocks));
        }
    });
    Ok(())
}

#[test]
fn should_refuse_evidence_without_its_resident_observation_when_the_outer_digest_is_reauthenticated()
-> Result<(), Box<dyn Error>> {
    // Given: a production capability product whose resident rows were executed.
    let product = given_product()?;
    assert!(product.result.resident_forward_sequence().is_some());
    let ProtocolJsonValue::Object(fields) = parse_json(&product.evidence_bytes)? else {
        return Err("evidence object".into());
    };
    let fields = fields
        .into_vec()
        .into_iter()
        .filter(|(name, _)| name.as_ref() != "resident_forward_sequence")
        .collect::<Vec<_>>();
    let changed =
        canonicalize_protocol_json(&ProtocolJsonValue::Object(fields.into_boxed_slice()))?;
    // When: the evidence without the observation is reauthenticated under new outer bytes, and
    // the result keeps advertising the observation.
    let (artifact, result) = reauthenticate(&product, &changed)?;
    // Then: authentic outer bytes cannot stand in for the missing executed observation.
    assert!(!verify_evidence(&changed, &artifact, &result));
    Ok(())
}
