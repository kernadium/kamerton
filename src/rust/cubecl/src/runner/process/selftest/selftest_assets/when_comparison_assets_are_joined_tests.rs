//! A foreign declared asset identity must refuse; it cannot turn into missing evidence.

use super::super::execution_resolution;
use super::super::operation_failure::OperationFailureClass;
use super::{
    FixtureInventory, OperationFailure, RetainedArtifact, array, field, json, require_identity,
    require_tolerance, text,
};

#[test]
fn should_refuse_foreign_pack_and_tolerance_identities_before_comparison()
-> Result<(), OperationFailure> {
    // Given: an exact offered HIP graph row and independently authenticated retained leaves.
    let inventory = FixtureInventory::load()?;
    let execution = execution_resolution::admitted_executions()
        .into_iter()
        .find(|execution| {
            execution_resolution::resolve_execution(execution).is_ok_and(|route| {
                matches!(route, crate::engine::CubeClRuntimeRoute::HipAccelerator)
            })
        })
        .ok_or_else(|| OperationFailure::failed("compiled HIP fixture route is absent"))?;
    let row = inventory.route_row("graph_case1a_forward_backward", &execution)?;
    let input = json(inventory.bytes(text(field(&row, "input_sha256")?)?)?)?;
    let source = &array(field(&input, "source_case_manifests")?)?[0];
    let manifest = json(inventory.reference_bytes(source)?)?;
    let pack = RetainedArtifact::load(&inventory, &manifest, "phase01_expected_forward")?;
    let tolerance = RetainedArtifact::load(&inventory, &manifest, "phase01_forward_tolerance")?;
    let comparisons = array(field(field(&row, "comparison")?, "comparisons")?)?;
    let comparison = comparisons
        .iter()
        .find(|comparison| {
            field(comparison, "phase")
                .and_then(text)
                .is_ok_and(|phase| phase == "canonical_forward_v1")
        })
        .ok_or_else(|| OperationFailure::failed("forward comparison is absent"))?;
    // The authenticated stored-original declaration remains admissible under the current judge.
    let original = &inventory.original_tolerance_decision;
    require_tolerance(&tolerance, &[comparison], original)?;
    refuse_foreign_or_relabeled_decisions(&tolerance, comparison, original)?;
    // When: a supplied declaration names foreign pack or TOL bytes instead of the loaded CAS leaf.
    let foreign = replace_digest(field(comparison, "expected_pack_identity")?.clone());
    let Err(failure) = require_identity(&foreign, &pack, true) else {
        return Err(OperationFailure::failed(
            "foreign expected pack control survived",
        ));
    };
    assert_eq!(failure.class, OperationFailureClass::Io);
    let mut foreign = comparison.clone();
    if let kamerton_contracts::v1::ProtocolJsonValue::Object(members) = &mut foreign {
        for (name, value) in members {
            if name.as_ref() == "tolerance_asset_identity" {
                *value = replace_digest(value.clone());
            }
        }
    }
    let Err(failure) = require_tolerance(&tolerance, &[&foreign], original) else {
        return Err(OperationFailure::failed(
            "foreign tolerance control survived",
        ));
    };
    // Then: both are typed I/O/identity refusals, never an admitted bound or fabricated PASS.
    assert_eq!(failure.class, OperationFailureClass::Io);
    Ok(())
}

fn refuse_foreign_or_relabeled_decisions(
    tolerance: &RetainedArtifact,
    comparison: &kamerton_contracts::v1::ProtocolJsonValue,
    original: &kamerton_contracts::v1::ProtocolJsonValue,
) -> Result<(), OperationFailure> {
    assert_eq!(text(field(original, "decision_id")?)?, "TOL-001");
    // Foreign semantic IDs and unexpected metadata cannot replace the current declaration.
    for foreign_id in [true, false] {
        let mut decision = original.clone();
        if let kamerton_contracts::v1::ProtocolJsonValue::Object(members) = &mut decision {
            if foreign_id {
                let value = members
                    .iter_mut()
                    .find(|(name, _)| name.as_ref() == "decision_id")
                    .ok_or_else(|| {
                        OperationFailure::failed("decision mutation member is absent")
                    })?;
                value.1 = kamerton_contracts::v1::ProtocolJsonValue::String("FOREIGN-TOL".into());
            } else {
                let mut changed = members.to_vec();
                changed.push((
                    "unexpected_field".into(),
                    kamerton_contracts::v1::ProtocolJsonValue::Null,
                ));
                *members = changed.into();
            }
        }
        let mut mutated = comparison.clone();
        if let kamerton_contracts::v1::ProtocolJsonValue::Object(members) = &mut mutated {
            let value = members
                .iter_mut()
                .find(|(name, _)| name.as_ref() == "tolerance_decision")
                .ok_or_else(|| OperationFailure::failed("comparison decision is absent"))?;
            value.1 = decision;
        }
        assert_ne!(&mutated, comparison);
        let Err(failure) = require_tolerance(tolerance, &[&mutated], original) else {
            return Err(OperationFailure::failed(
                "foreign or relabeled decision survived",
            ));
        };
        assert_eq!(failure.class, OperationFailureClass::Io);
    }
    Ok(())
}

fn replace_digest(
    mut value: kamerton_contracts::v1::ProtocolJsonValue,
) -> kamerton_contracts::v1::ProtocolJsonValue {
    if let kamerton_contracts::v1::ProtocolJsonValue::Object(members) = &mut value {
        for (name, value) in members {
            if name.as_ref() == "sha256" {
                *value = kamerton_contracts::v1::ProtocolJsonValue::String("0".repeat(64).into());
            }
        }
    }
    value
}
