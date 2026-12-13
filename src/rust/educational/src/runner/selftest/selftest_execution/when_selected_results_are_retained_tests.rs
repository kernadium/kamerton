//! Actual rust_educational execution, independent byte identities and supplied-result projection controls.

use super::*;
use crate::runner::selftest::selftest_fixture::array;
use kamerton_contracts::v1::snapshot_json::{array as values, field as member, object, string};
use kamerton_runner_support::private_selftest_request;

#[test]
fn should_retain_six_actual_rows_when_only_one_admitted_route_is_requested()
-> Result<(), Box<dyn std::error::Error>> {
    // Given: the full authenticated eight-row roster and two exact rust_educational route identities.
    let inventory = FixtureInventory::load()?;
    for execution in super::super::super::protocol::execution_resolution::admitted_executions() {
        // When: only the selected graph and eight optimizer applies execute and bind returned bytes.
        let mut result = execute(&inventory, &execution)?;
        result.require_bound(&inventory)?;
        let request = private_selftest_request(&execution);
        let report = result.report(&request, &"0".repeat(64), &mut supplied_no_evidence)?;
        // Then: the original owners and eighteen compared packs survive; no numerical PASS occurs.
        assert_eq!(result.rows.len(), 6);
        assert_eq!(result.optimizer.len(), 8);
        assert_eq!(result.graph.mode, execution.compute_dtype());
        assert_eq!(
            result
                .rows
                .iter()
                .filter(|row| row.tolerances.is_empty() && row.outputs[0].is_exact())
                .count(),
            4
        );
        assert_eq!(
            result
                .rows
                .iter()
                .filter(|row| !row.tolerances.is_empty())
                .map(|row| row.outputs.len())
                .sum::<usize>(),
            18
        );
        for row in &result.rows {
            for output in &row.outputs {
                assert_eq!(
                    output.observed().sha256.as_ref(),
                    sha256_hex(output.bytes())
                );
            }
        }
        assert_eq!(report.status(), "failed");
        assert_eq!(report.exit_code(), 1);
        assert!(report.outputs().is_empty());
        let evidence = member(report.provenance(), "selftest").ok_or("evidence absent")?;
        assert_eq!(
            member(&evidence, "fixture_roster_sha256"),
            Some(string(&result.roster_sha256))
        );
        let Some(ProtocolJsonValue::Array(rows)) = member(&evidence, "results") else {
            return Err("results absent".into());
        };
        assert_eq!(rows.len(), 6);
        assert_eq!(
            rows.iter()
                .filter(|row| member(row, "verdict") == Some(string("passed")))
                .count(),
            4
        );
        require_failed_identity(&mut result, &request)?;
        result.rows.swap(0, 1);
        assert!(result.require_bound(&inventory).is_err());
    }
    Ok(())
}

fn require_failed_identity(
    result: &mut BoundSelftest,
    request: &EngineRequest,
) -> Result<(), String> {
    let row = result
        .rows
        .iter_mut()
        .find(|row| row.tolerances.is_empty())
        .ok_or("common row absent")?;
    let expected = row.outputs[0].expected().clone();
    let mut bytes = row.outputs[0].bytes().to_vec();
    bytes[0] ^= 1;
    row.outputs[0] = ArtifactContentObservation::new(expected.clone(), bytes);
    assert_eq!(row.outputs[0].expected(), &expected);
    assert!(!row.outputs[0].is_exact());
    let report = result.report(request, &"0".repeat(64), &mut supplied_no_evidence)?;
    let evidence = member(report.provenance(), "selftest").ok_or("evidence absent")?;
    let Some(ProtocolJsonValue::Array(rows)) = member(&evidence, "results") else {
        return Err("results absent".into());
    };
    assert_eq!(
        rows.iter()
            .filter(|row| member(row, "verdict") == Some(string("passed")))
            .count(),
        3
    );
    Ok(())
}

fn supplied_no_evidence(
    _: &ProtocolJsonValue,
    _: &[ArtifactContentObservation],
    tolerances: &[ArtifactContentIdentity],
) -> Result<Vec<ProtocolJsonValue>, String> {
    // Syntax-only prepared-writer control, not an evaluator or numerical evidence claim.
    Ok(tolerances
        .iter()
        .map(|_| {
            object(vec![
                ("status", string("no_evidence")),
                ("reason_id", string("comparison_role_closure")),
                ("detail_ids", values([])),
            ])
        })
        .collect())
}

#[test]
fn should_derive_missing_binding_evidence_and_refuse_asset_substitution()
-> Result<(), Box<dyn std::error::Error>> {
    // Given: the SAME authenticated source assets and generating decisions as each retained row.
    let inventory = FixtureInventory::load()?;
    for purpose in ["graph_case1a_forward_backward", "optimizer_apply_kat"] {
        for declaration in inventory.route_rows(purpose)? {
            let optimizer = purpose == "optimizer_apply_kat";
            let sources = NumericalSources::load(&inventory, &declaration, optimizer)?;
            validate_tolerance(&declaration, optimizer)?;
            for mut asset in sources.tolerances {
                // When: no admitted rust_educational elementary-route binding resolves the original slots.
                let result = selftest_case::unresolved_envelopes(&asset)?;
                let document = super::super::super::json_parser::parse_json(&asset.bytes)?;
                let mut expected = array(field(
                    field(&document, "payload")?,
                    "route_envelope_requirements",
                )?)?
                .iter()
                .map(|row| text(field(row, "requirement_id")?))
                .collect::<Result<Vec<_>, _>>()?;
                expected.sort_unstable();
                // Then: only the real sorted unresolved slot IDs and the canonical reason survive.
                assert_eq!(
                    text(field(&result, "reason_id")?)?,
                    "unresolved_elementary_function_envelope"
                );
                assert_eq!(
                    array(field(&result, "detail_ids")?)?,
                    expected.iter().map(string).collect::<Vec<_>>()
                );
                asset.bytes[0] ^= 1;
                assert!(
                    selftest_case::unresolved_envelopes(&asset)
                        .err()
                        .ok_or("substituted asset bytes were accepted")?
                        .contains("asset identity")
                );
            }
        }
    }
    Ok(())
}
