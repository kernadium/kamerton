//! Prepared inline projection only; engines own authentication, execution and numerical evidence.

use super::snapshot_json::{array, object, string};
use super::{
    ArtifactContentIdentity, ArtifactContentObservation, ENGINE_PROTOCOL_CONTRACT_ID, EngineReport,
    EngineReportValues, EngineRequest, ExecutionConfiguration, ProtocolError, ProtocolJsonValue,
    canonicalize_protocol_json, parse_json,
};
use kamerton_cryptography::sha256_hex;

#[cfg(test)]
#[path = "when_current_selftest_outputs_are_projected_tests.rs"]
mod when_current_selftest_outputs_are_projected_tests;

/// Engine-owned numerical result provider; this adapter never computes or invents a verdict.
pub type SelftestNumericalProvider<'a> = dyn FnMut(
        &ProtocolJsonValue,
        &[ArtifactContentObservation],
        &[ArtifactContentIdentity],
    ) -> Result<Vec<ProtocolJsonValue>, String>
    + 'a;

/// Actual captured row, borrowed until its independent identities have been projected.
pub struct SelftestReportRow<'a> {
    /// Exact authenticated selected roster declaration.
    pub declaration: &'a ProtocolJsonValue,
    /// Independently bound actual returned payloads in compared-pack order.
    pub outputs: &'a [ArtifactContentObservation],
    /// Existing closed numerical result records supplied by the engine-owned evaluator.
    pub numerical_evidence: Vec<ProtocolJsonValue>,
}

/// Composes the selected six-row report without changing a dispatcher or numerical policy.
/// The full roster must already be authenticated by its engine-owned resource provider.
pub fn compose_selftest_report(
    request: &EngineRequest,
    request_sha256: &str,
    resolved: &ExecutionConfiguration,
    full_roster: &[u8],
    rows: Vec<SelftestReportRow<'_>>,
) -> Result<EngineReport, String> {
    require_request(request, resolved)?;
    let roster = parse_json(full_roster).map_err(|error| error.to_string())?;
    if canonicalize_protocol_json(&roster).map_err(|error| error.to_string())? != full_roster {
        return Err("selftest full roster is not canonical".into());
    }
    let selected = select_rows(&roster, resolved)?;
    if selected.len() != 6 || rows.len() != 6 {
        return Err("selftest report requires six applicable rows".into());
    }
    let mut results = Vec::new();
    let mut passed = true;
    for (row, declaration) in rows.into_iter().zip(selected) {
        if row.declaration != declaration {
            return Err("selftest report row order or declaration differs".into());
        }
        let (result, row_passed) = project_row(row)?;
        results.push(result);
        passed &= row_passed;
    }
    report(
        request,
        request_sha256,
        resolved,
        full_roster,
        results,
        passed,
    )
}

fn require_request(
    request: &EngineRequest,
    resolved: &ExecutionConfiguration,
) -> Result<(), String> {
    if request.verb() != "selftest"
        || request
            .configuration()
            .object_members()
            .is_none_or(|fields| !fields.is_empty())
        || !request.inputs().is_empty()
        || !request.expected_outputs().is_empty()
        || request.requested_execution() != resolved
    {
        return Err("prepared selftest requires its empty exact-route request".into());
    }
    Ok(())
}

fn select_rows<'a>(
    roster: &'a ProtocolJsonValue,
    resolved: &ExecutionConfiguration,
) -> Result<Vec<&'a ProtocolJsonValue>, String> {
    let route = canonicalize_protocol_json(&resolved.to_protocol_json())
        .map_err(|error| error.to_string())?;
    let mut rows = Vec::new();
    for row in items(roster)? {
        let comparison = field(row, "comparison")?;
        if text(field(comparison, "kind")?)? == "exact_bytes"
            || canonicalize_protocol_json(field(comparison, "admitted_route")?)
                .map_err(|error| error.to_string())?
                == route
        {
            rows.push(row);
        }
    }
    Ok(rows)
}

fn project_row(row: SelftestReportRow<'_>) -> Result<(ProtocolJsonValue, bool), String> {
    let comparison = field(row.declaration, "comparison")?;
    let kind = text(field(comparison, "kind")?)?;
    let exact = kind == "exact_bytes";
    let (evidence, passed) = if exact {
        require_common_representation(&row)?;
        if row.outputs.len() != 1
            || !row.numerical_evidence.is_empty()
            || row.outputs[0].expected().sha256.as_ref()
                != text(field(comparison, "expected_sha256")?)?
        {
            return Err("selftest exact output closure differs".into());
        }
        (
            object(vec![
                ("expected_sha256", string(&row.outputs[0].expected().sha256)),
                ("observed_sha256", string(&row.outputs[0].observed().sha256)),
            ]),
            row.outputs[0].is_exact(),
        )
    } else {
        require_numerical(&row)?;
        (
            object(vec![
                ("declared_comparison", comparison.clone()),
                ("results", array(row.numerical_evidence.clone())),
            ]),
            false,
        )
    };
    let identities = |expected| {
        let values = row
            .outputs
            .iter()
            .map(|output| {
                identity(if expected {
                    output.expected()
                } else {
                    output.observed()
                })
            })
            .collect::<Vec<_>>();
        if exact {
            values[0].clone()
        } else {
            array(values)
        }
    };
    Ok((
        object(vec![
            ("fixture_id", field(row.declaration, "fixture_id")?.clone()),
            ("comparison_kind", string(kind)),
            ("expected_identity", identities(true)),
            ("observed_identity", identities(false)),
            ("comparison_evidence", evidence),
            ("verdict", string(if passed { "passed" } else { "failed" })),
        ]),
        passed,
    ))
}

fn require_common_representation(row: &SelftestReportRow<'_>) -> Result<(), String> {
    let fixture_id = text(field(row.declaration, "fixture_id")?)?;
    if text(field(row.declaration, "purpose")?)? != fixture_id || row.outputs.len() != 1 {
        return Err("selftest common output purpose or extent differs".into());
    }
    let (name, contract, media) = super::selftest_fixtures::common_output_definition(fixture_id)
        .map_err(|error| error.to_string())?;
    let expected = row.outputs[0].expected();
    if expected.name.as_ref() != name
        || expected.contract_id.as_ref() != contract
        || expected.media_type.as_ref() != media
    {
        return Err("selftest common output representation differs".into());
    }
    Ok(())
}

fn require_numerical(row: &SelftestReportRow<'_>) -> Result<(), String> {
    if text(field(field(row.declaration, "comparison")?, "kind")?)? != "numerical" {
        return Err("selftest comparison kind differs".into());
    }
    let (packs, evidence) = match text(field(row.declaration, "purpose")?)? {
        "graph_case1a_forward_backward" => (2, 2),
        "optimizer_apply_kat" => (16, 8),
        _ => return Err("selftest numerical purpose differs".into()),
    };
    if row.outputs.len() != packs || row.numerical_evidence.len() != evidence {
        return Err("selftest numerical result closure differs".into());
    }
    // Only supplied NoEvidence is operative here; a future qualified evaluator needs its
    // separately governed typed verdict adapter. No digest-only or caller JSON PASS escapes.
    for result in &row.numerical_evidence {
        require_no_evidence(result)?;
    }
    Ok(())
}

fn require_no_evidence(result: &ProtocolJsonValue) -> Result<(), String> {
    if result
        .object_members()
        .is_none_or(|fields| fields.len() != 3)
        || text(field(result, "status")?)? != "no_evidence"
        || text(field(result, "reason_id")?)?.is_empty()
    {
        return Err("selftest numerical evidence is not the closed NoEvidence variant".into());
    }
    for detail in items(field(result, "detail_ids")?)? {
        if text(detail)?.is_empty() {
            return Err("selftest numerical evidence detail is empty".into());
        }
    }
    Ok(())
}

fn identity(value: &ArtifactContentIdentity) -> ProtocolJsonValue {
    object(vec![
        ("name", string(&value.name)),
        ("contract_id", string(&value.contract_id)),
        ("media_type", string(&value.media_type)),
        ("byte_count", string(&value.byte_count)),
        ("sha256", string(&value.sha256)),
    ])
}

fn report(
    request: &EngineRequest,
    digest: &str,
    resolved: &ExecutionConfiguration,
    roster: &[u8],
    results: Vec<ProtocolJsonValue>,
    passed: bool,
) -> Result<EngineReport, String> {
    Ok(EngineReport::new(EngineReportValues {
        contract_id: ENGINE_PROTOCOL_CONTRACT_ID.into(),
        request_id: request.request_id().into(),
        request_sha256: digest.into(),
        verb: request.verb().into(),
        status: if passed { "success" } else { "failed" }.into(),
        exit_code: i32::from(!passed),
        requested_execution: request.requested_execution().clone(),
        resolved_execution: resolved.clone(),
        inputs: Box::new([]),
        outputs: Box::new([]),
        refusal: None,
        capabilities: None,
        error: if passed {
            None
        } else {
            Some(
                ProtocolError::new(
                    "selftest_failed",
                    "At least one applicable selftest row failed or lacks numerical evidence.",
                    None,
                )
                .map_err(|error| error.to_string())?,
            )
        },
        provenance: object(vec![
            ("snapshots", array([])),
            ("train_steps", array([])),
            ("update_evidence", ProtocolJsonValue::Null),
            ("source_state_configuration_sha256", ProtocolJsonValue::Null),
            (
                "selftest",
                object(vec![
                    ("fixture_roster_sha256", string(sha256_hex(roster))),
                    ("results", array(results)),
                ]),
            ),
        ]),
    }))
}

fn field<'a>(value: &'a ProtocolJsonValue, name: &str) -> Result<&'a ProtocolJsonValue, String> {
    value
        .object_members()
        .and_then(|fields| fields.iter().find(|(key, _)| key.as_ref() == name))
        .map(|(_, value)| value)
        .ok_or_else(|| format!("selftest report field {name} absent"))
}

fn text(value: &ProtocolJsonValue) -> Result<&str, String> {
    if let ProtocolJsonValue::String(value) = value {
        Ok(value)
    } else {
        Err("selftest report string differs".into())
    }
}

fn items(value: &ProtocolJsonValue) -> Result<&[ProtocolJsonValue], String> {
    if let ProtocolJsonValue::Array(values) = value {
        Ok(values)
    } else {
        Err("selftest report array differs".into())
    }
}
