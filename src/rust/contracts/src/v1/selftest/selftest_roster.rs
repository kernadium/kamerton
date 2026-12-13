//! Pure declared-row expansion shared by Rust engines; engine owners supply the finite routes.
use super::selftest_fixtures::{SelftestFixtureError, digest, field, text};
use super::selftest_templates::array;
use super::{
    ExecutionConfiguration, ProtocolJsonValue, SelftestRouteTemplate, canonicalize_protocol_json,
    decode_common_selftest_rows, decode_selftest_route_templates,
};
use kamerton_cryptography::sha256_hex;

#[path = "tolerance_policy.rs"]
mod tolerance_policy;

/// Expands authenticated common/template declarations over engine-admitted execution identities.
///
/// # Errors
/// Refuses incomplete references, current TOL mismatches or duplicate/unsupported route rows.
pub fn expand_selftest_roster(
    document: &ProtocolJsonValue,
    executions: &[ExecutionConfiguration],
) -> Result<Vec<u8>, SelftestFixtureError> {
    let common = field(document, "common_rows")?;
    let common_rows = decode_common_selftest_rows(common)?;
    let artifacts = array(field(document, "artifacts")?)?
        .iter()
        .map(|artifact| digest(field(artifact, "sha256")?))
        .collect::<Result<Vec<_>, _>>()?;
    for row in common_rows {
        if !artifacts.contains(&row.input_sha256()) || !artifacts.contains(&row.expected_sha256()) {
            return Err(SelftestFixtureError(
                "common fixture input or expected identity absent",
            ));
        }
    }
    validate_installed_tolerance()?;
    let templates =
        decode_selftest_route_templates(field(document, "route_templates")?, &artifacts)?;
    let mut rows = array(common)?.to_vec();
    for execution in executions {
        let route = execution.to_protocol_json();
        let route_bytes = canonicalize_protocol_json(&route)
            .map_err(|_| SelftestFixtureError("route serialization failed"))?;
        let route_sha256 = sha256_hex(&route_bytes);
        for template in templates
            .iter()
            .filter(|template| template.numeric_mode() == execution.compute_dtype())
        {
            rows.push(expand_row(template, route.clone(), &route_sha256)?);
        }
    }
    rows.sort_by(|left, right| fixture_id(left).cmp(fixture_id(right)));
    if rows.len() != 4 + 2 * executions.len()
        || rows
            .windows(2)
            .any(|pair| fixture_id(&pair[0]) == fixture_id(&pair[1]))
    {
        return Err(SelftestFixtureError(
            "declaration requires four common and two unique rows per admitted route",
        ));
    }
    canonicalize_protocol_json(&ProtocolJsonValue::Array(rows.into()))
        .map_err(|_| SelftestFixtureError("roster serialization failed"))
}

fn validate_installed_tolerance() -> Result<(), SelftestFixtureError> {
    validate_tolerance_policy(include_bytes!(
        "../../../../../../spec/decisions/TOL-001.json"
    ))
}

/// Validates the supported semantics of the actual installed judging decision.
///
/// # Errors
/// Refuses a foreign decision, malformed policy or unsupported revision; no stored hash is used.
pub fn validate_tolerance_policy(bytes: &[u8]) -> Result<(), SelftestFixtureError> {
    tolerance_policy::validate(bytes)
}

fn expand_row(
    template: &SelftestRouteTemplate,
    route: ProtocolJsonValue,
    route_sha256: &str,
) -> Result<ProtocolJsonValue, SelftestFixtureError> {
    let mut row = template
        .row()
        .object_members()
        .ok_or(SelftestFixtureError("template row absent"))?
        .to_vec();
    for (name, value) in &mut row {
        if name.as_ref() == "fixture_id" {
            *value = ProtocolJsonValue::String(format!("{}__{route_sha256}", text(value)?).into());
        } else if name.as_ref() == "comparison" {
            let mut comparison = value
                .object_members()
                .ok_or(SelftestFixtureError("template comparison absent"))?
                .to_vec();
            comparison.push(("admitted_route".into(), route.clone()));
            *value = ProtocolJsonValue::Object(comparison.into());
        }
    }
    Ok(ProtocolJsonValue::Object(row.into()))
}

/// Validates the actual numerical row's decision identity without returning a constant token.
///
/// # Errors
/// Refuses missing comparisons or a foreign decision before unresolved evidence is projected.
pub fn validate_row_tolerance(
    declaration: &ProtocolJsonValue,
    optimizer: bool,
) -> Result<(), SelftestFixtureError> {
    let mut comparison = field(declaration, "comparison")?;
    if optimizer {
        for member in ["variants", "steps", "groups"] {
            comparison = array(field(comparison, member)?)?
                .first()
                .ok_or(SelftestFixtureError("comparison empty"))?;
        }
    }
    let first = array(field(comparison, "comparisons")?)?
        .first()
        .ok_or(SelftestFixtureError("comparison empty"))?;
    let decision = field(first, "tolerance_decision")?;
    if text(field(decision, "decision_id")?)? != "TOL-001" {
        return Err(SelftestFixtureError(
            "generating tolerance decision differs",
        ));
    }
    Ok(())
}

/// Projects the existing missing-binding record from authenticated original requirement IDs.
/// This reads record prerequisites only: no numeric floor, catalog evaluator or route selection.
/// This projection is only for unbound native elementary routes; bound routes need their judge.
///
/// # Errors
/// Refuses substituted bytes, generating policy or invalid slot closure.
pub fn unresolved_envelopes(
    bytes: &[u8],
    reference: &super::ArtifactReference,
) -> Result<ProtocolJsonValue, String> {
    use super::snapshot_json::{array as values, object, string};
    if sha256_hex(bytes) != reference.sha256() || bytes.len().to_string() != reference.byte_count()
    {
        return Err("unresolved evidence asset identity differs".into());
    }
    // Original asset bytes own finite-number encoding, not protocol safe-integer encoding.
    // Authenticate before reading the existing JSON grammar; do not re-encode the asset.
    let document = super::parse_json(bytes).map_err(|error| error.to_string())?;
    let payload = field(&document, "payload").map_err(|error| error.to_string())?;
    let member = |value, name| {
        field(value, name)
            .and_then(text)
            .map_err(|error| error.to_string())
    };
    if member(&document, "contract_id")? != "kamerton:tolerance:1.0"
        || member(payload, "tolerance_decision_id")? != "TOL-001"
    {
        return Err("unresolved evidence generating tolerance differs".into());
    }
    let mut missing =
        array(field(payload, "route_envelope_requirements").map_err(|error| error.to_string())?)
            .map_err(|error| error.to_string())?
            .iter()
            .map(|requirement| member(requirement, "requirement_id"))
            .collect::<Result<Vec<_>, String>>()?;
    // With no admitted engine bindings, every original slot is unresolved, ordered as canonical.
    missing.sort_unstable();
    if missing.is_empty()
        || missing.iter().any(|id| id.is_empty())
        || missing.windows(2).any(|pair| pair[0] == pair[1])
    {
        return Err("original asset has no unique unresolved requirement closure".into());
    }
    Ok(object(vec![
        ("status", string("no_evidence")),
        (
            "reason_id",
            string("unresolved_elementary_function_envelope"),
        ),
        ("detail_ids", values(missing.into_iter().map(string))),
    ]))
}

fn fixture_id(value: &ProtocolJsonValue) -> &str {
    value
        .object_members()
        .and_then(|fields| {
            fields
                .iter()
                .find(|(name, _)| name.as_ref() == "fixture_id")
        })
        .and_then(|(_, value)| {
            if let ProtocolJsonValue::String(value) = value {
                Some(value.as_ref())
            } else {
                None
            }
        })
        .unwrap_or_default()
}

#[cfg(test)]
mod when_installed_policy_is_validated_tests {
    use super::*;

    #[rstest::rstest]
    #[case::current_revision("1", true)]
    #[case::zero_revision("0", false)]
    #[case::negative_revision("-1", false)]
    #[case::next_integer_revision("2", false)]
    #[case::fractional_revision("1.0", false)]
    #[case::multi_digit_revision("10", false)]
    fn should_admit_only_supported_semantics_when_the_installed_judging_policy_is_read(
        #[case] revision: &str,
        #[case] supported: bool,
    ) {
        // Given: a tolerance decision with one explicit revision.
        let bytes = format!("{{\"decision_id\":\"TOL-001\",\"revision\":{revision}}}");
        // When: the current policy reader validates the installed semantic decision.
        let actual = validate_tolerance_policy(bytes.as_bytes());
        // Then: only revision 1 is admitted; unsupported revisions refuse.
        assert_eq!(actual.is_ok(), supported);
    }
}

#[cfg(test)]
mod when_unresolved_selftest_slots_are_projected_tests {
    use super::*;

    #[rstest::rstest]
    #[case::foreign_contract(
        "foreign",
        "TOL-001",
        r#"[{"requirement_id":"slot"}]"#,
        "unresolved evidence generating tolerance differs"
    )]
    #[case::foreign_decision(
        "kamerton:tolerance:1.0",
        "GRAPH-001",
        r#"[{"requirement_id":"slot"}]"#,
        "unresolved evidence generating tolerance differs"
    )]
    #[case::empty_closure(
        "kamerton:tolerance:1.0",
        "TOL-001",
        "[]",
        "template array must be nonempty"
    )]
    #[case::empty_slot(
        "kamerton:tolerance:1.0",
        "TOL-001",
        r#"[{"requirement_id":""}]"#,
        "original asset has no unique unresolved requirement closure"
    )]
    fn should_refuse_the_exact_asset_fault_when_unresolved_slots_are_projected(
        #[case] contract: &str,
        #[case] decision: &str,
        #[case] requirements: &str,
        #[case] reason: &str,
    ) {
        // Given: exact authenticated bytes with one invalid requirement or policy field.
        let bytes = format!(
            r#"{{"contract_id":"{contract}","payload":{{"tolerance_decision_id":"{decision}","route_envelope_requirements":{requirements}}}}}"#
        );
        let reference = super::super::ArtifactReference::new(
            "tolerance".into(),
            "kamerton:tolerance:1.0".into(),
            "application/json".into(),
            "tolerance.json".into(),
            bytes.len().to_string().into(),
            sha256_hex(bytes.as_bytes()).into(),
        );
        // When: the unbound-route projection checks the original asset closure.
        let observed = unresolved_envelopes(bytes.as_bytes(), &reference);
        // Then: authentication does not conceal an invalid contract, decision or missing slot.
        assert_eq!(observed.err().as_deref(), Some(reason));
    }

    #[test]
    fn should_project_only_authenticated_missing_slots_when_the_route_binding_is_empty()
    -> Result<(), Box<dyn std::error::Error>> {
        // Given: original requirement IDs, including non-ASCII UTF-8 ordering, and exact bytes.
        let bytes = r#"{"contract_id":"kamerton:tolerance:1.0","payload":{"tolerance_decision_id":"TOL-001","route_envelope_requirements":[{"requirement_id":"é"},{"requirement_id":"z"}]}}"#;
        let reference = super::super::ArtifactReference::new(
            "tolerance".into(),
            "kamerton:tolerance:1.0".into(),
            "application/json".into(),
            "tolerance.json".into(),
            bytes.len().to_string().into(),
            sha256_hex(bytes.as_bytes()).into(),
        );
        // When: the reader authenticates an actual empty binding state without evaluating math.
        let result = unresolved_envelopes(bytes.as_bytes(), &reference)?;
        // Then: the existing closed reason carries only the sorted original missing IDs.
        let ids = array(field(&result, "detail_ids")?)?;
        assert_eq!(
            ids.iter().map(text).collect::<Result<Vec<_>, _>>()?,
            ["z", "é"]
        );
        assert_eq!(text(field(&result, "status")?)?, "no_evidence");
        assert_eq!(
            text(field(&result, "reason_id")?)?,
            "unresolved_elementary_function_envelope"
        );
        assert!(unresolved_envelopes(&[], &reference).is_err());
        let duplicate = bytes.replace("é", "z");
        let duplicate_reference = super::super::ArtifactReference::new(
            "tolerance".into(),
            "kamerton:tolerance:1.0".into(),
            "application/json".into(),
            "tolerance.json".into(),
            duplicate.len().to_string().into(),
            sha256_hex(duplicate.as_bytes()).into(),
        );
        assert!(unresolved_envelopes(duplicate.as_bytes(), &duplicate_reference).is_err());
        Ok(())
    }
}

#[cfg(test)]
#[path = "when_selftest_tolerance_rows_are_read_tests.rs"]
mod when_selftest_tolerance_rows_are_read_tests;
