//! Source declaration controls, not selftest execution or numerical qualification.

use super::super::operation_error::OperationFailureClass;
use super::{
    super::snapshot::report_value, declared_selftest, declared_selftest_test_support::fixture,
};
use kamerton_contracts::v1::{ProtocolJsonValue, canonicalize_protocol_json};
use kamerton_cryptography::sha256_hex;
use rstest::rstest;

type TestResult = Result<(), Box<dyn std::error::Error>>;

#[test]
fn should_decode_current_rows_under_the_installed_judges_generation_policy() -> TestResult {
    // Given: authenticated retained data, not a production-admission bypass or invented answer.
    let bytes = declared_selftest::retained_inventory();
    let document = super::super::json_parser::parse_json(bytes)?;
    kamerton_contracts::v1::validate_selftest_judging_policy(include_bytes!(
        "../../../../../../spec/decisions/TOL-001.json"
    ))?;
    let artifacts = report_value::array(report_value::field(&document, "artifacts")?)?
        .iter()
        .map(|value| report_value::digest(report_value::field(value, "sha256")?))
        .collect::<Result<Vec<_>, _>>()?;
    // When: the representation owner validates actual current policy and template declarations.
    let rows = kamerton_contracts::v1::decode_selftest_route_templates(
        report_value::field(&document, "route_templates")?,
        &artifacts,
    )?;
    // Then: all four current templates retain their analytic provenance, without grading.
    assert_eq!(rows.len(), 4);
    assert_eq!(
        rows.iter()
            .map(|row| row.numeric_mode())
            .collect::<Vec<_>>(),
        ["bf16", "fp32", "bf16", "fp32"]
    );
    Ok(())
}

#[test]
fn should_refuse_relabelled_asset_policy_without_relying_on_stale_inventory_admission() -> TestResult
{
    // Given: authenticated retained rows with one row relabelled as the installed judge.
    let mut document =
        super::super::json_parser::parse_json(declared_selftest::retained_inventory())?;
    kamerton_contracts::v1::validate_selftest_judging_policy(include_bytes!(
        "../../../../../../spec/decisions/TOL-001.json"
    ))?;
    let artifacts = report_value::array(report_value::field(&document, "artifacts")?)?
        .iter()
        .map(|value| report_value::digest(report_value::field(value, "sha256")?).map(str::to_owned))
        .collect::<Result<Vec<_>, _>>()?;
    let templates = member_mut(&mut document, "route_templates")?;
    let ProtocolJsonValue::Array(rows) = templates else {
        return Err("test templates absent".into());
    };
    let comparisons = member_mut(member_mut(&mut rows[0], "row")?, "comparison")?;
    let ProtocolJsonValue::Array(entries) = member_mut(comparisons, "comparisons")? else {
        return Err("test comparisons absent".into());
    };
    *member_mut(
        member_mut(&mut entries[0], "tolerance_decision")?,
        "decision_id",
    )? = string("GRAPH-001");
    // When: the actual pure decoder reads the substituted decision field in this row.
    let failure = kamerton_contracts::v1::decode_selftest_route_templates(
        templates,
        &artifacts.iter().map(String::as_str).collect::<Vec<_>>(),
    )
    .err()
    .ok_or("relabelled asset accepted")?;
    // Then: its specific generation-policy branch refuses, without reaching production pin guards.
    assert!(failure.to_string().contains("asset generation policy"));
    Ok(())
}

#[test]
fn should_refuse_foreign_decision_when_the_current_tolerance_policy_is_required() -> TestResult {
    // Given: a syntactically valid foreign decision under the current revision.
    // When: the same policy reader resolves that semantic declaration.
    let failure = kamerton_contracts::v1::validate_selftest_judging_policy(
        br#"{"decision_id":"GRAPH-001","revision":7}"#,
    )
    .err()
    .ok_or("third judge accepted")?;
    // Then: the typed installed-policy mismatch refuses before template parsing or grading.
    assert!(
        failure
            .to_string()
            .starts_with("generation policy decision differs")
    );
    assert!(failure.to_string().contains("Why:") && failure.to_string().contains("Fix:"));
    Ok(())
}

#[test]
fn should_refuse_substituted_real_inventory_bytes_before_roster_expansion() -> TestResult {
    // Given: the production inventory, a shortened copy and a same-length content substitution.
    let bytes = kamerton_contracts::v1::SELFTEST_BUILD_INVENTORY;
    let mut substituted = bytes.to_vec();
    substituted[0] ^= 1;
    assert_eq!(substituted.len(), bytes.len());
    // When: the capabilities guard receives the independent extent and content substitutions.
    // Then: neither substitution produces the build-owned roster identity.
    for invalid in [&bytes[..bytes.len() - 1], substituted.as_slice()] {
        let failure = declared_selftest::build_owned_digest_from(invalid)
            .err()
            .ok_or("substituted production inventory accepted")?;
        assert!(matches!(failure.class, OperationFailureClass::Io));
    }
    assert_eq!(
        declared_selftest::build_owned_digest_from(bytes)?,
        declared_selftest::build_owned_digest()?
    );
    Ok(())
}

#[test]
fn should_refuse_noncanonical_inventory_when_build_metadata_is_admitted() -> TestResult {
    // Given: current metadata with an extra JSON whitespace byte.
    let mut noncanonical = declared_selftest::retained_inventory().to_vec();
    noncanonical.push(b'\n');
    // When: direct inventory admission reads the noncanonical representation.
    let failure = declared_selftest::admit_build_inventory(&noncanonical)
        .err()
        .ok_or("noncanonical inventory accepted")?;
    // Then: the representation rule rejects it without a static byte-count or digest pin.
    assert!(matches!(failure.class, OperationFailureClass::Io));
    assert!(
        failure
            .message
            .starts_with("build fixture inventory is not canonical")
    );
    assert!(failure.message.contains("Why:") && failure.message.contains("Fix:"));
    Ok(())
}

#[test]
fn should_expand_exact_two_admitted_routes_to_eight_ordered_rows() -> TestResult {
    // Given: structurally complete templates using retained identity declarations.
    let document = fixture()?;
    // When: the rust_educational build-owned route census expands both declared numerical modes.
    let bytes = declared_selftest::expand(&document)?;
    let projected = super::super::json_parser::parse_json(&bytes)?;
    let rows = report_value::array(&projected)?;
    // Then: four common plus four route rows are canonical and bind exact complete execution.
    assert_eq!(rows.len(), 8);
    assert_eq!(canonicalize_protocol_json(&projected)?, bytes);
    let ids = rows
        .iter()
        .map(|row| report_value::text(report_value::field(row, "fixture_id")?))
        .collect::<Result<Vec<_>, _>>()?;
    assert!(ids.windows(2).all(|pair| pair[0] < pair[1]));
    for execution in super::super::protocol::execution_resolution::admitted_executions() {
        assert!(
            super::super::protocol::execution_resolution::resolve_execution(&execution).is_ok()
        );
        let route = execution.to_protocol_json();
        let digest = sha256_hex(&canonicalize_protocol_json(&route)?);
        for purpose in ["graph_case1a_forward_backward", "optimizer_apply_kat"] {
            let id = format!("{purpose}__{digest}");
            let row = rows
                .iter()
                .find(|row| {
                    report_value::field(row, "fixture_id")
                        .and_then(report_value::text)
                        .ok()
                        == Some(id.as_str())
                })
                .ok_or("expanded row absent")?;
            let comparison = report_value::field(row, "comparison")?;
            assert_eq!(
                canonicalize_protocol_json(report_value::field(comparison, "admitted_route")?)?,
                canonicalize_protocol_json(&route)?,
            );
            assert_eq!(
                report_value::text(report_value::field(row, "purpose")?)?,
                purpose
            );
        }
    }
    Ok(())
}

#[test]
fn should_project_current_route_roster_when_pinned_inventory_is_expanded() -> TestResult {
    // Given: the retained stored-answer inventory and admitted routes.
    let document =
        declared_selftest::admit_build_inventory(declared_selftest::retained_inventory())?;
    // When: the actual source-owned expansion creates its declaration, not stored numerical answers.
    let roster = declared_selftest::expand(&document)?;
    let parsed = super::super::json_parser::parse_json(&roster)?;
    let rows = report_value::array(&parsed)?;
    // Then: the true roster is canonical and binds eleven-field admitted routes.
    assert_eq!(canonicalize_protocol_json(&parsed)?, roster);
    let mut configurations = std::collections::BTreeSet::new();
    for row in rows {
        let comparison = report_value::field(row, "comparison")?;
        let Ok(route) = report_value::field(comparison, "admitted_route") else {
            continue;
        };
        let ProtocolJsonValue::Object(fields) = route else {
            return Err("admitted_route is not an object".into());
        };
        assert_eq!(fields.len(), 11);
        assert!(
            !fields
                .iter()
                .any(|(key, _)| key.as_ref() == "execution_mode")
        );
        configurations.insert(report_value::text(report_value::field(
            route,
            "configuration_id",
        )?)?);
    }
    assert_eq!(
        configurations,
        std::collections::BTreeSet::from([
            "rust_educational_cpu_scalar_bf16",
            "rust_educational_cpu_scalar_fp32",
        ])
    );
    Ok(())
}

#[test]
fn should_admit_metadata_changes_when_current_consumed_meanings_are_unchanged() -> TestResult {
    // Given: current inventory metadata with a different valid generator identifier.
    let mut document =
        super::super::json_parser::parse_json(declared_selftest::retained_inventory())?;
    let generation = member_mut(&mut document, "generation_identity")?;
    *member_mut(generation, "generator_id")? = string("independent_generator_v1");
    let bytes = canonicalize_protocol_json(&document)?;
    // When: the sole current-generation reader admits this declaration.
    let admitted = declared_selftest::admit_build_inventory(&bytes)?;
    // Then: metadata is not a repository fingerprint; all numerical roster rows remain intact.
    assert_eq!(
        declared_selftest::expand(&admitted)?,
        declared_selftest::expand(&fixture()?)?
    );
    Ok(())
}

#[test]
fn should_bind_current_retained_inventory_to_complete_declared_roster() -> TestResult {
    // Given: the exact shared materialization retained under the installed decision set.
    let bytes = kamerton_contracts::v1::SELFTEST_BUILD_INVENTORY;
    let document = declared_selftest::admit_build_inventory(bytes)?;
    // When: expansion uses the same finite routes admitted by ordinary dispatch.
    let roster = declared_selftest::expand(&document)?;
    let rows = super::super::json_parser::parse_json(&roster)?;
    // Then: the published identity describes all eight rows, not the inventory itself.
    assert_eq!(report_value::array(&rows)?.len(), 8);
    assert_eq!(
        declared_selftest::build_owned_digest()?,
        Some(sha256_hex(&roster))
    );
    assert_ne!(sha256_hex(&roster), sha256_hex(bytes));
    Ok(())
}

#[rstest]
#[case::missing("missing", "route template inventory must have four rows")]
#[case::reordered("reordered", "route template mode or order invalid")]
#[case::duplicate("duplicate", "route template mode or order invalid")]
#[case::foreign_mode("foreign_mode", "route template mode or order invalid")]
#[case::missing_input("missing_input", "route row definition or input identity invalid")]
#[case::wrong_tol(
    "wrong_tol",
    "comparison asset generation policy differs from its retained declaration"
)]
fn should_refuse_incomplete_reordered_and_substituted_route_templates(
    #[case] fault: &str,
    #[case] expected: &str,
) -> TestResult {
    // Given: one structural declaration and single malformed template substitutions.
    let mut document = fixture()?;
    let templates = member_mut(&mut document, "route_templates")?;
    let ProtocolJsonValue::Array(templates) = templates else {
        return Err("test array absent".into());
    };
    match fault {
        "missing" => {
            *templates = templates[..3].to_vec().into();
        }
        "reordered" => templates.swap(0, 1),
        "duplicate" => templates[1] = templates[0].clone(),
        "foreign_mode" => *member_mut(&mut templates[0], "numeric_mode")? = string("fp16"),
        "missing_input" => {
            *member_mut(member_mut(&mut templates[0], "row")?, "input_sha256")? =
                string(&"0".repeat(64))
        }
        _ => {
            let comparison = member_mut(member_mut(&mut templates[0], "row")?, "comparison")?;
            let ProtocolJsonValue::Array(entries) = member_mut(comparison, "comparisons")? else {
                return Err("test comparisons absent".into());
            };
            *member_mut(
                member_mut(&mut entries[0], "tolerance_decision")?,
                "decision_id",
            )? = string("GRAPH-001");
        }
    }
    // When: the complete declaration with one malformed route template is expanded.
    // Then: expansion fails without omitting or relabeling the route row.
    let failure = declared_selftest::expand(&document).err().ok_or(fault)?;
    assert!(
        matches!(failure.class, OperationFailureClass::Io),
        "{fault}"
    );
    assert_eq!(failure.message, expected, "{fault}");
    Ok(())
}

#[rstest]
#[case::variant("variant", "both optimizer variants are required")]
#[case::step("step", "four optimizer applies are required")]
#[case::group("group", "optimizer group order invalid")]
#[case::state("state", "fixture object required")]
#[case::graph_phase("graph_phase", "fixture object fields are not closed and unique")]
#[case::digest_only("digest_only", "route comparison must retain numerical evidence")]
fn should_refuse_missing_q8_apply_group_or_state_reference(
    #[case] fault: &str,
    #[case] expected: &str,
) -> TestResult {
    // Given: the optimizer declaration with each independently incomplete required portion.
    let mut document = fixture()?;
    let ProtocolJsonValue::Array(templates) = member_mut(&mut document, "route_templates")? else {
        return Err("test templates absent".into());
    };
    let comparison = member_mut(member_mut(&mut templates[2], "row")?, "comparison")?;
    if fault == "digest_only" {
        *member_mut(comparison, "kind")? = string("exact_bytes");
    } else {
        alter_optimizer(comparison, fault)?;
    }
    // When: expansion receives the independently incomplete optimizer declaration.
    // Then: required optimizer coverage cannot disappear inside a graph-shaped row.
    let failure = declared_selftest::expand(&document).err().ok_or(fault)?;
    assert!(
        matches!(failure.class, OperationFailureClass::Io),
        "{fault}"
    );
    assert_eq!(failure.message, expected, "{fault}");
    Ok(())
}

fn alter_optimizer(comparison: &mut ProtocolJsonValue, fault: &str) -> TestResult {
    let ProtocolJsonValue::Array(variants) = member_mut(comparison, "variants")? else {
        return Err("test variants absent".into());
    };
    if fault == "variant" {
        *variants = variants[..1].to_vec().into();
        return Ok(());
    }
    let ProtocolJsonValue::Array(steps) = member_mut(&mut variants[1], "steps")? else {
        return Err("test steps absent".into());
    };
    if fault == "step" {
        *steps = steps[..3].to_vec().into();
        return Ok(());
    }
    if fault == "state" {
        *member_mut(&mut steps[0], "expected_state")? = ProtocolJsonValue::Null;
        return Ok(());
    }
    let ProtocolJsonValue::Array(groups) = member_mut(&mut steps[0], "groups")? else {
        return Err("test groups absent".into());
    };
    if fault == "group" {
        groups.swap(0, 1);
        return Ok(());
    }
    let ProtocolJsonValue::Array(entries) = member_mut(&mut groups[0], "comparisons")? else {
        return Err("test entries absent".into());
    };
    let ProtocolJsonValue::Object(fields) = &mut entries[0] else {
        return Err("test comparison absent".into());
    };
    let mut altered = fields.to_vec();
    altered.push(("phase".into(), string("canonical_forward_v1")));
    *fields = altered.into();
    Ok(())
}

fn member_mut<'value>(
    value: &'value mut ProtocolJsonValue,
    name: &str,
) -> Result<&'value mut ProtocolJsonValue, Box<dyn std::error::Error>> {
    let ProtocolJsonValue::Object(fields) = value else {
        return Err("test object absent".into());
    };
    fields
        .iter_mut()
        .find(|(key, _)| key.as_ref() == name)
        .map(|(_, value)| value)
        .ok_or_else(|| "test field absent".into())
}

fn string(value: &str) -> ProtocolJsonValue {
    ProtocolJsonValue::String(value.into())
}
