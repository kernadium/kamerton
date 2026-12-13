//! Closed shared route templates, before engine-owned admitted-route expansion.

use super::selftest_fixtures::{SelftestFixtureError, closed, digest, field, text};
use super::{ENGINE_PROTOCOL_CONTRACT_ID, ProtocolJsonValue};

#[path = "selftest_template_comparisons.rs"]
mod comparisons;
#[path = "selftest_template_optimizer.rs"]
mod optimizer;

/// One validated immutable graph or optimizer template, not a numerical verdict.
#[derive(Clone, Debug, PartialEq)]
pub struct SelftestRouteTemplate {
    numeric_mode: Box<str>,
    row: ProtocolJsonValue,
}

impl SelftestRouteTemplate {
    /// Returns the retained fixture numerical mode, before engine route selection.
    #[must_use]
    pub fn numeric_mode(&self) -> &str {
        &self.numeric_mode
    }

    /// Returns the complete closed row without a fabricated route identity.
    #[must_use]
    pub fn row(&self) -> &ProtocolJsonValue {
        &self.row
    }
}

/// Validates exactly graph BF16/FP32 then optimizer BF16/FP32 templates.
///
/// The caller authenticates the inventory before supplying runtime artifact identities.
/// This representation reader neither loads artifacts nor executes math.
pub fn decode_selftest_route_templates(
    value: &ProtocolJsonValue,
    artifact_digests: &[&str],
) -> Result<Vec<SelftestRouteTemplate>, SelftestFixtureError> {
    let templates = array(value)?;
    let definitions = [
        ("graph_case1a_forward_backward", "bf16"),
        ("graph_case1a_forward_backward", "fp32"),
        ("optimizer_apply_kat", "bf16"),
        ("optimizer_apply_kat", "fp32"),
    ];
    if templates.len() != definitions.len() {
        return Err(SelftestFixtureError(
            "route template inventory must have four rows",
        ));
    }
    templates
        .iter()
        .zip(definitions)
        .map(|(template, (name, mode))| {
            closed(template, &["numeric_mode", "row"])?;
            if text(field(template, "numeric_mode")?)? != mode {
                return Err(SelftestFixtureError("route template mode or order invalid"));
            }
            let row = field(template, "row")?;
            decode_row(row, name, artifact_digests)?;
            Ok(SelftestRouteTemplate {
                numeric_mode: mode.into(),
                row: row.clone(),
            })
        })
        .collect()
}

fn decode_row(
    value: &ProtocolJsonValue,
    name: &str,
    artifacts: &[&str],
) -> Result<(), SelftestFixtureError> {
    closed(
        value,
        &[
            "fixture_id",
            "purpose",
            "contract_id",
            "input_sha256",
            "comparison",
        ],
    )?;
    if text(field(value, "fixture_id")?)? != name
        || text(field(value, "purpose")?)? != name
        || text(field(value, "contract_id")?)? != ENGINE_PROTOCOL_CONTRACT_ID
        || !artifacts.contains(&digest(field(value, "input_sha256")?)?)
    {
        return Err(SelftestFixtureError(
            "route row definition or input identity invalid",
        ));
    }
    let comparison = field(value, "comparison")?;
    let graph = name == "graph_case1a_forward_backward";
    let entries = if graph { "comparisons" } else { "variants" };
    closed(comparison, &["kind", entries])?;
    if text(field(comparison, "kind")?)? != "numerical" {
        return Err(SelftestFixtureError(
            "route comparison must retain numerical evidence",
        ));
    }
    if graph {
        comparisons::validate(field(comparison, entries)?, true)
    } else {
        optimizer::validate(field(comparison, entries)?, artifacts)
    }
}

pub(super) fn array(
    value: &ProtocolJsonValue,
) -> Result<&[ProtocolJsonValue], SelftestFixtureError> {
    match value {
        ProtocolJsonValue::Array(values) if !values.is_empty() => Ok(values),
        _ => Err(SelftestFixtureError("template array must be nonempty")),
    }
}

pub(super) fn positive(value: &ProtocolJsonValue) -> Result<&str, SelftestFixtureError> {
    let value = text(value)?;
    if value
        .parse::<u64>()
        .ok()
        .is_none_or(|number| number == 0 || number.to_string() != value)
    {
        return Err(SelftestFixtureError(
            "template count must be a positive canonical u64",
        ));
    }
    Ok(value)
}
