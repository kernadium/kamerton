//! Typed transport-result checks only: an explicit NoEvidence is never a numerical PASS.

use std::collections::BTreeSet;

use kamerton_contracts::v1::ProtocolJsonValue;

#[path = "result/calibration_closure.rs"]
pub(crate) mod calibration_closure;
#[cfg(test)]
#[path = "result/when_result_is_validated_tests.rs"]
mod when_result_is_validated_tests;

/// Requires a nonempty, closed graph response; explicit missing evidence remains nonPASS.
///
/// # Errors
/// Refuses failed comparisons, malformed phases or an incomplete missing-evidence response.
pub(crate) fn require_graph_results(value: &ProtocolJsonValue) -> Result<(), String> {
    let phases = array(value)?;
    // Derived from the closed graph transport: one forward and one backward response.
    if phases.len() != 2 {
        return Err("canonical graph phase response closure differs".into());
    }
    for (phase, expected) in phases.iter().zip(["forward", "backward"]) {
        if text(field(phase, "phase")?)? != expected {
            return Err("canonical graph phase response order differs".into());
        }
        let roles = array(field(phase, "roles")?)?;
        if roles.is_empty() {
            return Err("canonical graph response contains zero comparisons".into());
        }
        let mut names = BTreeSet::new();
        for role in roles {
            let name = text(field(role, "stored_name")?)?;
            if name.is_empty() || !names.insert(name) {
                return Err("canonical graph response role is empty or repeated".into());
            }
            require_named_diagnostic(Some(name), field(role, "result")?)?;
        }
    }
    Ok(())
}

/// Requires a complete optimizer response, preserving explicit missing evidence as nonPASS.
///
/// # Errors
/// Refuses failed/empty comparisons, exact failures or malformed missing-evidence responses.
pub(crate) fn require_optimizer_result(value: &ProtocolJsonValue) -> Result<(), String> {
    let result = field(value, "result")?;
    match text(field(result, "status")?)? {
        "no_evidence" => require_refusal(result),
        "pass" => {
            let comparisons = array(field(result, "comparisons")?)?;
            if comparisons.is_empty()
                || !array(field(result, "exact_failure_reason_ids")?)?.is_empty()
            {
                return Err(
                    "canonical optimizer response has no comparisons or exact failures".into(),
                );
            }
            for diagnostic in comparisons {
                require_named_diagnostic(None, diagnostic)?;
            }
            Ok(())
        }
        "fail" => Err(format_optimizer_failure(result)),
        _ => Err("canonical optimizer judgment has an unknown disposition".into()),
    }
}

#[cfg(test)]
fn require_diagnostic(value: &ProtocolJsonValue) -> Result<(), String> {
    require_named_diagnostic(None, value)
}

fn require_named_diagnostic(role: Option<&str>, value: &ProtocolJsonValue) -> Result<(), String> {
    if let Ok(status) = field(value, "status") {
        if text(status)? != "no_evidence" {
            return Err("canonical role response has an unknown disposition".into());
        }
        return require_refusal(value);
    }
    if field(value, "passed")? != &ProtocolJsonValue::Boolean(true) {
        return Err(format_diagnostic_failure(role, value));
    }
    Ok(())
}

fn format_optimizer_failure(result: &ProtocolJsonValue) -> String {
    let mut details = Vec::new();
    if let Ok(comparisons) = field(result, "comparisons").and_then(array) {
        for diagnostic in comparisons {
            if diagnostic.object_member("passed") != Some(&ProtocolJsonValue::Boolean(true)) {
                details.push(format_diagnostic_failure(None, diagnostic));
            }
        }
    }
    if let Ok(exact) = field(result, "exact_failure_reason_ids").and_then(array)
        && !exact.is_empty()
    {
        details.push(format!(
            "exact_failure_reason_ids=[{}]",
            join_scalars(exact)
        ));
    }
    if details.is_empty() {
        return "canonical optimizer judgment failed".into();
    }
    details.join("; ")
}

fn format_diagnostic_failure(role: Option<&str>, value: &ProtocolJsonValue) -> String {
    let label = role
        .or_else(|| {
            value
                .object_member("comparison_id")
                .and_then(|item| text(item).ok())
        })
        .unwrap_or("unnamed");
    let reasons = value
        .object_member("failure_reason_ids")
        .and_then(|item| array(item).ok())
        .map_or_else(String::new, join_scalars);
    if let Some(violation @ ProtocolJsonValue::Object(_)) =
        value.object_member("elementwise_violation")
    {
        let flat_index = format_scalar(violation.object_member("flat_index"));
        let coords = violation
            .object_member("element_index")
            .and_then(|item| array(item).ok())
            .map_or_else(String::new, join_scalars);
        let expected = format_scalar(violation.object_member("expected"));
        let actual = format_scalar(violation.object_member("actual"));
        let limit = format_scalar(violation.object_member("limit"));
        return format!(
            "canonical numerical role judgment failed ({label}): reasons=[{reasons}] index={flat_index}([{coords}]) expected={expected} actual={actual} limit={limit}"
        );
    }
    let index = format_scalar(value.object_member("first_violating_flat_index"));
    let reference_rms = format_scalar(value.object_member("reference_norm"));
    let rms_error = format_scalar(value.object_member("error_norm"));
    let rms_limit = format_scalar(value.object_member("effective_limit"));
    let max_abs_limit = format_scalar(value.object_member("max_abs_limit"));
    format!(
        "canonical numerical role judgment failed ({label}): reasons=[{reasons}] index={index} reference_rms={reference_rms} rms_error={rms_error} rms_limit={rms_limit} max_abs_limit={max_abs_limit}"
    )
}

fn format_scalar(value: Option<&ProtocolJsonValue>) -> String {
    match value {
        Some(ProtocolJsonValue::Number(raw)) => raw.to_string(),
        Some(ProtocolJsonValue::String(raw)) => raw.to_string(),
        Some(ProtocolJsonValue::Boolean(flag)) => flag.to_string(),
        Some(ProtocolJsonValue::Null) | None => "none".into(),
        Some(ProtocolJsonValue::Array(items)) => format!("[{}]", join_scalars(items)),
        Some(ProtocolJsonValue::Object(_)) => "{...}".into(),
    }
}

fn join_scalars(values: &[ProtocolJsonValue]) -> String {
    values
        .iter()
        .map(|item| format_scalar(Some(item)))
        .collect::<Vec<_>>()
        .join(",")
}

fn require_refusal(value: &ProtocolJsonValue) -> Result<(), String> {
    if field(value, "passed").is_ok() || text(field(value, "reason_id")?)?.is_empty() {
        return Err("canonical NoEvidence reason is absent".into());
    }
    let details =
        field(value, "unresolved_requirement_ids").or_else(|_| field(value, "detail_ids"))?;
    if array(details)?.is_empty() {
        return Err("canonical NoEvidence details are absent".into());
    }
    for detail in array(details)? {
        if text(detail)?.is_empty() {
            return Err("canonical NoEvidence detail is empty".into());
        }
    }
    Ok(())
}

fn field<'value>(
    value: &'value ProtocolJsonValue,
    name: &str,
) -> Result<&'value ProtocolJsonValue, String> {
    value
        .object_member(name)
        .ok_or_else(|| format!("canonical response field {name} is absent"))
}

fn array(value: &ProtocolJsonValue) -> Result<&[ProtocolJsonValue], String> {
    match value {
        ProtocolJsonValue::Array(values) => Ok(values),
        _ => Err("canonical response is not an array".into()),
    }
}

fn text(value: &ProtocolJsonValue) -> Result<&str, String> {
    match value {
        ProtocolJsonValue::String(value) => Ok(value),
        _ => Err("canonical response is not text".into()),
    }
}
