//! Current tolerance policy validation against the declared decision identifier and revision.

use super::{ProtocolJsonValue, SelftestFixtureError, field, text};

pub(super) fn validate(bytes: &[u8]) -> Result<(), SelftestFixtureError> {
    let decision = super::super::parse_json(bytes)
        .map_err(|_| SelftestFixtureError("installed judging policy is invalid; Why: policy JSON cannot be interpreted; Fix: restore the approved current TOL-001 decision Non-waivable: do not substitute an unapproved policy or skip this check; restore the approved decision or obtain the required decision/consumer review."))?;
    let identifier = field(&decision, "decision_id").and_then(text).map_err(|_| SelftestFixtureError(
        "installed judging policy decision_id is absent or malformed; Why: its meaning cannot be selected; Fix: restore the approved spec/decisions/TOL-001.json Non-waivable: do not substitute an unapproved policy or skip this check; restore the approved decision or obtain the required decision/consumer review.",
    ))?;
    if identifier != "TOL-001" {
        return Err(SelftestFixtureError(
            "generation policy decision differs; Why: these selftest comparisons require TOL-001; Fix: use the approved current tolerance policy, not a foreign decision Non-waivable: do not substitute an unapproved policy or skip this check; restore the approved decision or obtain the required decision/consumer review.",
        ));
    }
    let revision = field(&decision, "revision").map_err(|_| SelftestFixtureError(
        "installed judging policy revision is absent; Why: the supported semantics cannot be checked; Fix: restore the approved spec/decisions/TOL-001.json Non-waivable: do not substitute an unapproved policy or skip this check; restore the approved decision or obtain the required decision/consumer review.",
    ))?;
    if revision != &ProtocolJsonValue::Number("1".into()) {
        return Err(SelftestFixtureError(
            "selftest judging policy is unsupported; Why: this reader implements revision 1 semantics; Fix: restore the approved TOL-001 or review the new policy consumer together with its decision Non-waivable: do not substitute an unapproved policy or skip this check; restore the approved decision or obtain the required decision/consumer review.",
        ));
    }
    Ok(())
}

#[cfg(test)]
#[path = "tolerance_policy/when_analytic_generation_is_selected_tests.rs"]
mod when_analytic_generation_is_selected_tests;
