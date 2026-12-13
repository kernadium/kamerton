//! Calibration inventory slicing, per-role outcome extraction, and two-way closure checks.

use std::collections::{BTreeMap, BTreeSet};

use kamerton_contracts::v1::ProtocolJsonValue;

use super::{array, field, require_graph_results, require_optimizer_result, require_refusal, text};

/// Canonical six-field identity tying one engine observation to a calibration row.
#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(crate) struct StoredRoleKey {
    pub(crate) case_id: String,
    pub(crate) roster_id: String,
    pub(crate) numeric_mode: String,
    pub(crate) phase_id: String,
    pub(crate) family: String,
    pub(crate) role: String,
}

/// Disposition reported by the ONE canonical Python judge for one role.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) enum RoleDisposition {
    Passed,
    NoEvidence { reason_id: String },
    Failed { failure_reason_ids: Vec<String> },
}

/// One judged role linked to its canonical key.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct RoleOutcome {
    pub(crate) key: StoredRoleKey,
    pub(crate) disposition: RoleDisposition,
}

/// Tallied two-way closure result against the canonical calibration registry.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct CalibrationClosure {
    pub(crate) passed: usize,
    pub(crate) no_evidence: usize,
}

/// Observed counts across one or more phases of a scenario.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct RoleDispositionTally {
    pub(crate) total: usize,
    pub(crate) passed: usize,
    pub(crate) no_evidence: usize,
    pub(crate) failed: usize,
}

/// Whether response decoding enforces passing transport verdicts or records failures for controls.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum JudgmentEnforcement {
    EnforcePassing,
    RecordAll,
}

/// Parsed per-role optimizer evaluation alongside any exact whole-asset refusal reasons.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct ParsedOptimizerOutcomes {
    pub(crate) outcomes: Vec<RoleOutcome>,
    pub(crate) exact_failures: Vec<String>,
}

/// Case and phase metadata binding a judge response back to its authenticated request.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PhaseOutcomeContext<'a> {
    pub(crate) case_id: &'a str,
    pub(crate) roster_id: &'a str,
    pub(crate) numeric_mode: &'a str,
    pub(crate) phase_id: &'a str,
    pub(crate) manifest_sha256: &'a str,
}

/// Parses the JSON array emitted by `transport::load_calibration_rows`.
///
/// # Errors
/// Refuses non-array payloads, missing fields, non-boolean screens, or duplicate role keys.
pub(crate) fn parse_calibration_rows(
    payload: &ProtocolJsonValue,
) -> Result<BTreeMap<StoredRoleKey, bool>, String> {
    let rows = array(payload)?;
    if rows.is_empty() {
        return Err("canonical calibration inventory is empty".into());
    }
    let mut inventory = BTreeMap::new();
    for row in rows {
        let key = StoredRoleKey {
            case_id: text(field(row, "case_id")?)?.to_owned(),
            roster_id: text(field(row, "roster_id")?)?.to_owned(),
            numeric_mode: text(field(row, "numeric_mode")?)?.to_owned(),
            phase_id: text(field(row, "phase_id")?)?.to_owned(),
            family: text(field(row, "family")?)?.to_owned(),
            role: text(field(row, "role")?)?.to_owned(),
        };
        let ProtocolJsonValue::Boolean(control_screen_met) = field(row, "control_screen_met")?
        else {
            return Err("control_screen_met is not a boolean".into());
        };
        if inventory.insert(key, *control_screen_met).is_some() {
            return Err("duplicate canonical calibration row".into());
        }
    }
    Ok(inventory)
}

/// Extracts the exact calibration sub-slice for one optional scenario, numeric mode, and families.
pub(crate) fn slice_calibration_rows(
    inventory: &BTreeMap<StoredRoleKey, bool>,
    roster_id: Option<&str>,
    numeric_mode: &str,
    families: &[&str],
) -> BTreeMap<StoredRoleKey, bool> {
    inventory
        .iter()
        .filter(|(key, _)| {
            roster_id.is_none_or(|expected| key.roster_id == expected)
                && key.numeric_mode == numeric_mode
                && (families.is_empty() || families.contains(&key.family.as_str()))
        })
        .map(|(key, &met)| (key.clone(), met))
        .collect()
}

/// Extracts the exact calibration sub-slice for one scenario, numeric mode, phase, and families.
pub(crate) fn slice_calibration_phase(
    inventory: &BTreeMap<StoredRoleKey, bool>,
    roster_id: &str,
    numeric_mode: &str,
    phase_id: &str,
    families: &[&str],
) -> BTreeMap<StoredRoleKey, bool> {
    inventory
        .iter()
        .filter(|(key, _)| {
            key.roster_id == roster_id
                && key.numeric_mode == numeric_mode
                && key.phase_id == phase_id
                && families.contains(&key.family.as_str())
        })
        .map(|(key, &met)| (key.clone(), met))
        .collect()
}

/// Extracts per-role graph outcomes from a canonical judge response after checking artifact digests.
///
/// # Errors
/// Refuses failed verdicts when enforced, malformed phases, digest mismatches, or bad dispositions.
pub(crate) fn extract_graph_outcomes(
    context: PhaseOutcomeContext<'_>,
    observed_digests: [&str; 2],
    response: &ProtocolJsonValue,
    enforcement: JudgmentEnforcement,
) -> Result<Vec<RoleOutcome>, String> {
    if enforcement == JudgmentEnforcement::EnforcePassing {
        require_graph_results(response)?;
    }
    let phases = array(response)?;
    if phases.len() != 2 {
        return Err("canonical graph response must contain forward and backward phases".into());
    }
    let mut outcomes = Vec::new();
    for ((phase, expected_phase), expected_digest) in phases
        .iter()
        .zip(["forward", "backward"])
        .zip(observed_digests)
    {
        if text(field(phase, "phase")?)? != expected_phase
            || text(field(phase, "manifest_sha256")?)? != context.manifest_sha256
            || text(field(phase, "observed_sha256")?)? != expected_digest
        {
            return Err("canonical graph response phase or digest binding differs".into());
        }
        for role in array(field(phase, "roles")?)? {
            outcomes.push(RoleOutcome {
                key: StoredRoleKey {
                    case_id: context.case_id.to_owned(),
                    roster_id: context.roster_id.to_owned(),
                    numeric_mode: context.numeric_mode.to_owned(),
                    phase_id: context.phase_id.to_owned(),
                    family: "graph".to_owned(),
                    role: text(field(role, "stored_name")?)?.to_owned(),
                },
                disposition: classify_role_result(field(role, "result")?)?,
            });
        }
    }
    Ok(outcomes)
}

/// Extracts per-role optimizer outcomes and exact failure reasons from a canonical judge response.
///
/// # Errors
/// Refuses failed verdicts when enforced, digest mismatches, or malformed judge fields.
pub(crate) fn extract_optimizer_outcomes(
    context: PhaseOutcomeContext<'_>,
    member_digests: [&str; 4],
    response: &ProtocolJsonValue,
    enforcement: JudgmentEnforcement,
) -> Result<ParsedOptimizerOutcomes, String> {
    if enforcement == JudgmentEnforcement::EnforcePassing {
        require_optimizer_result(response)?;
    }
    if text(field(response, "phase")?)? != context.phase_id
        || text(field(response, "manifest_sha256")?)? != context.manifest_sha256
    {
        return Err("canonical optimizer response manifest or phase binding differs".into());
    }
    let observed_digests = array(field(response, "observed_sha256")?)?;
    if observed_digests.len() != 4
        || observed_digests
            .iter()
            .zip(member_digests)
            .any(|(observed, expected)| text(observed).ok() != Some(expected))
    {
        return Err("canonical optimizer response observed_sha256 mismatch".into());
    }
    let exact_failures = array(field(response, "exact_failure_reason_ids")?)?
        .iter()
        .map(|entry| text(entry).map(str::to_owned))
        .collect::<Result<Vec<_>, _>>()?;
    let mut outcomes = Vec::new();
    for entry in array(field(response, "roles")?)? {
        outcomes.push(RoleOutcome {
            key: StoredRoleKey {
                case_id: context.case_id.to_owned(),
                roster_id: context.roster_id.to_owned(),
                numeric_mode: context.numeric_mode.to_owned(),
                phase_id: context.phase_id.to_owned(),
                family: text(field(entry, "family")?)?.to_owned(),
                role: text(field(entry, "role")?)?.to_owned(),
            },
            disposition: classify_role_result(field(entry, "result")?)?,
        });
    }
    Ok(ParsedOptimizerOutcomes {
        outcomes,
        exact_failures,
    })
}

/// Verifies exact two-way closure between observed canonical judge outcomes and calibration rows.
///
/// # Errors
/// Refuses duplicate keys, missing/extra calibrated roles, any failure, or screen mismatches.
pub(crate) fn verify_calibration_closure(
    outcomes: &[RoleOutcome],
    expected: &BTreeMap<StoredRoleKey, bool>,
) -> Result<CalibrationClosure, String> {
    let mut seen = BTreeSet::new();
    let mut closure = CalibrationClosure {
        passed: 0,
        no_evidence: 0,
    };
    for outcome in outcomes {
        if !seen.insert(&outcome.key) {
            return Err(format!("duplicate judged role {:?}", outcome.key));
        }
        let Some(&control_screen_met) = expected.get(&outcome.key) else {
            return Err(format!("uncalibrated role judged {:?}", outcome.key));
        };
        record_closure_disposition(outcome, control_screen_met, &mut closure)?;
    }
    if seen.len() != expected.len() {
        return Err(format!(
            "missing calibrated roles ({} observed vs {} expected)",
            seen.len(),
            expected.len()
        ));
    }
    Ok(closure)
}

fn record_closure_disposition(
    outcome: &RoleOutcome,
    control_screen_met: bool,
    closure: &mut CalibrationClosure,
) -> Result<(), String> {
    match &outcome.disposition {
        RoleDisposition::Passed if control_screen_met => {
            closure.passed += 1;
            Ok(())
        }
        RoleDisposition::NoEvidence { reason_id }
            if !control_screen_met && reason_id == "calibrated_required_control_evidence" =>
        {
            closure.no_evidence += 1;
            Ok(())
        }
        RoleDisposition::Failed { failure_reason_ids } => Err(format!(
            "canonical TOL-001 failure for {:?}: {failure_reason_ids:?}",
            outcome.key
        )),
        disposition => Err(format!(
            "closure mismatch for {:?}: got {disposition:?}, expected control_screen_met={control_screen_met}",
            outcome.key
        )),
    }
}

/// Counts total, passed, no-evidence, and failed roles across judged outcomes.
pub(crate) fn tally_outcomes(outcomes: &[RoleOutcome]) -> RoleDispositionTally {
    let mut tally = RoleDispositionTally {
        total: outcomes.len(),
        ..RoleDispositionTally::default()
    };
    for outcome in outcomes {
        match outcome.disposition {
            RoleDisposition::Passed => tally.passed += 1,
            RoleDisposition::NoEvidence { .. } => tally.no_evidence += 1,
            RoleDisposition::Failed { .. } => tally.failed += 1,
        }
    }
    tally
}

/// Returns whether the named `(family, role)` passed canonically.
pub(crate) fn role_passed(outcomes: &[RoleOutcome], family: &str, role: &str) -> bool {
    outcomes.iter().any(|outcome| {
        outcome.key.family == family
            && outcome.key.role == role
            && outcome.disposition == RoleDisposition::Passed
    })
}

/// Returns whether the named `(family, role)` failed with `reason_id`.
pub(crate) fn role_failed_with(
    outcomes: &[RoleOutcome],
    family: &str,
    role: &str,
    reason_id: &str,
) -> bool {
    outcomes.iter().any(|outcome| {
        outcome.key.family == family
            && outcome.key.role == role
            && matches!(
                &outcome.disposition,
                RoleDisposition::Failed { failure_reason_ids }
                    if failure_reason_ids.iter().any(|item| item == reason_id)
            )
    })
}

/// Formats all failing roles for diagnostic assertion output.
pub(crate) fn format_failures(outcomes: &[RoleOutcome]) -> String {
    outcomes
        .iter()
        .filter_map(|outcome| match &outcome.disposition {
            RoleDisposition::Failed { failure_reason_ids } => Some(format!(
                "{}/{}/{}={failure_reason_ids:?}",
                outcome.key.phase_id, outcome.key.family, outcome.key.role
            )),
            RoleDisposition::Passed | RoleDisposition::NoEvidence { .. } => None,
        })
        .collect::<Vec<_>>()
        .join(", ")
}

fn classify_role_result(value: &ProtocolJsonValue) -> Result<RoleDisposition, String> {
    if let Ok(status) = field(value, "status") {
        if text(status)? != "no_evidence" {
            return Err(format!("unknown canonical role status {}", text(status)?));
        }
        require_refusal(value)?;
        return Ok(RoleDisposition::NoEvidence {
            reason_id: text(field(value, "reason_id")?)?.to_owned(),
        });
    }
    match field(value, "passed")? {
        ProtocolJsonValue::Boolean(true) => Ok(RoleDisposition::Passed),
        ProtocolJsonValue::Boolean(false) => {
            let failure_reason_ids = array(field(value, "failure_reason_ids")?)?
                .iter()
                .map(|item| text(item).map(str::to_owned))
                .collect::<Result<Vec<_>, _>>()?;
            Ok(RoleDisposition::Failed { failure_reason_ids })
        }
        _ => Err("canonical role passed field is not boolean".into()),
    }
}
