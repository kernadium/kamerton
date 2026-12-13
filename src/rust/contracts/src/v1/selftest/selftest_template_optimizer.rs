//! Closed retained optimizer variants and state references, without update execution.

use super::{
    ProtocolJsonValue, SelftestFixtureError, array, closed, comparisons, digest, field, positive,
    text,
};

#[path = "selftest_template_reference.rs"]
mod reference;

const GROUPS: [&str; 5] = [
    "master_parameters",
    "first_moments",
    "second_moments",
    "first_beta_product",
    "second_beta_product",
];

pub(super) fn validate(
    value: &ProtocolJsonValue,
    artifacts: &[&str],
) -> Result<(), SelftestFixtureError> {
    let variants = array(value)?;
    if variants.len() != 2 {
        return Err(SelftestFixtureError("both optimizer variants are required"));
    }
    for (variant, name) in variants
        .iter()
        .zip(["adamw32", "hybrid_blockwise_adamw8bit"])
    {
        closed(
            variant,
            &["optimizer_variant", "source_case_manifest", "steps"],
        )?;
        if text(field(variant, "optimizer_variant")?)? != name {
            return Err(SelftestFixtureError(
                "optimizer variants are incomplete or unordered",
            ));
        }
        let source = field(variant, "source_case_manifest")?;
        reference::validate(source)?;
        if text(field(source, "contract_id")?)? != "kamerton:case_manifest:1.0"
            || !artifacts.contains(&digest(field(source, "sha256")?)?)
        {
            return Err(SelftestFixtureError(
                "optimizer source manifest is absent or foreign",
            ));
        }
        steps(field(variant, "steps")?)?;
    }
    Ok(())
}

fn steps(value: &ProtocolJsonValue) -> Result<(), SelftestFixtureError> {
    let steps = array(value)?;
    if steps.len() != 4 {
        return Err(SelftestFixtureError("four optimizer applies are required"));
    }
    for (step, index) in steps.iter().zip(["1", "2", "3", "4"]) {
        closed(
            step,
            &[
                "apply_index",
                "asset_version",
                "groups",
                "exact_update_count",
                "expected_state",
            ],
        )?;
        if text(field(step, "apply_index")?)? != index
            || text(field(step, "exact_update_count")?)? != index
            || text(field(step, "asset_version")?)? != "tol001_optimizer_apply_asset_v1"
        {
            return Err(SelftestFixtureError(
                "optimizer step version, order or count invalid",
            ));
        }
        groups(field(step, "groups")?)?;
        let state = field(step, "expected_state")?;
        closed(
            state,
            &[
                "parameters",
                "optimizer_state",
                "optimizer_state_tensorpack",
                "neuron_reset_ledger",
            ],
        )?;
        for name in [
            "parameters",
            "optimizer_state",
            "optimizer_state_tensorpack",
            "neuron_reset_ledger",
        ] {
            reference::validate(field(state, name)?)?;
        }
    }
    Ok(())
}

fn groups(value: &ProtocolJsonValue) -> Result<(), SelftestFixtureError> {
    let groups = array(value)?;
    if groups.len() != GROUPS.len() {
        return Err(SelftestFixtureError("optimizer groups incomplete"));
    }
    for (group, name) in groups.iter().zip(GROUPS) {
        closed(group, &["group", "comparisons"])?;
        if text(field(group, "group")?)? != name {
            return Err(SelftestFixtureError("optimizer group order invalid"));
        }
        comparisons::validate(field(group, "comparisons")?, false)?;
    }
    Ok(())
}
