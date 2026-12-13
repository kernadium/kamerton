//! Shared graph/optimizer comparison identity grammar; no tolerance evaluation.

use super::{
    ProtocolJsonValue, SelftestFixtureError, array, closed, digest, field, positive, text,
};
use std::collections::BTreeSet;

pub(super) fn validate(value: &ProtocolJsonValue, graph: bool) -> Result<(), SelftestFixtureError> {
    let mut sites = BTreeSet::new();
    for entry in array(value)? {
        let mut names = vec![
            "comparison_id",
            "expected_pack_identity",
            "tolerance_asset_identity",
            "tolerance_decision",
        ];
        if graph {
            names.push("phase");
        }
        closed(entry, &names)?;
        let identifier = text(field(entry, "comparison_id")?)?;
        if identifier.is_empty() {
            return Err(SelftestFixtureError("empty comparison site"));
        }
        let phase = if graph {
            text(field(entry, "phase")?)?
        } else {
            ""
        };
        if graph && !matches!(phase, "canonical_forward_v1" | "canonical_backward_v1") {
            return Err(SelftestFixtureError("unsupported graph comparison phase"));
        }
        if !sites.insert((phase, identifier)) {
            return Err(SelftestFixtureError("duplicate comparison site"));
        }
        content(field(entry, "expected_pack_identity")?, true)?;
        content(field(entry, "tolerance_asset_identity")?, false)?;
        let decision = field(entry, "tolerance_decision")?;
        closed(decision, &["decision_id"])?;
        require_policy(decision)?;
    }
    Ok(())
}

fn require_policy(decision: &ProtocolJsonValue) -> Result<(), SelftestFixtureError> {
    if text(field(decision, "decision_id")?)? != "TOL-001" {
        return Err(SelftestFixtureError(
            "comparison asset generation policy differs from its retained declaration",
        ));
    }
    Ok(())
}

fn content(value: &ProtocolJsonValue, tensorpack: bool) -> Result<(), SelftestFixtureError> {
    let mut names = vec!["contract_id", "byte_count", "sha256"];
    if tensorpack {
        names.push("media_type");
    }
    closed(value, &names)?;
    positive(field(value, "byte_count")?)?;
    digest(field(value, "sha256")?)?;
    let contract = if tensorpack {
        "kamerton:tensorpack:1.0"
    } else {
        "kamerton:tolerance:1.0"
    };
    if text(field(value, "contract_id")?)? != contract
        || (tensorpack
            && text(field(value, "media_type")?)? != "application/vnd.kamerton.tensorpack.v1")
    {
        return Err(SelftestFixtureError(
            "comparison content contract or media invalid",
        ));
    }
    Ok(())
}
