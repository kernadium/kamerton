//! rust_educational's public dtype answers, without treating source-level non-use as hardware proof.

use crate::engine::EducationalCapabilitySnapshot;
use kamerton_contracts::v1::{CapabilityAnswer, CapabilityContractError, DtypeCapabilityRow};

pub(in crate::runner) const MISSING_PROOF: &str = "The selected Rust educational route has no bound emitted-code or executed-counter proof establishing library acceleration or native matrix-unit use/non-use for this dtype.";

pub(in crate::runner) fn answer(
    snapshot: &EducationalCapabilitySnapshot,
    dtype: &str,
    kind: &str,
) -> CapabilityAnswer {
    if kind != "type_present" {
        return CapabilityAnswer::NotClaimed;
    }
    let index = match dtype {
        "bf16" => 0,
        "fp32" => 1,
        _ => return CapabilityAnswer::NotClaimed,
    };
    snapshot.data_type_capabilities()[index]
        .type_present()
        .into()
}

pub(super) fn rows(
    snapshot: &EducationalCapabilitySnapshot,
) -> Result<Vec<DtypeCapabilityRow>, CapabilityContractError> {
    snapshot
        .data_type_capabilities()
        .iter()
        .map(|row| {
            let dtype = row.data_type().identifier();
            DtypeCapabilityRow::new(
                dtype,
                answer(snapshot, dtype, "type_present"),
                CapabilityAnswer::NotClaimed,
                CapabilityAnswer::NotClaimed,
            )
        })
        .collect()
}
