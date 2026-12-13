//! Nonfresh moment/cohort fixture shared by the existing reset tests.

use super::cohort_layout::CohortLayout;
use super::reset_test_support::GENERATION_ZERO;
use super::{
    OptimizerMomentKind, OptimizerMomentStorage, OptimizerMomentStorageKind,
    OptimizerParameterMomentState, OptimizerState, UpdateCohortAgeState, encode_q8_moment_block,
};
use crate::configuration::ParameterShapePlan;
use std::error::Error;

pub(super) fn seed_nonfresh(
    plan: &ParameterShapePlan,
    fresh: OptimizerState,
) -> Result<OptimizerState, Box<dyn Error>> {
    let mut entries = Vec::new();
    for (index, current) in fresh.parameter_states().iter().enumerate() {
        let descriptor = plan.descriptor(u64::try_from(index)?)?;
        entries.push(OptimizerParameterMomentState::new(
            descriptor,
            seeded_moment(current.first_moment(), OptimizerMomentKind::First, 0.5)?,
            seeded_moment(current.second_moment(), OptimizerMomentKind::Second, 0.25)?,
        ));
    }
    let cohort_count = usize::try_from(CohortLayout::derive(plan)?.cohort_count)?;
    Ok(OptimizerState::fresh(
        fresh.optimizer_variant(),
        entries,
        UpdateCohortAgeState::from_persisted(vec![0.5; cohort_count], vec![0.25; cohort_count], 73),
        GENERATION_ZERO.to_owned(),
    ))
}

fn seeded_moment(
    current: &OptimizerMomentStorage,
    kind: OptimizerMomentKind,
    value: f32,
) -> Result<OptimizerMomentStorage, Box<dyn Error>> {
    let length = match current.storage_kind() {
        OptimizerMomentStorageKind::Binary32 => current.binary32_values().ok_or("binary32")?.len(),
        OptimizerMomentStorageKind::BlockwiseQ8 => current.blockwise_q8_codes().ok_or("q8")?.len(),
    };
    if current.storage_kind() == OptimizerMomentStorageKind::Binary32 {
        return Ok(OptimizerMomentStorage::binary32(vec![value; length]));
    }
    let mut codes = vec![0_u8; length];
    let mut scales = Vec::new();
    for block in codes.chunks_mut(256) {
        scales.push(encode_q8_moment_block(
            kind,
            &vec![value; block.len()],
            block,
        )?);
    }
    Ok(OptimizerMomentStorage::blockwise_q8(kind, codes, scales))
}
