//! PROTOCOL-001 committed-transaction freshness, independent of parameter-byte changes.

use std::cell::Cell;
use std::error::Error;
use std::rc::Rc;

use kamerton_tensorpack::TensorRecord;
use rstest::rstest;

use super::reset_test_support::{GENERATION_ONE, GENERATION_ZERO};
use super::state_records::records_from_authenticated_state;
use super::step_test_support::{StepFixture, TransactionFault, parameter_values};
use super::{OptimizerParameterSource, OptimizerState, OptimizerStepError};

#[rstest]
#[case::adamw32_active(false, false)]
#[case::adamw32_frozen(false, true)]
#[case::hybrid_active(true, false)]
#[case::hybrid_frozen(true, true)]
fn should_refuse_complete_candidate_when_transaction_reuses_source_generation(
    #[case] hybrid: bool,
    #[case] frozen: bool,
) -> Result<(), Box<dyn Error>> {
    // Given: complete valid update inputs and a transaction that retains the source generation.
    let fixture = if hybrid {
        StepFixture::hybrid(0, 0.5, true)?
    } else {
        StepFixture::adamw32(0.5)?
    };
    let freeze = if frozen {
        fixture.all_frozen()?
    } else {
        fixture.freeze(&[])?
    };
    let before = parameter_bits(&fixture.parameters)?;
    let state_before = state_records(&fixture, &fixture.state)?;
    let writes = Rc::new(Cell::new(0));
    let completions = Rc::new(Cell::new(0));

    // When: fully staged parameters complete with the unchanged generation identity.
    let observed = fixture.apply(
        &fixture.state,
        &freeze,
        GENERATION_ZERO,
        TransactionFault {
            retain_source_generation: true,
            ..Default::default()
        },
        Rc::clone(&writes),
        Rc::clone(&completions),
    );

    // Then: no candidate escapes; the same immutable inputs still permit a fresh-generation retry.
    assert_eq!(
        observed.err(),
        Some(OptimizerStepError::ParameterGenerationMismatch)
    );
    assert!(writes.get() > 0);
    assert_eq!(completions.get(), 1);
    assert_eq!(parameter_bits(&fixture.parameters)?, before);
    assert_eq!(state_records(&fixture, &fixture.state)?, state_before);
    assert_eq!(fixture.state.parameter_generation_id(), GENERATION_ZERO);
    assert_eq!(fixture.state.cohort_ages().update_count(), 0);
    let retry = fixture.apply(
        &fixture.state,
        &freeze,
        GENERATION_ZERO,
        TransactionFault::default(),
        Rc::new(Cell::new(0)),
        Rc::new(Cell::new(0)),
    )?;
    assert_eq!(
        retry.optimizer_state().parameter_generation_id(),
        GENERATION_ONE
    );
    assert_eq!(
        retry.parameter_source().parameter_generation_id()?,
        GENERATION_ONE
    );
    assert_eq!(retry.optimizer_state().cohort_ages().update_count(), 1);
    assert_eq!(parameter_bits(retry.parameter_source())? == before, frozen);
    Ok(())
}

#[rstest]
#[case::adamw32(false)]
#[case::hybrid_nonzero_moments(true)]
fn should_preserve_complete_state_payload_except_receipt_when_every_cohort_is_frozen(
    #[case] hybrid: bool,
) -> Result<(), Box<dyn Error>> {
    // Given: complete optimizer state and an all-frozen transaction with a fresh generation.
    let fixture = if hybrid {
        StepFixture::hybrid(0, 0.5, true)?
    } else {
        StepFixture::adamw32(0.5)?
    };
    let mut before = state_records(&fixture, &fixture.state)?;

    // When: all-frozen apply successfully completes its new transaction generation.
    let candidate = fixture.apply(
        &fixture.state,
        &fixture.all_frozen()?,
        GENERATION_ZERO,
        TransactionFault::default(),
        Rc::new(Cell::new(0)),
        Rc::new(Cell::new(0)),
    )?;
    let mut after = state_records(&fixture, candidate.optimizer_state())?;

    // Then: only the exact uint64 receipt changes; every moment/code/scale/product byte is stable.
    let receipt = after
        .iter()
        .find(|record| record.name().as_str() == "optimizer_state.update_count")
        .ok_or("update receipt")?;
    assert_eq!(receipt.payload(), &1_u64.to_le_bytes());
    before.retain(|record| record.name().as_str() != "optimizer_state.update_count");
    after.retain(|record| record.name().as_str() != "optimizer_state.update_count");
    assert!(!before.is_empty());
    assert_eq!(after, before);
    assert_eq!(
        candidate.optimizer_state().parameter_generation_id(),
        GENERATION_ONE
    );
    Ok(())
}

fn state_records(
    fixture: &StepFixture,
    state: &OptimizerState,
) -> Result<Vec<TensorRecord>, Box<dyn Error>> {
    Ok(records_from_authenticated_state(
        &fixture.plan,
        fixture.configuration.optimizer_variant(),
        state,
    )?)
}

fn parameter_bits(source: &dyn OptimizerParameterSource) -> Result<Vec<u32>, Box<dyn Error>> {
    let mut result = Vec::new();
    for parameter_index in 0..source.parameter_count()? {
        let count = usize::try_from(source.descriptor(parameter_index)?.shape().element_count())?;
        result.extend(
            parameter_values(source, parameter_index, count)?
                .iter()
                .map(|value| value.to_bits()),
        );
    }
    Ok(result)
}
