//! Given/When/Then coverage for atomic AdamW32 and hybrid-q8 optimizer applies.

use std::cell::Cell;
use std::error::Error;
use std::rc::Rc;

use super::reset_test_support::{GENERATION_ONE, GENERATION_ZERO, OwnedParameterSource};
use super::step_test_support::{
    Q8_BLOCK_SIZE, StepFixture, StepTransaction, TransactionFault, parameter_values,
    q8_block_bytes, state_with_update_count,
};
use super::{
    OptimizerGradientSource, OptimizerMomentStorageKind, OptimizerParameterDescriptor,
    OptimizerParameterSource, OptimizerStepCandidate, OptimizerStepError, OptimizerStepRequest,
    ParameterSourceError, apply_step,
};

#[test]
fn should_match_known_answer_when_first_adamw32_step_is_applied() -> Result<(), Box<dyn Error>> {
    // Given: Fresh AdamW32 state with one 1.0 parameter and a 0.5 gradient.
    let fixture = StepFixture::adamw32(0.5)?;
    let freeze = fixture.freeze(&[])?;

    // When: One complete parameter-and-state candidate is built privately.
    let candidate = apply(&fixture, &fixture.state, &freeze)?;

    // Then: The external scalar KAT and generation binding match bit for bit.
    let next_parameter = parameter_values(candidate.parameter_source(), 0, 1)?[0];
    let next_moments = &candidate.optimizer_state().parameter_states()[0];
    assert_eq!(next_parameter.to_bits(), 0x3f7d_2f1b);
    assert_eq!(
        next_moments
            .first_moment()
            .binary32_values()
            .ok_or("first")?[0]
            .to_bits(),
        0x3d4c_ccd0
    );
    assert_eq!(
        next_moments
            .second_moment()
            .binary32_values()
            .ok_or("second")?[0]
            .to_bits(),
        0x3983_1200
    );
    assert_eq!(
        fixture.parameters.values(0).ok_or("parameter")?[0].to_bits(),
        1.0_f32.to_bits()
    );
    assert_eq!(candidate.optimizer_state().cohort_ages().update_count(), 1);
    assert_eq!(
        candidate.parameter_source().parameter_generation_id()?,
        candidate.optimizer_state().parameter_generation_id()
    );
    Ok(())
}

#[test]
fn should_preserve_values_and_products_when_every_cohort_is_frozen() -> Result<(), Box<dyn Error>> {
    // Given: Fresh AdamW32 state and a selection containing every update cohort.
    let fixture = StepFixture::adamw32(0.5)?;
    let freeze = fixture.all_frozen()?;

    // When: One apply advances the root receipt and transaction generation.
    let candidate = apply(&fixture, &fixture.state, &freeze)?;

    // Then: Parameters, moments, and products are unchanged, but the generation advances.
    let element_count = usize::try_from(fixture.plan.descriptor(0)?.shape().element_count())?;
    assert_eq!(
        parameter_values(&fixture.parameters, 0, element_count)?,
        parameter_values(candidate.parameter_source(), 0, element_count)?
    );
    let current = &fixture.state.parameter_states()[0];
    let next = &candidate.optimizer_state().parameter_states()[0];
    assert_eq!(
        current.first_moment().binary32_values(),
        next.first_moment().binary32_values()
    );
    assert_eq!(
        current.second_moment().binary32_values(),
        next.second_moment().binary32_values()
    );
    assert_eq!(
        fixture.state.cohort_ages().first_beta_product(),
        candidate
            .optimizer_state()
            .cohort_ages()
            .first_beta_product()
    );
    assert_eq!(
        fixture.state.cohort_ages().second_beta_product(),
        candidate
            .optimizer_state()
            .cohort_ages()
            .second_beta_product()
    );
    assert_eq!(candidate.optimizer_state().cohort_ages().update_count(), 1);
    assert_eq!(
        candidate.parameter_source().parameter_generation_id()?,
        GENERATION_ONE
    );
    Ok(())
}

#[test]
fn should_reject_before_writes_when_transaction_generation_is_stale() -> Result<(), Box<dyn Error>>
{
    // Given: Valid apply inputs with a transaction bound to another generation.
    let fixture = StepFixture::adamw32(0.5)?;

    // When: Generation relationships are authenticated before streaming.
    let observed = apply_refused_counts(&fixture, GENERATION_ONE, TransactionFault::default())?;

    // Then: No staged write or completion was attempted.
    assert_eq!(
        observed.error,
        OptimizerStepError::ParameterGenerationMismatch
    );
    assert_eq!(observed.writes, 0);
    assert_eq!(observed.completions, 0);
    Ok(())
}

#[test]
fn should_reject_before_writes_when_gradient_provider_underfills() -> Result<(), Box<dyn Error>> {
    // Given: A provider that returns success without filling the last requested gradient value.
    let fixture = StepFixture::adamw32(0.5)?;
    fixture.gradients.set_underfill(true);
    let freeze = fixture.freeze(&[])?;
    let writes = Rc::new(Cell::new(0));

    // When: Preflight poisons each destination before observing the provider.
    let error = refused(fixture.apply(
        &fixture.state,
        &freeze,
        GENERATION_ZERO,
        TransactionFault::default(),
        Rc::clone(&writes),
        Rc::new(Cell::new(0)),
    ))?;

    // Then: The untouched poison refuses the apply before any candidate write.
    assert_eq!(error, OptimizerStepError::NonFinite("gradient"));
    assert_eq!(writes.get(), 0);
    Ok(())
}

#[test]
fn should_reject_late_nonfinite_gradient_before_any_parameter_write() -> Result<(), Box<dyn Error>>
{
    // Given: valid early gradients and one nonfinite gradient in the final parameter.
    let mut fixture = StepFixture::adamw32(0.5)?;
    let last_parameter = usize::try_from(fixture.plan.parameter_count() - 1)?;
    fixture.gradients.set_value(last_parameter, 0, f32::NAN)?;
    // When: the complete gradient preflight runs before constructing any update.
    let observed = apply_refused_counts(&fixture, GENERATION_ZERO, TransactionFault::default())?;
    // Then: no prefix of valid gradients can authorize a partial transaction.
    assert_eq!(observed.error, OptimizerStepError::NonFinite("gradient"));
    assert_eq!(observed.writes, 0);
    assert_eq!(observed.completions, 0);
    Ok(())
}

struct RefusedApplyCounts {
    error: OptimizerStepError,
    writes: usize,
    completions: usize,
}

fn apply_refused_counts(
    fixture: &StepFixture,
    expected_generation: &str,
    fault: TransactionFault,
) -> Result<RefusedApplyCounts, Box<dyn Error>> {
    let freeze = fixture.freeze(&[])?;
    let writes = Rc::new(Cell::new(0));
    let completions = Rc::new(Cell::new(0));
    let error = refused(fixture.apply(
        &fixture.state,
        &freeze,
        expected_generation,
        fault,
        Rc::clone(&writes),
        Rc::clone(&completions),
    ))?;
    Ok(RefusedApplyCounts {
        error,
        writes: writes.get(),
        completions: completions.get(),
    })
}

#[test]
fn should_reject_before_completion_when_gradient_generation_changes() -> Result<(), Box<dyn Error>>
{
    // Given: A gradient provider whose generation changes after initial authentication.
    let fixture = StepFixture::adamw32(0.5)?;
    fixture
        .gradients
        .set_generation_changes_after_authentication();

    // When: The provider is reauthenticated after private candidate streaming.
    let observed = apply_refused_counts(&fixture, GENERATION_ZERO, TransactionFault::default())?;

    // Then: The staged prefix remains private and transaction completion never runs.
    assert_eq!(
        observed.error,
        OptimizerStepError::ParameterGenerationMismatch
    );
    assert!(observed.writes > 0);
    assert_eq!(observed.completions, 0);
    Ok(())
}

#[test]
fn should_reject_before_completion_when_parameter_source_mutates_mid_step()
-> Result<(), Box<dyn Error>> {
    // Given: A parameter provider whose generation mutates after initial preflight.
    let fixture = StepFixture::adamw32(0.5)?;
    let freeze = fixture.freeze(&[])?;
    let writes = Rc::new(Cell::new(0));
    let completions = Rc::new(Cell::new(0));
    let mutating_source = MutatingParameterSource {
        inner: &fixture.parameters,
        generation_reads: Cell::new(0),
        mutated_generation: GENERATION_ONE.to_owned(),
    };
    let request = OptimizerStepRequest::new(
        &mutating_source,
        &fixture.gradients,
        &fixture.state,
        &freeze,
    );
    let transaction = Box::new(StepTransaction::new(
        &fixture.parameters,
        GENERATION_ZERO,
        TransactionFault::default(),
        Rc::clone(&writes),
        Rc::clone(&completions),
    ));

    // When: Applying the step resubmits the parameter source to post-transition verification.
    let error = refused(apply_step(
        &fixture.plan,
        &fixture.configuration,
        request,
        transaction,
    ))?;

    // Then: The mutated generation is refused before transaction completion runs.
    assert_eq!(error, OptimizerStepError::ParameterGenerationMismatch);
    assert!(writes.get() > 0);
    assert_eq!(completions.get(), 0);
    Ok(())
}

#[test]
fn should_guarantee_parameter_and_gradient_immutability_through_transaction_isolation()
-> Result<(), Box<dyn Error>> {
    // Given: Authenticated parameter and gradient sources whose initial raw values are snapshotted.
    let fixture = StepFixture::adamw32(0.5)?;
    let parameter_count = fixture.plan.parameter_count();
    let mut initial_parameters = Vec::new();
    let mut initial_gradients = Vec::new();
    for index in 0..parameter_count {
        let descriptor = fixture.plan.descriptor(index)?;
        let count = usize::try_from(descriptor.shape().element_count())?;
        let mut param_buf = vec![0.0f32; count];
        fixture
            .parameters
            .copy_parameter_block(index, 0, &mut param_buf)?;
        initial_parameters.push(param_buf);

        let mut grad_buf = vec![0.0f32; count];
        fixture
            .gradients
            .copy_gradient_block(index, 0, &mut grad_buf)?;
        initial_gradients.push(grad_buf);
    }
    let freeze = fixture.freeze(&[])?;
    let writes = Rc::new(Cell::new(0));
    let completions = Rc::new(Cell::new(0));

    // When: Applying an active optimizer step that mutates parameters in its private transaction.
    let candidate = fixture.apply(
        &fixture.state,
        &freeze,
        GENERATION_ZERO,
        TransactionFault::default(),
        Rc::clone(&writes),
        Rc::clone(&completions),
    )?;

    // Then: Transaction writes modify only private staging; input memory remains bit-identical.
    assert!(writes.get() > 0);
    assert_eq!(completions.get(), 1);
    assert_ne!(
        candidate.parameter_source().parameter_generation_id()?,
        fixture.parameters.parameter_generation_id()?
    );
    for index in 0..parameter_count {
        let descriptor = fixture.plan.descriptor(index)?;
        let count = usize::try_from(descriptor.shape().element_count())?;
        let mut param_buf = vec![0.0f32; count];
        fixture
            .parameters
            .copy_parameter_block(index, 0, &mut param_buf)?;
        assert_eq!(param_buf, initial_parameters[usize::try_from(index)?]);

        let mut grad_buf = vec![0.0f32; count];
        fixture
            .gradients
            .copy_gradient_block(index, 0, &mut grad_buf)?;
        assert_eq!(grad_buf, initial_gradients[usize::try_from(index)?]);
    }
    Ok(())
}

struct MutatingParameterSource<'a> {
    inner: &'a OwnedParameterSource,
    generation_reads: Cell<usize>,
    mutated_generation: String,
}

impl OptimizerParameterSource for MutatingParameterSource<'_> {
    fn parameter_count(&self) -> Result<u64, ParameterSourceError> {
        self.inner.parameter_count()
    }

    fn parameter_generation_id(&self) -> Result<String, ParameterSourceError> {
        let reads = self.generation_reads.get();
        self.generation_reads.set(reads + 1);
        if reads >= 2 {
            Ok(self.mutated_generation.clone())
        } else {
            self.inner.parameter_generation_id()
        }
    }

    fn descriptor(&self, index: u64) -> Result<OptimizerParameterDescriptor, ParameterSourceError> {
        self.inner.descriptor(index)
    }

    fn copy_parameter_block(
        &self,
        parameter_index: u64,
        element_offset: u64,
        destination: &mut [f32],
    ) -> Result<(), ParameterSourceError> {
        self.inner
            .copy_parameter_block(parameter_index, element_offset, destination)
    }
}

#[test]
fn should_not_publish_candidate_when_late_parameter_write_fails() -> Result<(), Box<dyn Error>> {
    // Given: A transaction that accepts a full prefix and rejects the final parameter.
    let fixture = StepFixture::adamw32(0.5)?;
    let fault = TransactionFault {
        fail_parameter: Some(fixture.plan.parameter_count() - 1),
        ..Default::default()
    };

    // When: Candidate streaming reaches the injected late failure.
    let observed = apply_refused_counts(&fixture, GENERATION_ZERO, fault)?;

    // Then: Completion never exposes the independently built state.
    assert_eq!(observed.error, OptimizerStepError::ParameterTransaction);
    assert!(observed.writes >= usize::try_from(fixture.plan.parameter_count())?);
    assert_eq!(observed.completions, 0);
    assert_eq!(fixture.state.cohort_ages().update_count(), 0);
    Ok(())
}

#[test]
fn should_match_known_answer_when_first_hybrid_q8_step_is_applied() -> Result<(), Box<dyn Error>> {
    // Given: Fresh hybrid state whose first q8 matrix has one active scalar gradient.
    let fixture = StepFixture::hybrid(0, 0.5, false)?;
    let freeze = fixture.freeze(&[])?;

    // When: One apply decodes, updates, and re-encodes each active q8 block once.
    let candidate = apply(&fixture, &fixture.state, &freeze)?;

    // Then: Parameter, code, and scale words match the cross-engine first-step KAT.
    let next = &candidate.optimizer_state().parameter_states()[0];
    assert_eq!(
        next.first_moment().storage_kind(),
        OptimizerMomentStorageKind::BlockwiseQ8
    );
    let first_codes = next
        .first_moment()
        .blockwise_q8_codes()
        .ok_or("first codes")?;
    let second_codes = next
        .second_moment()
        .blockwise_q8_codes()
        .ok_or("second codes")?;
    assert_eq!(first_codes[0], u8::MAX);
    assert!(
        first_codes[1..Q8_BLOCK_SIZE]
            .iter()
            .all(|code| *code == 127)
    );
    assert_eq!(second_codes[0], u8::MAX);
    assert!(second_codes[1..Q8_BLOCK_SIZE].iter().all(|code| *code == 0));
    assert_eq!(
        next.first_moment()
            .blockwise_q8_scales()
            .ok_or("first scale")?[0]
            .to_bits(),
        0x3d4c_ccd0
    );
    assert_eq!(
        next.second_moment()
            .blockwise_q8_scales()
            .ok_or("second scale")?[0]
            .to_bits(),
        0x3983_1200
    );
    assert_eq!(
        parameter_values(candidate.parameter_source(), 0, 1)?[0].to_bits(),
        0x3f7d_2f1b
    );
    Ok(())
}

#[test]
fn should_preserve_frozen_q8_bytes_when_another_block_is_active() -> Result<(), Box<dyn Error>> {
    // Given: Nonfresh q8 state with the first four row cohorts frozen and the next row active.
    let fixture = StepFixture::hybrid(Q8_BLOCK_SIZE, 4.0, true)?;
    let freeze = fixture.freeze(&[0, 1, 2, 3])?;
    let current = &fixture.state.parameter_states()[0];
    let old_first_zero = q8_block_bytes(current.first_moment(), 0)?;
    let old_second_zero = q8_block_bytes(current.second_moment(), 0)?;
    let old_first_one = q8_block_bytes(current.first_moment(), 1)?;

    // When: The complete hybrid step processes frozen and active storage blocks.
    let candidate = apply(&fixture, &fixture.state, &freeze)?;

    // Then: The wholly frozen block is byte-identical while the active neighbor advances.
    let next = &candidate.optimizer_state().parameter_states()[0];
    assert_eq!(q8_block_bytes(next.first_moment(), 0)?, old_first_zero);
    assert_eq!(q8_block_bytes(next.second_moment(), 0)?, old_second_zero);
    assert_ne!(q8_block_bytes(next.first_moment(), 1)?, old_first_one);
    let old_parameters = parameter_values(&fixture.parameters, 0, Q8_BLOCK_SIZE + 1)?;
    let next_parameters = parameter_values(candidate.parameter_source(), 0, Q8_BLOCK_SIZE + 1)?;
    assert_eq!(
        old_parameters[..Q8_BLOCK_SIZE],
        next_parameters[..Q8_BLOCK_SIZE]
    );
    assert_ne!(
        old_parameters[Q8_BLOCK_SIZE].to_bits(),
        next_parameters[Q8_BLOCK_SIZE].to_bits()
    );
    Ok(())
}

#[test]
fn should_reject_before_writes_when_update_count_is_exhausted() -> Result<(), Box<dyn Error>> {
    // Given: An otherwise valid state whose non-correction receipt reached uint64 maximum.
    let fixture = StepFixture::adamw32(0.5)?;
    let exhausted = state_with_update_count(&fixture.plan, &fixture.state, u64::MAX)?;
    let freeze = fixture.freeze(&[])?;
    let writes = Rc::new(Cell::new(0));

    // When: The receipt transition is preflighted.
    let error = refused(fixture.apply(
        &exhausted,
        &freeze,
        GENERATION_ZERO,
        TransactionFault::default(),
        Rc::clone(&writes),
        Rc::new(Cell::new(0)),
    ))?;

    // Then: Overflow is refused before any private parameter write.
    assert_eq!(error, OptimizerStepError::UpdateCountExhausted);
    assert_eq!(writes.get(), 0);
    Ok(())
}

fn apply(
    fixture: &StepFixture,
    state: &super::OptimizerState,
    freeze: &super::OptimizerFreezeSelection,
) -> Result<OptimizerStepCandidate, OptimizerStepError> {
    fixture.apply(
        state,
        freeze,
        GENERATION_ZERO,
        TransactionFault::default(),
        Rc::new(Cell::new(0)),
        Rc::new(Cell::new(0)),
    )
}

fn refused(
    result: Result<OptimizerStepCandidate, OptimizerStepError>,
) -> Result<OptimizerStepError, Box<dyn Error>> {
    match result {
        Ok(_) => Err("optimizer step unexpectedly succeeded".into()),
        Err(error) => Ok(error),
    }
}
