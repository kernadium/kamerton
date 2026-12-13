//! Shared backend-free training session driver: cursor, `i mod K`, prefix bounds, FINISH, O(1) provenance.

use kamerton_contracts::v1::{
    ArtifactReference, ProtocolJsonValue,
    snapshot_json::{content, object, string},
};

use super::TrainWork;
use crate::operation_error::{OperationFailure, OperationFailureClass};

/// Owned protocol step identity (`step_NNNNNNNN_{input,target}`) shared across train runners.
#[derive(Clone)]
pub struct StepIdentity {
    /// Eight-digit pair ordinal (`"00000000"`..).
    pub ordinal: String,
    /// Authenticated raw input artifact reference.
    pub input: ArtifactReference,
    /// Authenticated raw target artifact reference.
    pub target: ArtifactReference,
}

impl StepIdentity {
    /// Clones the protocol identity from an admitted pair reference.
    #[must_use]
    pub fn new(ordinal: String, input: &ArtifactReference, target: &ArtifactReference) -> Self {
        Self {
            ordinal,
            input: input.clone(),
            target: target.clone(),
        }
    }

    /// Builds one closed six-field `provenance.train_steps` JSON object for a completed step.
    ///
    /// # Errors
    /// Refuses nonfinite scalar losses before JSON serialization.
    pub fn transition_json(
        &self,
        loss: f32,
        incoming_generation: &str,
        outgoing_generation: &str,
    ) -> Result<ProtocolJsonValue, OperationFailure> {
        step_provenance_json(StepTransition {
            ordinal: &self.ordinal,
            input: &self.input,
            target: &self.target,
            loss,
            incoming_generation,
            outgoing_generation,
        })
    }

    /// Builds one closed six-field `provenance.train_steps` JSON object for a [`FinalStepRecord`].
    ///
    /// # Errors
    /// Refuses nonfinite scalar losses before JSON serialization.
    pub fn record_json(
        &self,
        record: &FinalStepRecord<f32>,
    ) -> Result<ProtocolJsonValue, OperationFailure> {
        self.transition_json(
            record.loss,
            &record.incoming_generation,
            &record.outgoing_generation,
        )
    }
}

/// Named final-step transition fields retained for O(1) cyclic FINISH materialization.
pub struct FinalStepRecord<Loss> {
    /// Parameter generation before this step executed.
    pub incoming_generation: String,
    /// Parameter generation after this step executed.
    pub outgoing_generation: String,
    /// Materialized binary32 scalar loss or device-resident loss handle.
    pub loss: Loss,
}

#[derive(Clone, Copy)]
struct StepTransition<'a> {
    ordinal: &'a str,
    input: &'a ArtifactReference,
    target: &'a ArtifactReference,
    loss: f32,
    incoming_generation: &'a str,
    outgoing_generation: &'a str,
}

/// Closed refusal taxonomy emitted by [`TrainCycleDriver`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CycleDriverError {
    /// Native owner was already retired by an earlier failure or FINISH.
    Retired,
    /// RUN requested zero steps or exceeded the remaining admitted session limit.
    ExcessRun,
    /// FINISH was attempted without a permitted completed prefix.
    IncompleteFinish,
    /// Cumulative update count overflowed `u64`.
    UpdateCountOverflow,
    /// Observed engine optimizer update count diverged from the executed prefix.
    UpdateCountMismatch,
}

impl CycleDriverError {
    const fn message(self) -> &'static str {
        match self {
            Self::Retired => "prepared training owner is retired",
            Self::ExcessRun => "train RUN exceeds remaining session limit",
            Self::IncompleteFinish => "train FINISH requires a permitted completed prefix",
            Self::UpdateCountOverflow => "training completion count overflow",
            Self::UpdateCountMismatch => "training completion prefix differs",
        }
    }
}

impl From<CycleDriverError> for OperationFailure {
    fn from(error: CycleDriverError) -> Self {
        match error {
            CycleDriverError::ExcessRun => Self::usage(error.message()),
            CycleDriverError::Retired
            | CycleDriverError::IncompleteFinish
            | CycleDriverError::UpdateCountOverflow
            | CycleDriverError::UpdateCountMismatch => Self::failed(error.message()),
        }
    }
}

enum StepRecorder<Step, Final> {
    All(Vec<Step>),
    FinalEmpty,
    FinalRecorded(usize, Final),
}

/// Backend-free training session driver shared by every Rust engine.
///
/// Owns cumulative cursor, `i mod K` pair selection, RUN prefix validation, owner retirement on
/// failure, update-count consistency checks, FINISH permission checks, and O(1) cyclic
/// final-record bookkeeping in one place.
pub struct TrainCycleDriver<Step, Final> {
    work: TrainWork,
    pair_count: usize,
    initial_updates: u64,
    completed: usize,
    recorder: StepRecorder<Step, Final>,
}

impl<Step, Final> TrainCycleDriver<Step, Final> {
    /// Constructs a driver matched to `work`, never sizing buffers by a cyclic upper bound `L`.
    #[must_use]
    pub fn new(work: TrainWork, pair_count: usize, initial_updates: u64) -> Self {
        let recorder = if work.is_cyclic() {
            StepRecorder::FinalEmpty
        } else {
            StepRecorder::All(Vec::with_capacity(pair_count))
        };
        Self {
            work,
            pair_count,
            initial_updates,
            completed: 0,
            recorder,
        }
    }

    /// Returns the admitted scalar upper bound on completed training updates.
    #[must_use]
    pub const fn work_limit(&self) -> usize {
        self.work.limit()
    }

    /// Runs the next positive prefix on `owner`, poisoning it on any failure or panic.
    ///
    /// # Errors
    /// Refuses a retired owner, empty/excess RUN count, step failure, or update-count mismatch.
    pub fn run_prefix<State, E>(
        &mut self,
        owner: &mut Option<State>,
        count: usize,
        mut step_exact: impl FnMut(&mut State, usize) -> Result<Step, E>,
        mut step_cyclic: impl FnMut(&mut State, usize) -> Result<Final, E>,
        current_updates: impl FnOnce(&State) -> u64,
        map_error: impl Fn(CycleDriverError) -> E,
    ) -> Result<u64, E> {
        let mut state = owner
            .take()
            .ok_or_else(|| map_error(CycleDriverError::Retired))?;
        let end = self
            .completed
            .checked_add(count)
            .filter(|end| count != 0 && *end <= self.work.limit())
            .ok_or_else(|| map_error(CycleDriverError::ExcessRun))?;
        for ordinal in self.completed..end {
            let step_index = self.work.step_index(ordinal, self.pair_count);
            match &mut self.recorder {
                StepRecorder::All(steps) => steps.push(step_exact(&mut state, step_index)?),
                slot @ (StepRecorder::FinalEmpty | StepRecorder::FinalRecorded(..)) => {
                    *slot = StepRecorder::FinalRecorded(
                        step_index,
                        step_cyclic(&mut state, step_index)?,
                    );
                }
            }
        }
        let expected_updates = self
            .initial_updates
            .checked_add(end as u64)
            .ok_or_else(|| map_error(CycleDriverError::UpdateCountOverflow))?;
        if current_updates(&state) != expected_updates {
            return Err(map_error(CycleDriverError::UpdateCountMismatch));
        }
        self.completed = end;
        *owner = Some(state);
        Ok(end as u64)
    }

    /// Consumes `owner`, verifies FINISH permission, and materializes final `train_steps` rows.
    ///
    /// # Errors
    /// Refuses a retired owner, unpermitted/incomplete prefix, or final-record construction error.
    pub fn finish<State, E>(
        self,
        owner: &mut Option<State>,
        map_error: impl Fn(CycleDriverError) -> E,
        build_final: impl FnOnce(&State, usize, Final) -> Result<Step, E>,
    ) -> Result<(State, usize, Vec<Step>), E> {
        let state = owner
            .take()
            .ok_or_else(|| map_error(CycleDriverError::Retired))?;
        let rows = match self.recorder {
            StepRecorder::All(steps) => {
                if !self.work.permits_finish(self.completed) {
                    return Err(map_error(CycleDriverError::IncompleteFinish));
                }
                steps
            }
            StepRecorder::FinalEmpty => {
                return Err(map_error(CycleDriverError::IncompleteFinish));
            }
            StepRecorder::FinalRecorded(index, final_data) => {
                vec![build_final(&state, index, final_data)?]
            }
        };
        Ok((state, self.completed, rows))
    }
}

fn step_provenance_json(
    transition: StepTransition<'_>,
) -> Result<ProtocolJsonValue, OperationFailure> {
    // Serializer precondition: JSON numbers cannot represent NaN/infinity, so refuse here even if
    // called directly; engine steps already refuse nonfinite losses at their execution boundaries.
    if !transition.loss.is_finite() {
        return Err(OperationFailure {
            class: OperationFailureClass::NonFinite,
            message: "train loss is nonfinite".into(),
        });
    }
    Ok(object(vec![
        ("step_ordinal", string(transition.ordinal)),
        ("input_artifact_identity", content(transition.input)),
        ("target_artifact_identity", content(transition.target)),
        (
            "loss",
            ProtocolJsonValue::Number(f64::from(transition.loss).to_string().into()),
        ),
        (
            "incoming_parameter_generation_id",
            string(transition.incoming_generation),
        ),
        (
            "outgoing_parameter_generation_id",
            string(transition.outgoing_generation),
        ),
    ]))
}

#[cfg(test)]
mod when_train_cycle_driver_is_exercised_tests {
    use super::*;

    #[test]
    fn should_advance_cursor_wrap_pairs_and_finish_on_nonzero_pair_in_constant_memory()
    -> Result<(), CycleDriverError> {
        // Given: a cyclic TrainWork with calibration bound L = 2_147_483_647 over K = 2 pairs.
        let control = br#"{"schema":"kamerton.train-sequence-control/v1","step_count":2147483647}"#;
        let work = TrainWork::decode_cyclic(control, 2).map_err(|_| CycleDriverError::ExcessRun)?;
        let mut driver = TrainCycleDriver::<(usize, u64), u64>::new(work, 2, 10);
        let mut owner = Some(10_u64);
        // When: two wrapped RUNs execute [1, 5] = 6 updates, ending on non-zero pair index 1.
        assert_eq!(
            driver.run_prefix(
                &mut owner,
                1,
                |_, _| Err(CycleDriverError::ExcessRun),
                |state, _| {
                    *state += 1;
                    Ok(*state)
                },
                |state| *state,
                |error| error,
            )?,
            1
        );
        assert_eq!(
            driver.run_prefix(
                &mut owner,
                5,
                |_, _| Err(CycleDriverError::ExcessRun),
                |state, _| {
                    *state += 1;
                    Ok(*state)
                },
                |state| *state,
                |error| error,
            )?,
            6
        );
        // Then: FINISH yields completed=6 and exactly one final record at non-zero pair index 1.
        let (final_state, completed, steps) = driver.finish(
            &mut owner,
            |error| error,
            |_state, index, value| Ok((index, value)),
        )?;
        assert_eq!(final_state, 16);
        assert_eq!(completed, 6);
        assert_eq!(steps, vec![(1, 16)]);
        assert!(owner.is_none());
        Ok(())
    }

    #[test]
    fn should_retire_owner_and_refuse_early_finish_update_mismatch_and_overflow() {
        // Given: an exact K=3 driver for early FINISH and cyclic drivers for mismatch/overflow.
        let mut exact = TrainCycleDriver::<usize, usize>::new(TrainWork::exact(3), 3, 0);
        let mut owner = Some(0_u64);
        assert_eq!(
            exact.run_prefix(
                &mut owner,
                1,
                |state, idx| {
                    *state += 1;
                    Ok(idx)
                },
                |_, _| Err(CycleDriverError::ExcessRun),
                |state| *state,
                |error| error,
            ),
            Ok(1)
        );
        // When: early FINISH, update-count mismatch, and u64 update-count overflow occur.
        assert_eq!(
            exact.finish(&mut owner, |error| error, |_, i, v| Ok(i + v)),
            Err(CycleDriverError::IncompleteFinish)
        );
        assert!(owner.is_none());

        let mut mismatch = TrainCycleDriver::<usize, usize>::new(TrainWork::exact(2), 2, 0);
        let mut stalled = Some(0_u64);
        assert_eq!(
            mismatch.run_prefix(
                &mut stalled,
                1,
                |_state, idx| Ok(idx),
                |_, _| Err(CycleDriverError::ExcessRun),
                |state| *state,
                |error| error,
            ),
            Err(CycleDriverError::UpdateCountMismatch)
        );
        assert!(stalled.is_none());
        assert_eq!(
            mismatch.run_prefix(
                &mut stalled,
                1,
                |_state, idx| Ok(idx),
                |_, _| Err(CycleDriverError::ExcessRun),
                |state| *state,
                |error| error,
            ),
            Err(CycleDriverError::Retired)
        );

        let mut overflow = TrainCycleDriver::<usize, usize>::new(TrainWork::exact(1), 1, u64::MAX);
        let mut max_state = Some(u64::MAX);
        // Then: overflow refuses and retires the owner before accepting the prefix.
        assert_eq!(
            overflow.run_prefix(
                &mut max_state,
                1,
                |_state, idx| Ok(idx),
                |_, _| Err(CycleDriverError::ExcessRun),
                |state| *state,
                |error| error,
            ),
            Err(CycleDriverError::UpdateCountOverflow)
        );
        assert!(max_state.is_none());
    }

    #[test]
    fn should_refuse_nonfinite_loss_when_building_step_provenance_json() -> Result<(), &'static str>
    {
        // Given: valid step artifact references paired with NaN and infinite scalar losses.
        let input = ArtifactReference::new(
            "step_00000000_input".into(),
            kamerton_tensorpack::CONTRACT_ID.into(),
            kamerton_tensorpack::MEDIA_TYPE.into(),
            "step_00000000_input.bin".into(),
            "16".into(),
            "a".repeat(64).into(),
        );
        let target = ArtifactReference::new(
            "step_00000000_target".into(),
            kamerton_tensorpack::CONTRACT_ID.into(),
            kamerton_tensorpack::MEDIA_TYPE.into(),
            "step_00000000_target.bin".into(),
            "16".into(),
            "b".repeat(64).into(),
        );
        // When: step_provenance_json validates nonfinite scalar losses and StepIdentity serializes finite records.
        let identity = StepIdentity::new("00000000".into(), &input, &target);
        for loss in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let observed = identity.record_json(&FinalStepRecord {
                incoming_generation: "c".repeat(64),
                outgoing_generation: "d".repeat(64),
                loss,
            });
            // Then: nonfinite values refuse cleanly with NonFinite before JSON formatting.
            let failure = observed.err().ok_or("nonfinite loss must refuse")?;
            assert!(matches!(failure.class, OperationFailureClass::NonFinite));
            assert_eq!(failure.message, "train loss is nonfinite");
        }
        assert!(
            identity
                .record_json(&FinalStepRecord {
                    incoming_generation: "c".repeat(64),
                    outgoing_generation: "d".repeat(64),
                    loss: 0.25,
                })
                .is_ok()
        );
        Ok(())
    }
}
