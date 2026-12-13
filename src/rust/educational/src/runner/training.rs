//! Training (`train-step`, `train`).

pub(super) mod resident_sequence;
pub(super) mod train_application;
pub(super) mod train_evidence;
pub(super) mod train_request;
pub(super) mod train_sequence;
pub(super) mod training_application;
pub(super) mod training_error;
pub(super) mod training_evidence;
pub(super) mod training_freeze;
pub(super) mod training_request;
pub(super) mod training_state;
pub(super) mod training_step;
#[cfg(test)]
pub(super) mod when_train_sequence_is_admitted_tests;
#[cfg(test)]
pub(super) mod when_train_sequence_is_executed_tests;
#[cfg(test)]
pub(super) mod when_train_step_is_composed_tests;
#[cfg(test)]
pub(super) mod when_training_state_is_resumed_tests;
