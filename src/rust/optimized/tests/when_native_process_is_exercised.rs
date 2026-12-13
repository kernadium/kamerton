//! Actual-process controls over tiny non-golden inputs; no reference qualification is implied.
#[path = "support/fixture.rs"]
mod fixture;
#[path = "support/when_graph_is_published.rs"]
mod graph_cases;
#[path = "support/when_memory_sessions_are_advanced.rs"]
mod memory_session_cases;
#[path = "support/when_resident_prediction_is_published.rs"]
mod prediction_cases;
#[path = "support/when_prefix_training_losses_are_published.rs"]
mod prefix_training_cases;
#[path = "support/when_authority_is_refused.rs"]
mod refusal_cases;
#[cfg(target_os = "linux")]
#[path = "support/when_ordinary_sessions_are_published.rs"]
mod session_cases;
#[path = "support/when_training_is_published.rs"]
mod training_cases;
