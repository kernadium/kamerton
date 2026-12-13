//! Ordinary rust_burn process boundary; no registration, fallback, or numerical attestation implied.

// Process entry, admission and execution, the graph, optimizer and reset verbs, and outcomes.
mod admission;
mod application;
#[macro_use]
mod outcome;
mod apply_optimizer;
mod backward;
mod backward_from_cache;
#[cfg(any(feature = "cpu", feature = "rocm"))]
mod batch_identity;
#[cfg(any(feature = "cpu", feature = "rocm"))]
mod cache_authority;
#[cfg(feature = "cpu")]
mod cpu_workers;
mod dump_activations;
pub(crate) mod execution;
mod forward;
#[cfg(any(feature = "cpu", feature = "rocm"))]
mod forward_sequence;
#[cfg(any(feature = "cpu", feature = "rocm"))]
mod graph;
mod graph_operation;
mod initialization;
mod ordinary_session;
mod parameter_authority;
mod reset;
#[cfg(any(feature = "cpu", feature = "rocm"))]
mod snapshot;
// Where the ROCm backend's CubeCL keeps saved tuning choices: the declared root when one is named.
#[cfg(feature = "rocm")]
mod tuning_root;
#[cfg(any(feature = "cpu", feature = "rocm"))]
mod update_publication;
#[cfg(test)]
mod when_ordinary_boundary_is_admitted_tests;

// Capabilities: evidence, registry, products, results, the ordinary-route guard, residency.
#[path = "capability/capability_application.rs"]
mod capability_application;
#[cfg(any(feature = "cpu", feature = "rocm", test))]
#[path = "capability/capability_evidence.rs"]
mod capability_evidence;
#[cfg(any(feature = "cpu", feature = "rocm", test))]
#[path = "capability/capability_product.rs"]
mod capability_product;
#[cfg(any(feature = "cpu", feature = "rocm", test))]
#[path = "capability/capability_registry.rs"]
mod capability_registry;
#[cfg(any(feature = "cpu", feature = "rocm", test))]
#[path = "capability/capability_result.rs"]
mod capability_result;
#[cfg(any(feature = "cpu", feature = "rocm", test))]
#[path = "capability/ordinary_capability.rs"]
mod ordinary_capability;
#[cfg(any(feature = "cpu", feature = "rocm"))]
#[path = "capability/resident_observation.rs"]
mod resident_observation;
#[cfg(any(feature = "cpu", feature = "rocm", test))]
#[path = "capability/training_state_residency.rs"]
mod training_state_residency;

// Self-test: the declared roster, retained cases and fixtures, and native execution.
#[cfg(any(feature = "cpu", feature = "rocm", test))]
#[path = "selftest/declared_selftest.rs"]
mod declared_selftest;
#[cfg(any(feature = "cpu", feature = "rocm", test))]
#[path = "selftest/selftest_application.rs"]
mod selftest_application;
#[cfg(any(feature = "cpu", feature = "rocm"))]
#[path = "selftest/selftest_case.rs"]
mod selftest_case;
#[cfg(any(feature = "cpu", feature = "rocm", test))]
#[path = "selftest/selftest_common.rs"]
mod selftest_common;
#[cfg(any(feature = "cpu", feature = "rocm", test))]
#[path = "selftest/selftest_execution.rs"]
mod selftest_execution;
#[cfg(any(feature = "cpu", feature = "rocm", test))]
#[path = "selftest/selftest_fixture.rs"]
mod selftest_fixture;
#[cfg(any(feature = "cpu", feature = "rocm"))]
#[path = "selftest/selftest_graph.rs"]
mod selftest_graph;
#[cfg(any(feature = "cpu", feature = "rocm"))]
#[path = "selftest/selftest_optimizer.rs"]
mod selftest_optimizer;

// Training (`train`, `train-step`) and the training state both verbs share.
#[path = "training/train.rs"]
mod train;
#[path = "training/train_step.rs"]
mod train_step;
#[cfg(any(feature = "cpu", feature = "rocm"))]
#[path = "training/training_state.rs"]
mod training_state;

pub use application::{run_process, run_process_with_source};

#[cfg(all(test, any(feature = "cpu", feature = "rocm")))]
pub(crate) use execution::admitted_execution as test_admitted_execution;

#[cfg(any(feature = "cpu", feature = "rocm"))]
type PublishedPhase = (
    Vec<kamerton_runner_support::PublishedMember<'static>>,
    kamerton_contracts::v1::ProtocolJsonValue,
);
