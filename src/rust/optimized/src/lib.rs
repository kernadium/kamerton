//! Engine-owned tiled mechanisms and explicit CPU scheduling for rust_optimized native optimized CPU.
//!
//! rust_educational/rust_optimized share host_optimizer, host_parameters and host_runner for optimizer,
//! initialization/reset material, parameter state and runner admission. Their agreement
//! counts as one implementation/evidence vote for those mechanisms (ARCH-001
//! invariants/20 and global_dependency_rules/6), not independent numerical evidence.

pub mod backend_adapter;
pub mod engine;
pub mod kernels;
pub mod runner;

// Each facade exposes its actual single-owned family API, not an engine-local copy.
pub use kamerton_configuration as configuration;
pub use kamerton_determinism as random_number_generation;
pub use kamerton_diagnostics as diagnostics;
pub use kamerton_dtypes as data_type;
pub use kamerton_host_optimizer as optimizer;
pub use kamerton_tensorpack as tensorpack;
