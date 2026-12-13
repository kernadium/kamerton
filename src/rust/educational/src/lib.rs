//! Rust educational scalar graph with separately owned Rust-family support.
//!
//! host_optimizer, host_parameters and host_runner also serve rust_optimized: optimizer,
//! initialization/reset material, parameter state and runner admission count as one
//! implementation/evidence vote (ARCH-001 invariants/20, global_dependency_rules/6).
//! The scalar graph remains rust_educational-owned; shared agreement is not independent evidence.

pub mod configuration;
pub mod data_type;
pub mod diagnostics;
pub mod engine;
pub mod kernels;
pub mod optimizer;
pub mod random_number_generation;
pub mod runner;
pub use kamerton_tensorpack as tensorpack;

#[cfg(test)]
mod test_support;
