//! Minimal WebAssembly and native byte-buffer hosts for independently selected Rust engines.
//!
//! Build exactly one engine feature. Admission, state and numerics remain engine-owned;
//! the shell imports no browser service, clock, process or file system into WebAssembly.

#[cfg(any(
    all(feature = "educational", feature = "optimized"),
    not(any(feature = "educational", feature = "optimized"))
))]
compile_error!("select exactly one engine feature: educational or optimized");

// Native tests instrument the very same backend-free export bodies. This is source-body
// coverage, not a substitute for the separately registered wasm32 Node/browser checks.
#[cfg(any(target_family = "wasm", test))]
pub mod exports;

#[cfg(feature = "educational")]
pub use kamerton_educational::runner::execute_envelope;
#[cfg(feature = "optimized")]
pub use kamerton_optimized::runner::execute_envelope;

#[cfg(feature = "educational")]
pub use kamerton_educational::runner::MemoryTrainingSession;
#[cfg(feature = "optimized")]
pub use kamerton_optimized::runner::MemoryTrainingSession;

/// Selected physical output-lane width; scalar selection is reported as one.
#[must_use]
pub fn physical_lanes() -> usize {
    #[cfg(feature = "optimized")]
    {
        kamerton_optimized::backend_adapter::PortableOutputLanes::new().physical_lanes()
    }
    #[cfg(feature = "educational")]
    {
        1
    }
}
