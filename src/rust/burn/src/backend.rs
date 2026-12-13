//! Concrete Burn backend identities selected by rust_burn.

/// Burn's pinned ROCm backend.
///
/// With rust_burn's default `fusion` feature this is
/// `Fusion<CubeBackend>`; disabling that feature selects Burn's bare
/// `CubeBackend` arm for a controlled future comparison, both explicitly on ROCm.
#[cfg(feature = "rocm")]
pub type BurnRocmBackend = burn::backend::Rocm;

/// The tape-carrying backend used by rust_burn's ROCm training graph.
#[cfg(feature = "rocm")]
pub type BurnRocmTrainingBackend = burn::backend::Autodiff<BurnRocmBackend>;

/// Burn's own eager CPU backend, not LibTorch or a fallback.
pub type BurnCpuBackend = burn::backend::Flex;

/// The CPU decorator has the same model/adjoint implementation as the GPU decorator.
pub type BurnCpuTrainingBackend = burn::backend::Autodiff<BurnCpuBackend>;
