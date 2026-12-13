//! rust_cubecl vendor-runtime adapters for backend-neutral facade ports.

mod optimizer;
pub(crate) use optimizer::CubeClResidentOptimizerPort;

pub use optimizer::{CubeClOptimizerAllocation, CubeClOptimizerAllocationPort};
