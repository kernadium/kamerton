//! rust_optimized-owned checked SIMD primitives and explicit worker runtime implementations.

mod persistent_pool;
mod portable;

pub use persistent_pool::PersistentWorkerPool;
pub use portable::PortableOutputLanes;
