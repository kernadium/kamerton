//! Capability DTO grouping; each mechanism is kept in its focused Rust module.

mod evidence;
mod facts;
mod identity;
mod predicate;
mod result;
mod rows;

pub use evidence::{CapabilityEvidenceReference, CapabilityEvidenceValues};
pub use facts::{
    CacheCapacity, CacheHierarchy, CacheLevel, CapabilityFactSlot, CapabilityTopology,
};
pub use identity::{CapabilityDeviceKey, CapabilityPredicateReference, TargetIdentity};
pub use predicate::CapabilityPredicateRow;
pub use result::CapabilitiesResult;
pub use rows::{CapabilityDeviceRow, DtypeCapabilityRow, InstructionRoute, NativeMatrixTileShape};

pub(super) use evidence::{CapabilityEvidenceKind, evidence_kind};
