//! Runner-owned bridges between shared parameter storage and optimizer consumer ports.

mod optimizer_source;
mod optimizer_transaction;
mod reset_material;
mod transaction_identity;

pub use optimizer_source::RegistryParameterSource;
pub use optimizer_transaction::{NativeParameterTransaction, completed_values};
pub use reset_material::ResetMaterialProvider;
pub use transaction_identity::{
    HostOptimizerPhaseIdentity, optimizer_transaction_generation_sha256,
};
