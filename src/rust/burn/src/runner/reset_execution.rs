//! Runner-owned concrete reset entry; the optimizer owns state/evidence and adapter raw execution.

use crate::backend_adapter::BurnOptimizerResetPort;
use crate::backend_adapter::{BurnOptimizerAllocation, BurnOptimizerContext};
use crate::engine::BurnParameterRegistry;
use crate::optimizer::{
    OptimizerResetCandidate, OptimizerResetError, OptimizerResetMaterialProvider,
    OptimizerResetRequest, execute_reset,
};
use crate::runner::BurnOptimizerState;
use kamerton_configuration::AdmittedConfiguration;
use kamerton_contracts::v1::NeuronResetGenerationLedger;
use kamerton_cryptography::sha256_hex_eq_constant_time;

/// Complete private rust_burn resident parameter, optimizer-state and reset-publication candidate.
pub type BurnOptimizerResetCandidate =
    OptimizerResetCandidate<BurnOptimizerAllocation, BurnParameterRegistry>;

/// Builds one complete nonalias resident reset candidate without changing the live owners.
///
/// All request, ledger, inventory, and provider bytes authenticate before device allocation. The
/// final transaction observes only bounded status, the unchanged update-count receipt, and the
/// explicit complete candidate-parameter readback required to validate finite parameter contents.
/// Transaction generation is bound to the authenticated reset, separately from parameter bytes.
///
/// # Errors
///
/// Returns a typed authority, material, allocation, runtime, numeric, or receipt refusal before a
/// candidate becomes observable.
pub fn reset_state<Provider>(
    configuration: &AdmittedConfiguration,
    context: &BurnOptimizerContext<'_>,
    current_state: &BurnOptimizerState,
    current_ledger: &NeuronResetGenerationLedger,
    request: OptimizerResetRequest<'_>,
    material_provider: &Provider,
) -> Result<BurnOptimizerResetCandidate, OptimizerResetError>
where
    Provider: OptimizerResetMaterialProvider + ?Sized,
{
    if !sha256_hex_eq_constant_time(
        configuration.configuration_sha256(),
        context.engine.configuration_sha256(),
    ) || configuration.model_configuration() != &context.engine.model_configuration()
        || configuration.execution_configuration() != context.engine.execution_configuration()
    {
        return Err(OptimizerResetError::InvalidAuthority("configuration"));
    }
    let port = BurnOptimizerResetPort { context };
    execute_reset(
        configuration,
        context,
        current_state,
        current_ledger,
        request,
        material_provider,
        &port,
    )
}
