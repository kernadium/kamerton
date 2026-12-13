//! Required external reset fingerprint, composed from raw readback through the selected port.

use kamerton_configuration::ParameterShapePlan;

use crate::backend_adapter::CubeClResidentOptimizerPort;
use crate::engine::{
    CubeClParameterGenerationId, CubeClParameterRegistryEntry, HostParameter, fingerprint,
};
use crate::optimizer::OptimizerStepError;
use crate::optimizer::resident_device_port::ResidentOptimizerPort;

pub(super) fn authenticate_candidate(
    port: &CubeClResidentOptimizerPort<'_>,
    plan: &ParameterShapePlan,
    entries: &[CubeClParameterRegistryEntry],
) -> Result<CubeClParameterGenerationId, OptimizerStepError> {
    let mut host = Vec::new();
    host.try_reserve_exact(entries.len())
        .map_err(|_| OptimizerStepError::AllocationFailed)?;
    for (index, entry) in entries.iter().enumerate() {
        let descriptor = plan.descriptor(
            u64::try_from(index).map_err(|_| OptimizerStepError::ExtentUnrepresentable)?,
        )?;
        let values = port.read_binary32(entry.tensor(), descriptor.shape())?;
        host.push(HostParameter::new(descriptor, values).map_err(|error| {
            OptimizerStepError::Runtime {
                operation: "candidate generation authentication",
                detail: error.to_string(),
            }
        })?);
    }
    Ok(fingerprint(&host))
}
