//! rust_optimized binds canonical host parameter state to its own graph route and private adoption.

use super::{ComputeProfile, EngineError, LogicalTensor};
use crate::kernels::{MatrixProductExecution, PackedBFloat16Panel};
use kamerton_configuration::{GraphParameterRole, ModelConfiguration, ParameterShapePlan};
use kamerton_host_parameters::{
    ParameterGenerationId, ParameterRegistry, ParameterRegistryEntry, capture_parameter_state,
    dump_parameter_state, initialize_parameters,
};

#[cfg(test)]
pub(super) fn take_bias_reads() -> usize {
    super::logical_tensor::take_bias_reads()
}

/// Complete fallible compute/packed/bias preparation, committed together by the engine owner.
pub(crate) struct PreparedCompute {
    pub(crate) parameters: Vec<LogicalTensor>,
    pub(crate) packed_weights: Vec<Option<PackedBFloat16Panel>>,
    pub(crate) bias: Option<Vec<f32>>,
}

impl PreparedCompute {
    pub(crate) fn new(
        parameters: &Parameters,
        profile: ComputeProfile,
        execution: &MatrixProductExecution,
    ) -> Result<Self, EngineError> {
        let mut compute = parameters.compute_with_execution(profile, execution)?;
        let plan = ParameterShapePlan::new(&parameters.model);
        let panel_width = if profile == ComputeProfile::BFloat16 {
            execution
                .output_lanes
                .as_ref()
                .and_then(|backend| backend.packed_panel_width())
        } else {
            None
        };
        let mut packed_weights = Vec::new();
        packed_weights
            .try_reserve_exact(compute.len())
            .map_err(|_| EngineError::Allocation)?;
        let mut bias = None;
        for (index, tensor) in compute.iter_mut().enumerate() {
            let role = plan.descriptor(index as u64)?.graph_role();
            if role == GraphParameterRole::OutputProjectionBias {
                #[cfg(test)]
                {
                    tensor.output_bias = true;
                }
                let mut values = Vec::new();
                values
                    .try_reserve_exact(tensor.shape().1)
                    .map_err(|_| EngineError::Allocation)?;
                values.extend((0..tensor.shape().1).map(|col| tensor.load(col)));
                bias = Some(values);
                packed_weights.push(None);
            } else if is_projection_weight(role)
                && let Some(width) = panel_width
                && let Some(view) = tensor.bfloat16_matrix_view()?
            {
                let panel = PackedBFloat16Panel::pack_transposed(view, width, execution)?;
                packed_weights.push(Some(panel));
            } else {
                packed_weights.push(None);
            }
        }
        Ok(Self {
            parameters: compute,
            packed_weights,
            bias,
        })
    }
}

const fn is_projection_weight(role: GraphParameterRole) -> bool {
    matches!(
        role,
        GraphParameterRole::InputProjectionWeight
            | GraphParameterRole::BlockUpProjectionWeight
            | GraphParameterRole::BlockGateProjectionWeight
            | GraphParameterRole::BlockDownProjectionWeight
            | GraphParameterRole::OutputProjectionWeight
    )
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum GenerationOrigin {
    InitialOrRestored,
    MutatedTransaction,
}

/// One canonical immutable binary32 master generation; compute stores stay engine-owned.
#[derive(Debug)]
pub struct Parameters {
    pub(crate) model: ModelConfiguration,
    pub(crate) registry: ParameterRegistry,
    origin: GenerationOrigin,
}

impl Parameters {
    /// Binds a complete canonical family registry to its exact model without re-encoding it.
    /// External byte/producer/generation authentication remains the composition owner's duty.
    ///
    /// # Errors
    /// Refuses any descriptor, inventory, or model mismatch before graph ownership is constructed.
    pub fn from_registry(
        model: ModelConfiguration,
        registry: ParameterRegistry,
    ) -> Result<Self, EngineError> {
        kamerton_host_parameters::require_registry_inventory(
            &ParameterShapePlan::new(&model),
            &registry,
        )?;
        Ok(Self {
            model,
            registry,
            origin: GenerationOrigin::InitialOrRestored,
        })
    }

    /// Initializes the frozen canonical parameter inventory through shared family host support.
    ///
    /// # Errors
    /// Refuses configuration, PRNG, provider, finite-value, or complete allocation failures.
    pub fn initialize(model: ModelConfiguration, seed: u64) -> Result<Self, EngineError> {
        Ok(Self {
            model,
            registry: initialize_parameters(&model, seed)?,
            origin: GenerationOrigin::InitialOrRestored,
        })
    }

    /// Authenticates retained graph-only master bytes; no seed or ambient state is substituted.
    ///
    /// # Errors
    /// Refuses byte-count, digest, inventory, dtype, or finite-value mismatches.
    pub fn capture(
        model: ModelConfiguration,
        bytes: &[u8],
        byte_count: u64,
        sha256: &str,
    ) -> Result<Self, EngineError> {
        Ok(Self {
            model,
            registry: capture_parameter_state(&model, bytes, byte_count, sha256)?,
            origin: GenerationOrigin::InitialOrRestored,
        })
    }

    /// Borrows canonical immutable binary32 master parameters.
    #[must_use]
    pub const fn registry(&self) -> &ParameterRegistry {
        &self.registry
    }

    /// Returns the verified canonical master fingerprint, refusing a mutated generation that
    /// collides with its own content digest.
    ///
    /// # Errors
    /// Refuses a mutated generation whose opaque identity equals its byte fingerprint.
    pub fn verified_fingerprint_sha256(&self) -> Result<&str, EngineError> {
        let fingerprint = self.registry.parameter_fingerprint_sha256();
        if self.origin == GenerationOrigin::MutatedTransaction
            && fingerprint == self.registry.generation_id()
        {
            return Err(EngineError::Authority);
        }
        Ok(fingerprint)
    }

    /// Projects complete canonical master bytes using the shared host codec.
    ///
    /// # Errors
    /// Refuses a mutated generation colliding with its byte fingerprint or a host codec failure.
    pub fn dump(&self) -> Result<kamerton_host_parameters::EngineStateDump, EngineError> {
        self.verified_fingerprint_sha256()?;
        Ok(dump_parameter_state(&self.model, &self.registry)?)
    }

    pub(crate) fn compute_with_execution(
        &self,
        profile: ComputeProfile,
        execution: &MatrixProductExecution,
    ) -> Result<Vec<LogicalTensor>, EngineError> {
        self.registry
            .entries()
            .iter()
            .map(|entry| {
                let dimensions = entry.shape().dimensions();
                let (rows, columns) = match dimensions {
                    [columns] => (1, *columns),
                    [rows, columns] => (*rows, *columns),
                    _ => return Err(EngineError::Shape),
                };
                LogicalTensor::store_slice_with_execution(
                    entry.values(),
                    usize::try_from(rows).map_err(|_| EngineError::Allocation)?,
                    usize::try_from(columns).map_err(|_| EngineError::Allocation)?,
                    profile,
                    execution,
                )
            })
            .collect()
    }

    pub(crate) fn next(
        &self,
        generation: ParameterGenerationId,
        values: Vec<Vec<f32>>,
    ) -> Result<Self, EngineError> {
        let plan = ParameterShapePlan::new(&self.model);
        if values.len() as u64 != plan.parameter_count()
            || generation.as_str() == self.registry.generation_id()
        {
            return Err(EngineError::Authority);
        }
        let entries = values
            .into_iter()
            .enumerate()
            .map(|(index, values)| {
                Ok(ParameterRegistryEntry::new(
                    plan.descriptor(index as u64)?,
                    values,
                )?)
            })
            .collect::<Result<Vec<_>, EngineError>>()?;
        let registry = ParameterRegistry::with_deferred_fingerprint(entries, generation);
        Ok(Self {
            model: self.model,
            registry,
            origin: GenerationOrigin::MutatedTransaction,
        })
    }
}
