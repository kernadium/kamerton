//! CubeCL allocation and parameter-observation adapters for the optimizer facade.

mod checkpoint;
mod phase_status;
mod reset_launch;
mod resident_port;
mod step_launch;
mod step_storage;

use cubecl::prelude::*;
use cubecl::std::tensor::TensorHandle;
use kamerton_contracts::v1::ElementDataType;

use crate::engine::{CubeClParameterRegistry, InitializedCubeClEngine};
use crate::optimizer::{
    OptimizerGradientDescriptor, OptimizerGradientSource, OptimizerGradientSourceError,
    OptimizerParameterDescriptor, OptimizerParameterSource, OptimizerParameterSourceError,
    OptimizerStateAllocationError, OptimizerStateAllocationPort, OptimizerStateInitialValue,
    OptimizerStateLoadPort, OptimizerStateTensorDescriptor,
};
use crate::optimizer::{device_program as step_kernel, device_reset_program as reset_kernel};
use reset_kernel::{
    fill_first_moment_positive_zero_code, fill_positive_one_binary32, fill_positive_zero_binary32,
    fill_second_moment_zero_code, fill_zero_unsigned64,
};

pub(crate) use resident_port::CubeClResidentOptimizerPort;

/// One rust_cubecl runtime allocation retained by optimizer-owned state.
pub struct CubeClOptimizerAllocation {
    tensor: TensorHandle,
}

impl CubeClOptimizerAllocation {
    pub(crate) const fn new(tensor: TensorHandle) -> Self {
        Self { tensor }
    }

    /// Returns a read-only borrow of the initialized device tensor.
    #[must_use]
    pub const fn tensor(&self) -> &TensorHandle {
        &self.tensor
    }
}

/// rust_cubecl adapter implementing the optimizer's consumer-owned allocation port with CubeCL.
pub struct CubeClOptimizerAllocationPort<'engine> {
    client: &'engine Client,
}

impl<'engine> CubeClOptimizerAllocationPort<'engine> {
    /// Borrows the initialized engine's exact runtime context without exposing it to optim.
    #[must_use]
    pub const fn new(engine: &'engine InitializedCubeClEngine) -> Self {
        Self {
            client: engine.client(),
        }
    }
}

impl OptimizerParameterSource for CubeClParameterRegistry {
    fn parameter_count(&self) -> Result<u64, OptimizerParameterSourceError> {
        u64::try_from(self.len()).map_err(|_error| OptimizerParameterSourceError::Unavailable)
    }

    fn parameter_generation_id(&self) -> Result<String, OptimizerParameterSourceError> {
        Ok(self.generation_id().as_str().to_owned())
    }

    fn descriptor(
        &self,
        index: u64,
    ) -> Result<OptimizerParameterDescriptor, OptimizerParameterSourceError> {
        let index =
            usize::try_from(index).map_err(|_error| OptimizerParameterSourceError::Unavailable)?;
        let entry = self
            .entries()
            .get(index)
            .ok_or(OptimizerParameterSourceError::Unavailable)?;
        Ok(OptimizerParameterDescriptor::new(
            entry.canonical_name().to_owned(),
            entry.shape().clone(),
        ))
    }
}

impl<Values> OptimizerGradientSource for crate::engine::CubeClGradientRegistry<Values> {
    fn gradient_count(&self) -> Result<u64, OptimizerGradientSourceError> {
        u64::try_from(self.len()).map_err(|_error| OptimizerGradientSourceError)
    }

    fn source_parameter_generation_id(&self) -> Result<String, OptimizerGradientSourceError> {
        Ok(self.source_parameter_generation_id().to_owned())
    }

    fn descriptor(
        &self,
        index: u64,
    ) -> Result<OptimizerGradientDescriptor, OptimizerGradientSourceError> {
        let index = usize::try_from(index).map_err(|_error| OptimizerGradientSourceError)?;
        let entry = self
            .entries()
            .get(index)
            .ok_or(OptimizerGradientSourceError)?;
        Ok(OptimizerGradientDescriptor::new(
            entry.canonical_name().to_owned(),
            entry.shape().clone(),
        ))
    }
}

impl OptimizerStateAllocationPort for CubeClOptimizerAllocationPort<'_> {
    type Allocation = CubeClOptimizerAllocation;

    fn allocate(
        &self,
        descriptor: &OptimizerStateTensorDescriptor,
        initial_value: OptimizerStateInitialValue,
    ) -> Result<Self::Allocation, OptimizerStateAllocationError> {
        if descriptor.data_type() != initial_value.data_type() {
            return Err(OptimizerStateAllocationError::Runtime {
                operation: "descriptor authentication",
                detail: "initial value dtype does not match its state descriptor".to_owned(),
            });
        }
        let dimensions = dimensions(descriptor)?;
        let element_count = usize::try_from(descriptor.shape().element_count())
            .map_err(|_error| OptimizerStateAllocationError::ExtentUnrepresentable)?;
        let element_type = state_element_type(descriptor.data_type()).ok_or_else(|| {
            OptimizerStateAllocationError::Runtime {
                operation: "descriptor authentication",
                detail: "unsupported optimizer state allocation dtype".to_owned(),
            }
        })?;
        let byte_count = element_count
            .checked_mul(element_type.size())
            .ok_or(OptimizerStateAllocationError::ExtentUnrepresentable)?;
        let tensor =
            TensorHandle::new_contiguous(dimensions, self.client.empty(byte_count), element_type);
        launch_initialization(self.client, &tensor, element_count, initial_value)?;
        Ok(CubeClOptimizerAllocation::new(tensor))
    }

    fn synchronize(&self) -> Result<(), OptimizerStateAllocationError> {
        self.client
            .flush()
            .map_err(|error| OptimizerStateAllocationError::Runtime {
                operation: "fresh-state synchronization",
                detail: error.to_string(),
            })
    }
}

impl OptimizerStateLoadPort for CubeClOptimizerAllocationPort<'_> {
    fn upload(
        &self,
        descriptor: &OptimizerStateTensorDescriptor,
        payload: &[u8],
    ) -> Result<Self::Allocation, OptimizerStateAllocationError> {
        let dimensions = dimensions(descriptor)?;
        let expected = usize::try_from(descriptor.shape().element_count())
            .map_err(|_| OptimizerStateAllocationError::ExtentUnrepresentable)?
            .checked_mul(
                usize::try_from(descriptor.data_type().byte_count())
                    .map_err(|_| OptimizerStateAllocationError::ExtentUnrepresentable)?,
            )
            .ok_or(OptimizerStateAllocationError::ExtentUnrepresentable)?;
        if payload.len() != expected {
            return Err(OptimizerStateAllocationError::Runtime {
                operation: "loaded-state descriptor authentication",
                detail: "payload byte count does not match its state descriptor".to_owned(),
            });
        }
        let element_type = state_element_type(descriptor.data_type()).ok_or_else(|| {
            OptimizerStateAllocationError::Runtime {
                operation: "loaded-state descriptor authentication",
                detail: "unsupported optimizer state upload dtype".to_owned(),
            }
        })?;
        #[cfg(test)]
        crate::transfer_observation::host_upload();
        let tensor = TensorHandle::new_contiguous(
            dimensions,
            self.client.create_from_slice(payload),
            element_type,
        );
        Ok(CubeClOptimizerAllocation::new(tensor))
    }
}

fn dimensions(
    descriptor: &OptimizerStateTensorDescriptor,
) -> Result<Vec<usize>, OptimizerStateAllocationError> {
    let mut dimensions = Vec::new();
    dimensions
        .try_reserve_exact(descriptor.shape().rank())
        .map_err(|_error| OptimizerStateAllocationError::AllocationFailed)?;
    for dimension in descriptor.shape().dimensions() {
        dimensions.push(
            usize::try_from(*dimension)
                .map_err(|_error| OptimizerStateAllocationError::ExtentUnrepresentable)?,
        );
    }
    Ok(dimensions)
}

/// Maps a stored optimizer-state dtype to its device element type; every other dtype has none.
fn state_element_type(data_type: ElementDataType) -> Option<ElemType> {
    match data_type {
        ElementDataType::Binary32 => Some(f32::elem_type_native()),
        ElementDataType::Unsigned8 => Some(u8::elem_type_native()),
        ElementDataType::Unsigned64 => Some(u64::elem_type_native()),
        _ => None,
    }
}

fn launch_initialization(
    client: &Client,
    tensor: &TensorHandle,
    element_count: usize,
    initial_value: OptimizerStateInitialValue,
) -> Result<(), OptimizerStateAllocationError> {
    let geometry = crate::launch_geometry::LaunchGeometry::query(client, element_count as u64)
        .map_err(|error| match error {
            crate::launch_geometry::GeometryError::InvalidRuntimeLimits => {
                OptimizerStateAllocationError::Runtime {
                    operation: "optimizer initialization geometry query",
                    detail: "selected client reports a zero one-dimensional launch limit"
                        .to_owned(),
                }
            }
            crate::launch_geometry::GeometryError::ExtentUnrepresentable => {
                OptimizerStateAllocationError::ExtentUnrepresentable
            }
        })?;
    let cube_count = CubeCount::Static(geometry.cube_count(), 1, 1);
    let cube_dimension = CubeDim::new_1d(geometry.resolved_width());
    match initial_value {
        OptimizerStateInitialValue::PositiveZeroBinary32 => {
            fill_positive_zero_binary32::launch(
                client,
                cube_count,
                cube_dimension,
                tensor.clone().into_arg(),
            );
        }
        OptimizerStateInitialValue::PositiveOneBinary32 => {
            fill_positive_one_binary32::launch(
                client,
                cube_count,
                cube_dimension,
                tensor.clone().into_arg(),
            );
        }
        OptimizerStateInitialValue::FirstMomentPositiveZeroCode => {
            fill_first_moment_positive_zero_code::launch(
                client,
                cube_count,
                cube_dimension,
                tensor.clone().into_arg(),
            );
        }
        OptimizerStateInitialValue::SecondMomentZeroCode => {
            fill_second_moment_zero_code::launch(
                client,
                cube_count,
                cube_dimension,
                tensor.clone().into_arg(),
            );
        }
        OptimizerStateInitialValue::ZeroUnsigned64 => {
            fill_zero_unsigned64::launch(
                client,
                cube_count,
                cube_dimension,
                tensor.clone().into_arg(),
            );
        }
    }
    Ok(())
}
