//! Arithmetic-unattested CubeCL dense-forward orchestration.

#[path = "dense_forward/kernel.rs"]
pub(crate) mod kernel;

#[cfg(test)]
#[path = "dense_forward/when_dense_forward_is_exercised_tests.rs"]
mod when_dense_forward_is_exercised_tests;

use cubecl::prelude::*;
use cubecl::std::tensor::TensorHandle;
use kamerton_contracts::v1::{
    DenseForwardHostInputs, DenseProjectionShape, DenseTensorRole, TensorShape,
};
use kamerton_device_support::host_boundary::first_nonfinite;

use crate::CubeClExecutionError;
use crate::launch_geometry::{GeometryError, LaunchGeometry};

/// One deterministic launch geometry for the current one-result-per-unit route.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DenseDispatchGeometry {
    geometry: LaunchGeometry,
}

impl DenseDispatchGeometry {
    /// Derives the minimal grid from an explicitly supplied runtime-query capacity.
    /// The actual engine path queries its selected client, including the grid limit.
    ///
    /// # Errors
    ///
    /// Returns [`CubeClExecutionError::DispatchGridOutOfRange`] when the required cube count does
    /// not fit CubeCL's unsigned 32-bit grid axis.
    pub fn for_shape(
        shape: &DenseProjectionShape,
        queried_capacity: u32,
    ) -> Result<Self, CubeClExecutionError> {
        let geometry = LaunchGeometry::from_limits(
            queried_capacity,
            queried_capacity,
            u32::MAX,
            shape.result().element_count(),
        );
        Self::checked(shape, geometry)
    }

    pub(crate) fn for_client(
        client: &Client,
        shape: &DenseProjectionShape,
    ) -> Result<Self, CubeClExecutionError> {
        Self::checked(
            shape,
            LaunchGeometry::query(client, shape.result().element_count()),
        )
    }

    fn checked(
        shape: &DenseProjectionShape,
        geometry: Result<LaunchGeometry, GeometryError>,
    ) -> Result<Self, CubeClExecutionError> {
        geometry
            .map(|geometry| Self { geometry })
            .map_err(|error| match error {
                GeometryError::InvalidRuntimeLimits => CubeClExecutionError::Runtime {
                    operation: "dense launch geometry query",
                    detail: "selected client reports a zero one-dimensional launch limit"
                        .to_owned(),
                },
                GeometryError::ExtentUnrepresentable => {
                    CubeClExecutionError::DispatchGridOutOfRange {
                        element_count: shape.result().element_count(),
                    }
                }
            })
    }

    /// Returns the queried one-dimensional capacity before capping to required work.
    #[must_use]
    pub const fn queried_capacity(self) -> u32 {
        self.geometry.queried_capacity()
    }

    /// Returns the number of workgroups along the used grid axis.
    #[must_use]
    pub const fn cube_count_x(self) -> u32 {
        self.geometry.cube_count()
    }

    /// Returns the number of work units in each workgroup.
    #[must_use]
    pub const fn cube_dimension_x(self) -> u32 {
        self.geometry.resolved_width()
    }
}

/// Executes one validated dense-forward request through an arithmetic-unattested CubeCL route.
///
/// Projection and bias addition are separate launches. Projection is stored to an engine-owned
/// tensor, synchronized, read back, checked for finite values, and then reloaded by the bias-add
/// launch. That storage boundary preserves the required two-rounding operation order.
///
/// The input DTO is an ephemeral host-ingress boundary, not a resident graph or optimizer-state
/// seam. Although this route rejects nonfinite inputs, projection results, and final results, it is
/// not admitted as a conformance-eligible route: emitted backend arithmetic and subnormal behavior have not
/// been attested.
///
/// # Errors
///
/// Returns [`CubeClExecutionError`] when a value is nonfinite, dimensions exceed the host/runtime
/// domain, launch-grid derivation fails, or CubeCL cannot synchronize or read either fresh
/// allocation.
pub fn execute_dense_forward_unattested(
    device: &cubecl::Device,
    inputs: DenseForwardHostInputs<'_, f32>,
) -> Result<Vec<f32>, CubeClExecutionError> {
    validate_host_inputs(&inputs)?;

    let shape = inputs.shape();
    let client = device.client();
    let geometry = DenseDispatchGeometry::for_client(&client, shape)?;
    let input = upload_tensor(
        &client,
        DenseTensorRole::Input,
        shape.input(),
        inputs.input(),
    )?;
    let weight = upload_tensor(
        &client,
        DenseTensorRole::Weight,
        shape.weight(),
        inputs.weight(),
    )?;
    let bias = upload_tensor(&client, DenseTensorRole::Bias, shape.bias(), inputs.bias())?;

    let projection = empty_tensor(&client, DenseTensorRole::Result, shape.result())?;
    kernel::launch_projection(&client, shape, geometry, input, weight, projection.clone())?;
    let projection_values = read_tensor(
        &client,
        projection.clone(),
        shape.result(),
        "projection readback",
    )?;
    validate_projection(&projection_values)?;

    let result = empty_tensor(&client, DenseTensorRole::Result, shape.result())?;
    kernel::launch_bias_add(&client, shape, geometry, projection, bias, result.clone())?;
    let result_values = read_tensor(&client, result, shape.result(), "result readback")?;
    validate_result(&result_values)?;
    Ok(result_values)
}

fn validate_host_inputs(
    inputs: &DenseForwardHostInputs<'_, f32>,
) -> Result<(), CubeClExecutionError> {
    validate_host_tensor(DenseTensorRole::Input, inputs.input())?;
    validate_host_tensor(DenseTensorRole::Weight, inputs.weight())?;
    validate_host_tensor(DenseTensorRole::Bias, inputs.bias())
}

fn validate_host_tensor(role: DenseTensorRole, values: &[f32]) -> Result<(), CubeClExecutionError> {
    if let Some(index) = first_nonfinite(values) {
        return Err(CubeClExecutionError::NonFiniteHostInput { role, index });
    }
    Ok(())
}

fn validate_projection(values: &[f32]) -> Result<(), CubeClExecutionError> {
    if let Some(index) = first_nonfinite(values) {
        return Err(CubeClExecutionError::NonFiniteProjection { index });
    }
    Ok(())
}

fn validate_result(values: &[f32]) -> Result<(), CubeClExecutionError> {
    if let Some(index) = first_nonfinite(values) {
        return Err(CubeClExecutionError::NonFiniteResult { index });
    }
    Ok(())
}

fn upload_tensor(
    client: &Client,
    role: DenseTensorRole,
    shape: &TensorShape,
    values: &[f32],
) -> Result<TensorHandle, CubeClExecutionError> {
    let dimensions = host_dimensions(role, shape)?;
    #[cfg(test)]
    crate::transfer_observation::host_upload();
    let handle = client.create_from_slice(f32::as_bytes(values));
    Ok(TensorHandle::new_contiguous(
        dimensions,
        handle,
        native_binary32_storage()?,
    ))
}

fn empty_tensor(
    client: &Client,
    role: DenseTensorRole,
    shape: &TensorShape,
) -> Result<TensorHandle, CubeClExecutionError> {
    let dimensions = host_dimensions(role, shape)?;
    let element_count = dimensions.iter().copied().product::<usize>();
    let byte_count = element_count.checked_mul(size_of::<f32>()).ok_or(
        CubeClExecutionError::HostDimensionOutOfRange {
            role,
            dimension: shape.element_count(),
        },
    )?;
    Ok(TensorHandle::new_contiguous(
        dimensions,
        client.empty(byte_count),
        native_binary32_storage()?,
    ))
}

fn read_tensor(
    client: &Client,
    tensor: TensorHandle,
    shape: &TensorShape,
    operation: &'static str,
) -> Result<Vec<f32>, CubeClExecutionError> {
    #[cfg(test)]
    crate::transfer_observation::graph(crate::CubeClGraphStage::Prediction);
    let bytes = client
        .read_one(tensor.handle)
        .map_err(|error| CubeClExecutionError::Runtime {
            operation,
            detail: error.to_string(),
        })?;
    let element_count = usize::try_from(shape.element_count()).map_err(|_conversion_error| {
        CubeClExecutionError::HostDimensionOutOfRange {
            role: DenseTensorRole::Result,
            dimension: shape.element_count(),
        }
    })?;
    let expected = element_count.checked_mul(size_of::<f32>()).ok_or(
        CubeClExecutionError::HostDimensionOutOfRange {
            role: DenseTensorRole::Result,
            dimension: shape.element_count(),
        },
    )?;
    if bytes.len() != expected {
        return Err(CubeClExecutionError::ReadbackByteCountMismatch {
            operation,
            expected,
            actual: bytes.len(),
        });
    }
    Ok(f32::from_bytes(&bytes).to_vec())
}

fn host_dimensions(
    role: DenseTensorRole,
    shape: &TensorShape,
) -> Result<Vec<usize>, CubeClExecutionError> {
    shape
        .dimensions()
        .iter()
        .copied()
        .map(|dimension| host_dimension(role, dimension))
        .collect()
}

pub(super) fn host_dimension(
    role: DenseTensorRole,
    dimension: u64,
) -> Result<usize, CubeClExecutionError> {
    usize::try_from(dimension).map_err(|_conversion_error| {
        CubeClExecutionError::HostDimensionOutOfRange { role, dimension }
    })
}

fn native_binary32_storage() -> Result<ElemType, CubeClExecutionError> {
    Ok(f32::elem_type_native())
}
