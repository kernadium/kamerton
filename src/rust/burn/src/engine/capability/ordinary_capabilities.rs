//! Executed rust_burn witnesses for the ordinary capability route, not metadata-only support flags.

use super::projection::{ProjectionContext, project_stored};
use burn::tensor::{DType, Device, FloatDType, Tensor, bf16};
#[cfg(feature = "rocm")]
use burn_cubecl::CubeDevice;

pub(super) use super::capability_observation::{
    BurnCapabilityWitness, BurnExecutedCapabilityObservation,
};
/// Queries explicit HIP device zero and runs only BF16/FP32 witnesses; never selects CPU.
///
/// # Errors
/// Refuses an unobserved target or a runtime failure without substituting a different device.
pub fn query_capability_evidence_unregistered() -> Result<BurnExecutedCapabilityObservation, String>
{
    query_capability_evidence_for_backend("burn_rocm")
}

/// Executes witnesses on the explicitly requested compiled backend, never a fallback.
///
/// # Errors
/// Refuses an unavailable backend or an actual runtime observation failure.
pub fn query_capability_evidence_for_backend(
    backend: &str,
) -> Result<BurnExecutedCapabilityObservation, String> {
    std::panic::catch_unwind(|| match backend {
        #[cfg(feature = "cpu")]
        "burn_flex" => query_cpu(),
        #[cfg(feature = "rocm")]
        "burn_rocm" => query_device(),
        _ => Err("Burn capability backend is not compiled or selected".into()),
    })
    .map_err(|_| "Burn selected-backend capability query panicked".to_owned())?
}

#[cfg(feature = "rocm")]
fn query_device() -> Result<BurnExecutedCapabilityObservation, String> {
    let hip_compilation_inputs = super::runtime::hip_compilation_inputs()?;
    let hip_runtime_version = cubecl_hip_sys::runtime_version()?;
    let runtime = CubeDevice::rocm(0).map_err(|error| error.to_string())?;
    let client = runtime.client();
    let properties = client.properties();
    let fingerprint = properties.identity.fingerprint.clone();
    let architecture = architecture(&fingerprint)
        .ok_or("HIP target identity was not observed")?
        .to_owned();
    let device = crate::graph_support::rocm_autodiff_device(0);
    let runtime_registered = [DType::BF16, DType::F32].map(|dtype| device.supports_dtype(dtype));
    let storage = [
        storage(&device, FloatDType::BF16),
        storage(&device, FloatDType::F32),
    ];
    let projection = projection(&device);
    device.sync().map_err(|error| format!("{error:?}"))?;
    Ok(BurnExecutedCapabilityObservation {
        resident_forward_sequence: None,
        backend_id: "burn_rocm".into(),
        native_configuration: Some(hip_compilation_inputs.native_configuration.clone()),
        runtime_libraries: hip_compilation_inputs.runtime_libraries.clone(),
        hip_compilation_inputs: Some(hip_compilation_inputs),
        hip_runtime_version: Some(hip_runtime_version),
        fp32_projection: None,
        architecture,
        device_name: properties.identity.name.clone(),
        fingerprint,
        runtime_registered,
        storage,
        projection,
        compute_units: properties.hardware.num_streaming_multiprocessors,
        shared_memory_bytes: properties.hardware.max_shared_memory_size,
        plane_width: (
            properties.hardware.plane_size_min,
            properties.hardware.plane_size_max,
        ),
    })
}

#[cfg(any(feature = "rocm", test))]
fn architecture(fingerprint: &str) -> Option<&str> {
    kamerton_contracts::v1::observed_target_suffix(fingerprint, "hip-kernel_")
}

#[cfg(feature = "cpu")]
fn query_cpu() -> Result<BurnExecutedCapabilityObservation, String> {
    let native_configuration = kamerton_native_inputs::authenticate_native_configuration_inputs()?;
    let device = crate::graph_support::cpu_autodiff_device();
    let architecture = std::env::consts::ARCH.to_owned();
    let left = Tensor::<2>::from_floats([[1.0_f32, 2.0], [-1.0, 0.5]], &device);
    let right = Tensor::<2>::from_floats([[1.0_f32, 0.0], [0.0, 1.0]], &device);
    let failures = ProjectionContext::default();
    let fp32_projection = observe(
        project_stored(left, right, failures.clone())
            .try_into_data()
            .map_err(|error| format!("{error:?}")),
        FloatDType::F32,
        &[1.0, 2.0, -1.0, 0.5],
        failures.detail(),
    );
    Ok(BurnExecutedCapabilityObservation {
        resident_forward_sequence: None,
        backend_id: "burn_flex".into(),
        native_configuration: Some(native_configuration),
        hip_compilation_inputs: None,
        runtime_libraries: Vec::new(),
        hip_runtime_version: None,
        fp32_projection: Some(fp32_projection),
        fingerprint: format!("flex-cpu_{architecture}"),
        architecture,
        device_name: "Burn Flex CPU".into(),
        runtime_registered: [DType::BF16, DType::F32].map(|dtype| device.supports_dtype(dtype)),
        storage: [
            storage(&device, FloatDType::BF16),
            storage(&device, FloatDType::F32),
        ],
        projection: projection(&device),
        compute_units: None,
        shared_memory_bytes: 0,
        plane_width: (0, 0),
    })
}

fn storage(device: &Device, dtype: FloatDType) -> BurnCapabilityWitness {
    let expected = [3.0_f32, -2.0, 0.5, 16.0];
    let source = Tensor::<1>::from_floats([1.0_f32, -1.0, 0.25, 8.0], device).cast(dtype);
    let other = Tensor::<1>::from_floats([2.0_f32, -1.0, 0.25, 8.0], device).cast(dtype);
    let output = source + other;
    observe(
        output.try_into_data().map_err(|error| format!("{error:?}")),
        dtype,
        &expected,
        None,
    )
}

fn projection(device: &Device) -> BurnCapabilityWitness {
    let left =
        Tensor::<2>::from_floats([[1.0_f32, 2.0], [-1.0, 0.5]], device).cast(FloatDType::BF16);
    let right =
        Tensor::<2>::from_floats([[1.0_f32, 0.0], [0.0, 1.0]], device).cast(FloatDType::BF16);
    let failures = ProjectionContext::default();
    let data = project_stored(left, right, failures.clone())
        .try_into_data()
        .map_err(|error| format!("{error:?}"));
    observe(
        data,
        FloatDType::BF16,
        &[1.0_f32, 2.0, -1.0, 0.5],
        failures.detail(),
    )
}

fn observe(
    data: Result<burn::tensor::TensorData, String>,
    dtype: FloatDType,
    expected: &[f32],
    setup_error: Option<String>,
) -> BurnCapabilityWitness {
    let expected_bits = expected.iter().map(|value| value.to_bits()).collect();
    let result = data.and_then(|data| {
        if data.dtype() != DType::from(dtype) {
            return Err("capability witness output dtype differs".into());
        }
        match dtype {
            FloatDType::BF16 => data.as_slice::<bf16>().map(|values| {
                values
                    .iter()
                    .map(|value| value.to_f32().to_bits())
                    .collect()
            }),
            _ => data
                .as_slice::<f32>()
                .map(|values| values.iter().map(|value| value.to_bits()).collect()),
        }
        .map_err(|error| format!("{error:?}"))
    });
    match result {
        Ok(observed) => BurnCapabilityWitness {
            expected_bits,
            observed_bits: Some(observed),
            error: setup_error,
        },
        Err(error) => BurnCapabilityWitness {
            expected_bits,
            observed_bits: None,
            error: Some(error),
        },
    }
}

#[cfg(test)]
#[path = "ordinary_capabilities/tests.rs"]
mod when_capability_observations_are_projected_tests;
