//! Immutable engine-owned Burn parameter entries and canonical generation fingerprint.

use core::fmt;

use burn::tensor::{DType, Device, Tensor, TensorData, Transaction};
use kamerton_configuration::ParameterShapeDescriptor;
use kamerton_contracts::v1::TensorShape;
use kamerton_cryptography::is_lowercase_sha256_hex;
use kamerton_host_parameters::{
    ParameterInitializationError, parameter_entries_fingerprint_sha256,
    tensor_dimensions as host_dimensions,
};

pub(super) use kamerton_host_parameters::ParameterRegistryEntry as HostParameter;

use super::BurnParameterInitializationError;
#[cfg(any(feature = "cpu", feature = "rocm"))]
use super::RankedTensor;

#[cfg(any(feature = "cpu", feature = "rocm"))]
pub(crate) enum BurnResidentParameterRegistryError {
    Invalid,
    NonFinite,
}

/// One lowercase SHA-256 identity for a complete rust_burn parameter generation.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct BurnParameterGenerationId(String);

impl BurnParameterGenerationId {
    /// Admits a digest spelling; callers separately authenticate its authority for their bytes.
    #[must_use]
    pub fn parse(value: &str) -> Option<Self> {
        is_lowercase_sha256_hex(value).then(|| Self(value.to_owned()))
    }
    /// Returns the exact lowercase SHA-256 spelling.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for BurnParameterGenerationId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

#[derive(Debug)]
enum BurnParameterTensor {
    RankOne(Tensor<1>),
    RankTwo(Tensor<2>),
}

/// One immutable canonical parameter entry backed by a Burn tensor.
#[derive(Debug)]
pub struct BurnParameterRegistryEntry {
    descriptor: ParameterShapeDescriptor,
    tensor: BurnParameterTensor,
}

impl BurnParameterRegistryEntry {
    /// Returns the exact canonical GRAPH-001 parameter name.
    #[must_use]
    pub fn canonical_name(&self) -> &str {
        self.descriptor.canonical_name()
    }

    /// Returns the immutable canonical logical shape.
    #[must_use]
    pub const fn shape(&self) -> &TensorShape {
        self.descriptor.shape()
    }

    /// Returns the rank-one Burn tensor for a scale or bias entry.
    #[must_use]
    pub fn rank_one_tensor(&self) -> Option<&Tensor<1>> {
        match &self.tensor {
            BurnParameterTensor::RankOne(tensor) => Some(tensor),
            BurnParameterTensor::RankTwo(_) => None,
        }
    }

    /// Returns the rank-two Burn tensor for a matrix entry.
    #[must_use]
    pub fn rank_two_tensor(&self) -> Option<&Tensor<2>> {
        match &self.tensor {
            BurnParameterTensor::RankOne(_) => None,
            BurnParameterTensor::RankTwo(tensor) => Some(tensor),
        }
    }

    pub(crate) fn register_readback(&self, transaction: Transaction) -> Transaction {
        match &self.tensor {
            BurnParameterTensor::RankOne(tensor) => {
                transaction.register(tensor.clone().without_autodiff())
            }
            BurnParameterTensor::RankTwo(tensor) => {
                transaction.register(tensor.clone().without_autodiff())
            }
        }
    }
}

/// One complete immutable rust_burn Burn parameter generation in canonical GRAPH-001 order.
#[derive(Debug)]
pub struct BurnParameterRegistry {
    entries: Box<[BurnParameterRegistryEntry]>,
    generation_id: BurnParameterGenerationId,
}

impl BurnParameterRegistry {
    pub(super) fn upload_with_generation(
        device: &Device,
        host_parameters: Vec<HostParameter>,
        generation_id: BurnParameterGenerationId,
    ) -> Result<Self, BurnParameterInitializationError> {
        let mut registry = Self::upload(device, host_parameters)?;
        registry.generation_id = generation_id;
        Ok(registry)
    }
    pub(super) fn upload(
        device: &Device,
        host_parameters: Vec<HostParameter>,
    ) -> Result<Self, BurnParameterInitializationError> {
        let generation_id = fingerprint(&host_parameters);
        let mut entries = Vec::new();
        entries
            .try_reserve_exact(host_parameters.len())
            .map_err(|_| BurnParameterInitializationError::AllocationFailed)?;
        for parameter in host_parameters {
            entries.push(upload_parameter(device, parameter)?);
        }
        Ok(Self {
            entries: entries.into_boxed_slice(),
            generation_id,
        })
    }

    #[cfg(any(feature = "cpu", feature = "rocm"))]
    pub(crate) fn from_resident(
        parameters: Box<[(ParameterShapeDescriptor, RankedTensor)]>,
        generation_id: String,
    ) -> Result<Self, BurnResidentParameterRegistryError> {
        if !is_lowercase_sha256_hex(&generation_id) {
            return Err(BurnResidentParameterRegistryError::Invalid);
        }
        let mut entries = Vec::new();
        entries
            .try_reserve_exact(parameters.len())
            .map_err(|_error| BurnResidentParameterRegistryError::Invalid)?;
        for (descriptor, tensor) in parameters {
            if tensor.data_type() != DType::F32
                || tensor.dimensions().as_slice() != host_dimensions_resident(descriptor.shape())?
            {
                return Err(BurnResidentParameterRegistryError::Invalid);
            }
            let tensor = match tensor {
                RankedTensor::RankOne(tensor) => {
                    BurnParameterTensor::RankOne(into_autodiff_parameter(tensor))
                }
                RankedTensor::RankTwo(tensor) => {
                    BurnParameterTensor::RankTwo(into_autodiff_parameter(tensor))
                }
            };
            entries.push(BurnParameterRegistryEntry { descriptor, tensor });
        }
        Ok(Self {
            entries: entries.into_boxed_slice(),
            generation_id: BurnParameterGenerationId(generation_id),
        })
    }

    #[cfg(any(feature = "cpu", feature = "rocm"))]
    pub(crate) fn from_resident_readback(
        parameters: Box<[(ParameterShapeDescriptor, RankedTensor)]>,
        readback: Vec<TensorData>,
        generation_id: String,
    ) -> Result<Self, BurnResidentParameterRegistryError> {
        if parameters.len() != readback.len() {
            return Err(BurnResidentParameterRegistryError::Invalid);
        }
        let mut host_parameters = Vec::new();
        host_parameters
            .try_reserve_exact(parameters.len())
            .map_err(|_error| BurnResidentParameterRegistryError::Invalid)?;
        for ((descriptor, tensor), data) in parameters.iter().zip(readback) {
            let dimensions = host_dimensions_resident(descriptor.shape())?;
            if tensor.data_type() != DType::F32
                || tensor.dimensions() != dimensions
                || data.dtype() != DType::F32
                || data.shape().as_slice() != dimensions
            {
                return Err(BurnResidentParameterRegistryError::Invalid);
            }
            let observed = data
                .as_slice::<f32>()
                .map_err(|_error| BurnResidentParameterRegistryError::Invalid)?;
            let mut values = Vec::new();
            values
                .try_reserve_exact(observed.len())
                .map_err(|_error| BurnResidentParameterRegistryError::Invalid)?;
            values.extend_from_slice(observed);
            host_parameters.push(HostParameter::new(descriptor.clone(), values).map_err(
                |error| match error {
                    ParameterInitializationError::NonFiniteValue => {
                        BurnResidentParameterRegistryError::NonFinite
                    }
                    _ => BurnResidentParameterRegistryError::Invalid,
                },
            )?);
        }
        Self::from_resident(parameters, generation_id)
    }

    /// Returns the complete canonical entry count.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns whether the complete registry contains no parameters.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Returns all Burn entries in canonical GRAPH-001 order.
    #[must_use]
    pub fn entries(&self) -> &[BurnParameterRegistryEntry] {
        &self.entries
    }

    /// Returns an entry by exact canonical name.
    #[must_use]
    pub fn get(&self, canonical_name: &str) -> Option<&BurnParameterRegistryEntry> {
        self.entries
            .iter()
            .find(|entry| entry.canonical_name() == canonical_name)
    }

    /// Returns the lowercase SHA-256 over names, shapes, and initialized little-endian bits.
    #[must_use]
    pub const fn generation_id(&self) -> &BurnParameterGenerationId {
        &self.generation_id
    }
}

#[cfg(any(feature = "cpu", feature = "rocm"))]
fn into_autodiff_parameter<const DIMENSION: usize>(tensor: Tensor<DIMENSION>) -> Tensor<DIMENSION> {
    if tensor.device().is_autodiff() {
        tensor
    } else {
        Tensor::from_inner(tensor)
    }
}

fn upload_parameter(
    device: &Device,
    parameter: HostParameter,
) -> Result<BurnParameterRegistryEntry, BurnParameterInitializationError> {
    let (descriptor, values) = parameter.into_parts();
    let dimensions = host_dimensions(descriptor.shape())?;
    let values = Vec::from(values);
    let tensor = match dimensions.as_slice() {
        [length] => {
            #[cfg(all(test, any(feature = "cpu", feature = "rocm")))]
            crate::transfer_observation::host_upload();
            BurnParameterTensor::RankOne(Tensor::from_data(
                TensorData::new(values, [*length]),
                (device, DType::F32),
            ))
        }
        [rows, columns] => {
            #[cfg(all(test, any(feature = "cpu", feature = "rocm")))]
            crate::transfer_observation::host_upload();
            BurnParameterTensor::RankTwo(Tensor::from_data(
                TensorData::new(values, [*rows, *columns]),
                (device, DType::F32),
            ))
        }
        _ => return Err(BurnParameterInitializationError::PlanMismatch),
    };
    Ok(BurnParameterRegistryEntry { descriptor, tensor })
}

#[cfg(any(feature = "cpu", feature = "rocm"))]
fn host_dimensions_resident(
    shape: &TensorShape,
) -> Result<Vec<usize>, BurnResidentParameterRegistryError> {
    shape
        .dimensions()
        .iter()
        .copied()
        .map(|dimension| {
            usize::try_from(dimension).map_err(|_error| BurnResidentParameterRegistryError::Invalid)
        })
        .collect()
}

pub(super) fn fingerprint(parameters: &[HostParameter]) -> BurnParameterGenerationId {
    BurnParameterGenerationId(parameter_entries_fingerprint_sha256(parameters))
}
