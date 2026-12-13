//! Exact typed TensorPack stores for retained native cache values; no arithmetic or rounding.

use super::cache_error::CacheArtifactError;
use crate::data_type::{BFloat16, Tensor};
use crate::kernels::{KernelStorage, OperatorError};
use kamerton_contracts::v1::{ElementDataType, TensorShape};
use kamerton_tensorpack::{TensorName, TensorRecord};
use std::collections::BTreeMap;

pub(in crate::engine) trait CacheElement: KernelStorage {
    fn encode(values: &[Self]) -> Vec<u8>;
    fn decode(bytes: &[u8]) -> Vec<Self>;
}

impl CacheElement for f32 {
    fn encode(values: &[Self]) -> Vec<u8> {
        values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect()
    }
    fn decode(bytes: &[u8]) -> Vec<Self> {
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|word| Self::from_le_bytes(*word))
            .collect()
    }
}

impl CacheElement for BFloat16 {
    fn encode(values: &[Self]) -> Vec<u8> {
        values
            .iter()
            .flat_map(|value| value.to_bits().to_le_bytes())
            .collect()
    }
    fn decode(bytes: &[u8]) -> Vec<Self> {
        bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|word| Self::from_bits(u16::from_le_bytes(*word)))
            .collect()
    }
}

pub(in crate::engine) fn record<Element: CacheElement>(
    name: &str,
    tensor: &Tensor<Element>,
) -> Result<TensorRecord, CacheArtifactError> {
    TensorRecord::new(
        TensorName::parse(name).map_err(CacheArtifactError::format)?,
        Element::ELEMENT_DATA_TYPE,
        tensor.shape().dimensions().to_vec(),
        Element::encode(tensor.values()),
    )
    .map_err(CacheArtifactError::format)
}

pub(in crate::engine) fn metadata(
    name: &str,
    bytes: &[u8],
) -> Result<TensorRecord, CacheArtifactError> {
    TensorRecord::new(
        TensorName::parse(name).map_err(CacheArtifactError::format)?,
        ElementDataType::Unsigned8,
        vec![bytes.len() as u64],
        bytes.to_vec(),
    )
    .map_err(CacheArtifactError::format)
}

pub(in crate::engine) fn take<Element: CacheElement>(
    records: &mut BTreeMap<String, TensorRecord>,
    name: &str,
    shape: &[u64],
) -> Result<Tensor<Element>, CacheArtifactError> {
    let record = records
        .remove(name)
        .ok_or_else(|| CacheArtifactError::format("cache tensor absent"))?;
    if record.data_type() != Element::ELEMENT_DATA_TYPE || record.dimensions() != shape {
        return Err(CacheArtifactError::format(
            "cache tensor dtype/shape differs",
        ));
    }
    let values = Element::decode(record.payload());
    if values.iter().any(|value| value.load().is_err()) {
        return Err(OperatorError::NonFiniteValue.into());
    }
    Tensor::new(
        values,
        TensorShape::new(shape).map_err(CacheArtifactError::format)?,
    )
    .map_err(CacheArtifactError::format)
}

pub(in crate::engine) fn require_metadata(
    records: &mut BTreeMap<String, TensorRecord>,
    name: &str,
    expected: &[u8],
) -> Result<(), CacheArtifactError> {
    let record = records
        .remove(name)
        .ok_or_else(|| CacheArtifactError::format("cache metadata absent"))?;
    if record.data_type() != ElementDataType::Unsigned8
        || record.dimensions() != [record.payload().len() as u64]
    {
        return Err(CacheArtifactError::format(
            "cache metadata dtype/shape differs",
        ));
    }
    if record.payload() != expected {
        return Err(CacheArtifactError::IdentityMismatch);
    }
    Ok(())
}
