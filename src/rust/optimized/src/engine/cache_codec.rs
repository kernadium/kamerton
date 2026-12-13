//! Exact native cache record transport, with no graph arithmetic or numerical reconstruction.

use super::{ComputeProfile, EngineError, LogicalTensor};
use kamerton_contracts::v1::ElementDataType;
use kamerton_tensorpack::{TensorName, TensorRecord};
use std::collections::BTreeMap;

pub(super) type RecordMap = BTreeMap<String, TensorRecord>;

pub(super) fn metadata(name: &str, value: &[u8]) -> Result<TensorRecord, EngineError> {
    Ok(TensorRecord::new(
        TensorName::parse(name)?,
        ElementDataType::Unsigned8,
        vec![value.len() as u64],
        value.to_vec(),
    )?)
}

pub(super) fn stats(name: &str, values: &[f32]) -> Result<TensorRecord, EngineError> {
    Ok(TensorRecord::new(
        TensorName::parse(name)?,
        ElementDataType::Binary32,
        vec![values.len() as u64],
        values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect(),
    )?)
}

pub(super) fn require_metadata(
    records: &mut RecordMap,
    name: &str,
    expected: &[u8],
) -> Result<(), EngineError> {
    let record = records.remove(name).ok_or(EngineError::Authority)?;
    if record.data_type() != ElementDataType::Unsigned8
        || record.dimensions() != [expected.len() as u64]
        || record.payload() != expected
    {
        return Err(EngineError::Authority);
    }
    Ok(())
}

pub(super) fn take_tensor(
    records: &mut RecordMap,
    name: &str,
    rows: usize,
    columns: usize,
    profile: ComputeProfile,
) -> Result<LogicalTensor, EngineError> {
    LogicalTensor::from_record(
        records.remove(name).ok_or(EngineError::Shape)?,
        rows,
        columns,
        profile,
    )
}

pub(super) fn take_stats(
    records: &mut RecordMap,
    name: &str,
    rows: usize,
    inverse: bool,
) -> Result<Vec<f32>, EngineError> {
    let record = records.remove(name).ok_or(EngineError::Shape)?;
    if record.data_type() != ElementDataType::Binary32 || record.dimensions() != [rows as u64] {
        return Err(EngineError::Shape);
    }
    let values = super::logical_tensor::binary32_storage(record.payload())?;
    if values
        .iter()
        .any(|value| *value < 0.0 || (inverse && *value == 0.0))
    {
        return Err(EngineError::NonFinite);
    }
    Ok(values)
}
