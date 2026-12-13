//! Native raw phase identity before compute rounding, using the canonical family codec.

use super::{EngineError, Target};
use kamerton_contracts::v1::ElementDataType;
use kamerton_cryptography::sha256_hex;
use kamerton_tensorpack::{TensorName, TensorRecord, encode_tensorpack};

#[derive(Clone)]
pub(crate) struct ContentIdentity {
    pub(crate) byte_count: u64,
    pub(crate) sha256: String,
}

pub(crate) fn input(
    values: &[f32],
    rows: usize,
    columns: usize,
) -> Result<ContentIdentity, EngineError> {
    record(
        "input",
        ElementDataType::Binary32,
        vec![rows as u64, columns as u64],
        values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect(),
    )
}

pub(crate) fn target(
    target: Target<'_>,
    rows: usize,
    columns: usize,
) -> Result<ContentIdentity, EngineError> {
    match target {
        Target::MeanSquaredError(values) => record(
            "target",
            ElementDataType::Binary32,
            vec![rows as u64, columns as u64],
            values
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect(),
        ),
        Target::SoftmaxCrossEntropy(labels) => record(
            "target",
            ElementDataType::Unsigned32,
            vec![rows as u64],
            labels
                .iter()
                .flat_map(|label| label.to_le_bytes())
                .collect(),
        ),
    }
}

fn record(
    name: &str,
    dtype: ElementDataType,
    dimensions: Vec<u64>,
    bytes: Vec<u8>,
) -> Result<ContentIdentity, EngineError> {
    let record = TensorRecord::new(TensorName::parse(name)?, dtype, dimensions, bytes)?;
    let bytes = encode_tensorpack(vec![record])?;
    Ok(ContentIdentity {
        byte_count: bytes.len() as u64,
        sha256: sha256_hex(&bytes),
    })
}
