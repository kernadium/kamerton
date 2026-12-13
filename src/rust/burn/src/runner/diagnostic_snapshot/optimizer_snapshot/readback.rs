//! Typed Burn transaction readback for one rust_burn optimizer diagnostic snapshot.

use burn::tensor::{DType, TensorData, Transaction};
use kamerton_contracts::v1::{ElementDataType, TensorShape};
use kamerton_diagnostics::DiagnosticNumericSeries;
use kamerton_dtypes::{
    BlockwiseQ8MomentKind, BlockwiseQ8ValuesDecodeError, decode_blockwise_q8_moment_values,
};

use super::super::BurnDiagnosticCaptureError;
use crate::backend_adapter::BurnOptimizerAllocation;
use crate::engine::{BurnParameterReadbackError, binary32_payload};
use crate::optimizer::{OptimizerMomentState, OptimizerStateTensor, authenticated_codebook};
use crate::runner::BurnOptimizerState;

pub(super) struct AuthenticatedCodebooks {
    first: [f32; 256],
    second: [f32; 256],
}

impl AuthenticatedCodebooks {
    pub(super) const fn first(&self) -> &[f32; 256] {
        &self.first
    }

    fn select(&self, kind: BlockwiseQ8MomentKind) -> &[f32; 256] {
        match kind {
            BlockwiseQ8MomentKind::First => &self.first,
            BlockwiseQ8MomentKind::Second => &self.second,
        }
    }
}

pub(super) fn authenticated_codebooks(
    state: &BurnOptimizerState,
) -> Result<Option<AuthenticatedCodebooks>, BurnDiagnosticCaptureError> {
    let required = state.parameter_states().iter().any(|parameter| {
        matches!(
            parameter.first_moment(),
            OptimizerMomentState::BlockwiseQ8(_)
        ) || matches!(
            parameter.second_moment(),
            OptimizerMomentState::BlockwiseQ8(_)
        )
    });
    required
        .then(|| {
            Ok(AuthenticatedCodebooks {
                first: authenticated_codebook(BlockwiseQ8MomentKind::First)?,
                second: authenticated_codebook(BlockwiseQ8MomentKind::Second)?,
            })
        })
        .transpose()
}

pub(super) fn readback_transaction(
    state: &BurnOptimizerState,
) -> Result<(Transaction, usize), BurnDiagnosticCaptureError> {
    let ages = state.cohort_ages();
    let mut transaction = Transaction::default();
    for tensor in [
        ages.first_beta_product(),
        ages.second_beta_product(),
        ages.update_count(),
    ] {
        transaction = tensor.allocation().register_readback(transaction);
    }
    let mut expected = 3_usize;
    for parameter in state.parameter_states() {
        for moment in [parameter.first_moment(), parameter.second_moment()] {
            match moment {
                OptimizerMomentState::Binary32(tensor) => {
                    transaction = tensor.allocation().register_readback(transaction);
                    expected = checked_increment(expected, 1)?;
                }
                OptimizerMomentState::BlockwiseQ8(moment) => {
                    transaction = moment
                        .moment_code()
                        .allocation()
                        .register_readback(transaction);
                    transaction = moment
                        .moment_scale()
                        .allocation()
                        .register_readback(transaction);
                    expected = checked_increment(expected, 2)?;
                }
            }
        }
    }
    Ok((transaction, expected))
}

pub(super) fn capture_moment(
    moment: &OptimizerMomentState<BurnOptimizerAllocation>,
    data: &mut impl Iterator<Item = TensorData>,
    codebooks: Option<&AuthenticatedCodebooks>,
) -> Result<(DiagnosticNumericSeries, bool), BurnDiagnosticCaptureError> {
    match moment {
        OptimizerMomentState::Binary32(tensor) => {
            Ok((series(&read_binary32(tensor, next_data(data)?)?)?, false))
        }
        OptimizerMomentState::BlockwiseQ8(moment) => {
            let codes = read_unsigned8(moment.moment_code(), next_data(data)?)?;
            let scales = read_binary32(moment.moment_scale(), next_data(data)?)?;
            let kind = moment.moment_kind();
            let codebook = codebooks
                .map(|codebooks| codebooks.select(kind))
                .ok_or(BurnDiagnosticCaptureError::StateMismatch)?;
            Ok((series(&decode_q8(kind, &codes, &scales, codebook)?)?, true))
        }
    }
}

fn decode_q8(
    kind: BlockwiseQ8MomentKind,
    codes: &[u8],
    scales: &[f32],
    codebook: &[f32; 256],
) -> Result<Vec<f32>, BurnDiagnosticCaptureError> {
    decode_blockwise_q8_moment_values(kind, codebook, codes, scales).map_err(|error| match error {
        BlockwiseQ8ValuesDecodeError::ScaleCountMismatch
        | BlockwiseQ8ValuesDecodeError::IndexOverflow => BurnDiagnosticCaptureError::StateMismatch,
        BlockwiseQ8ValuesDecodeError::AllocationFailed => {
            BurnDiagnosticCaptureError::AllocationFailed
        }
        BlockwiseQ8ValuesDecodeError::Codec(codec) => BurnDiagnosticCaptureError::from(codec),
    })
}

pub(super) fn read_binary32(
    tensor: &OptimizerStateTensor<BurnOptimizerAllocation>,
    data: TensorData,
) -> Result<Vec<f32>, BurnDiagnosticCaptureError> {
    if tensor.descriptor().data_type() != ElementDataType::Binary32 {
        return Err(invalid_tensor(tensor));
    }
    let payload =
        binary32_payload(tensor.descriptor().shape().dimensions(), &data).map_err(|error| {
            match error {
                BurnParameterReadbackError::AllocationFailed => {
                    BurnDiagnosticCaptureError::AllocationFailed
                }
                BurnParameterReadbackError::ShapeOrDataTypeMismatch
                | BurnParameterReadbackError::NonFiniteValue { .. } => invalid_tensor(tensor),
            }
        })?;
    let (words, remainder) = payload.as_chunks::<4>();
    if !remainder.is_empty() {
        return Err(invalid_tensor(tensor));
    }
    let mut values = Vec::new();
    values
        .try_reserve_exact(words.len())
        .map_err(|_error| BurnDiagnosticCaptureError::AllocationFailed)?;
    values.extend(
        words
            .iter()
            .map(|word| f32::from_bits(u32::from_le_bytes(*word))),
    );
    Ok(values)
}

fn read_unsigned8(
    tensor: &OptimizerStateTensor<BurnOptimizerAllocation>,
    data: TensorData,
) -> Result<Vec<u8>, BurnDiagnosticCaptureError> {
    if tensor.descriptor().data_type() != ElementDataType::Unsigned8
        || data.dtype() != DType::U8
        || !shape_matches(tensor.descriptor().shape(), &data)
    {
        return Err(invalid_tensor(tensor));
    }
    let values = data
        .as_slice::<u8>()
        .map_err(|_error| invalid_tensor(tensor))?;
    let mut result = Vec::new();
    result
        .try_reserve_exact(values.len())
        .map_err(|_error| BurnDiagnosticCaptureError::AllocationFailed)?;
    result.extend_from_slice(values);
    Ok(result)
}

pub(super) fn read_unsigned64(
    tensor: &OptimizerStateTensor<BurnOptimizerAllocation>,
    data: TensorData,
) -> Result<u64, BurnDiagnosticCaptureError> {
    if tensor.descriptor().data_type() != ElementDataType::Unsigned64
        || !tensor.descriptor().shape().dimensions().is_empty()
        || data.dtype() != DType::U64
        || data.shape().as_slice() != [1]
    {
        return Err(invalid_tensor(tensor));
    }
    let values = data
        .as_slice::<u64>()
        .map_err(|_error| invalid_tensor(tensor))?;
    let [value] = values else {
        return Err(invalid_tensor(tensor));
    };
    Ok(*value)
}

fn shape_matches(shape: &TensorShape, data: &TensorData) -> bool {
    data.shape().as_slice().len() == shape.rank()
        && data
            .shape()
            .as_slice()
            .iter()
            .zip(shape.dimensions())
            .all(|(actual, expected)| u64::try_from(*actual) == Ok(*expected))
}

fn invalid_tensor(
    tensor: &OptimizerStateTensor<BurnOptimizerAllocation>,
) -> BurnDiagnosticCaptureError {
    BurnDiagnosticCaptureError::InvalidDeviceTensor {
        canonical_name: tensor.descriptor().canonical_name().to_owned(),
    }
}

pub(super) fn next_data(
    data: &mut impl Iterator<Item = TensorData>,
) -> Result<TensorData, BurnDiagnosticCaptureError> {
    data.next().ok_or(BurnDiagnosticCaptureError::StateMismatch)
}

pub(super) fn series(
    values: &[f32],
) -> Result<DiagnosticNumericSeries, BurnDiagnosticCaptureError> {
    DiagnosticNumericSeries::from_binary32(values).map_err(|error| {
        if error == kamerton_diagnostics::DiagnosticError::InvalidNumericSeries
            && values.iter().any(|value| !value.is_finite())
        {
            BurnDiagnosticCaptureError::NonFiniteDeviceTensor {
                canonical_name: "actual optimizer value".into(),
            }
        } else {
            BurnDiagnosticCaptureError::Diagnostic(error)
        }
    })
}

fn checked_increment(value: usize, increment: usize) -> Result<usize, BurnDiagnosticCaptureError> {
    value
        .checked_add(increment)
        .ok_or(BurnDiagnosticCaptureError::AllocationFailed)
}
