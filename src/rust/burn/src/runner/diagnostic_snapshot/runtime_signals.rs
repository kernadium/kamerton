//! Read-only materialization of actual opt-in forward stores; no replay or invented VJP values.

use burn::tensor::{DType, Tensor, TensorData, Transaction, bf16};
use kamerton_diagnostics::DiagnosticNumericMatrix;

use super::BurnDiagnosticCaptureError;
use crate::engine::diagnostic_tape::DiagnosticTape;

pub(super) struct BlockSignals {
    pub(super) activation: DiagnosticNumericMatrix,
    pub(super) gate_preactivation: DiagnosticNumericMatrix,
    pub(super) residual_output: DiagnosticNumericMatrix,
}

pub(super) struct RuntimeSignals {
    pub(super) batch_identity: String,
    pub(super) blocks: Box<[BlockSignals]>,
    pub(super) final_activation: DiagnosticNumericMatrix,
}

pub(super) fn capture(
    tape: &DiagnosticTape,
    batch_identity: &str,
) -> Result<RuntimeSignals, BurnDiagnosticCaptureError> {
    let mut transaction = Transaction::default();
    for block in &tape.blocks {
        transaction = transaction
            .register(block.activation.clone().without_autodiff())
            .register(block.gate_preactivation.clone().without_autodiff())
            .register(block.residual_output.clone().without_autodiff());
    }
    let mut values = transaction
        .register(tape.final_activation.clone().without_autodiff())
        .try_execute()
        .map_err(|error| BurnDiagnosticCaptureError::Runtime {
            detail: format!("{error:?}"),
        })?
        .into_iter();
    let mut blocks = Vec::new();
    blocks
        .try_reserve_exact(tape.blocks.len())
        .map_err(|_| BurnDiagnosticCaptureError::AllocationFailed)?;
    for block in &tape.blocks {
        blocks.push(BlockSignals {
            activation: matrix(&block.activation, next(&mut values)?)?,
            gate_preactivation: matrix(&block.gate_preactivation, next(&mut values)?)?,
            residual_output: matrix(&block.residual_output, next(&mut values)?)?,
        });
    }
    let final_activation = matrix(&tape.final_activation, next(&mut values)?)?;
    if values.next().is_some() {
        return Err(BurnDiagnosticCaptureError::StateMismatch);
    }
    let mut identity = String::new();
    identity
        .try_reserve_exact(batch_identity.len())
        .map_err(|_| BurnDiagnosticCaptureError::AllocationFailed)?;
    identity.push_str(batch_identity);
    Ok(RuntimeSignals {
        batch_identity: identity,
        blocks: blocks.into_boxed_slice(),
        final_activation,
    })
}

fn next(
    values: &mut impl Iterator<Item = TensorData>,
) -> Result<TensorData, BurnDiagnosticCaptureError> {
    values
        .next()
        .ok_or(BurnDiagnosticCaptureError::StateMismatch)
}

fn matrix(
    tensor: &Tensor<2>,
    data: TensorData,
) -> Result<DiagnosticNumericMatrix, BurnDiagnosticCaptureError> {
    let [rows, columns] = tensor.dims();
    if data.dtype() != tensor.dtype() || data.shape().as_slice() != [rows, columns] {
        return Err(BurnDiagnosticCaptureError::StateMismatch);
    }
    let count = rows
        .checked_mul(columns)
        .ok_or(BurnDiagnosticCaptureError::StateMismatch)?;
    let mut numbers = Vec::new();
    numbers
        .try_reserve_exact(count)
        .map_err(|_| BurnDiagnosticCaptureError::AllocationFailed)?;
    match data.dtype() {
        DType::BF16 => numbers.extend(
            data.as_slice::<bf16>()
                .map_err(|_| BurnDiagnosticCaptureError::StateMismatch)?
                .iter()
                .map(|value| f64::from(value.to_f32())),
        ),
        DType::F32 => numbers.extend(
            data.as_slice::<f32>()
                .map_err(|_| BurnDiagnosticCaptureError::StateMismatch)?
                .iter()
                .map(|value| f64::from(*value)),
        ),
        _ => return Err(BurnDiagnosticCaptureError::StateMismatch),
    }
    DiagnosticNumericMatrix::new(rows, columns, &numbers).map_err(|error| {
        BurnDiagnosticCaptureError::numeric_refusal(error, &numbers, "actual runtime store")
    })
}

#[cfg(test)]
mod when_runtime_stores_are_captured_tests;
