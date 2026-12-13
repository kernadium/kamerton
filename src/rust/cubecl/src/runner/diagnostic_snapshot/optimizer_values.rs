//! Backend-free rust_cubecl projection of optimizer snapshot values; one implementation for both readers.

use super::CubeClDiagnosticCaptureError;
use crate::optimizer::CohortLayout;
use kamerton_configuration::ParameterShapeDescriptor;
use kamerton_diagnostics::DiagnosticNumericSeries;
use kamerton_dtypes::{
    BlockwiseQ8MomentKind, BlockwiseQ8ValuesDecodeError, decode_blockwise_q8_moment_values,
};
use kamerton_host_optimizer::authenticated_q8_codebook;

pub(crate) fn decode_q8(
    kind: BlockwiseQ8MomentKind,
    codes: &[u8],
    scales: &[f32],
) -> Result<Vec<f32>, CubeClDiagnosticCaptureError> {
    let codebook = authenticated_q8_codebook(kind)
        .map_err(|_| CubeClDiagnosticCaptureError::RuntimeEvidenceMismatch)?;
    decode_blockwise_q8_moment_values(kind, codebook, codes, scales).map_err(|error| match error {
        BlockwiseQ8ValuesDecodeError::ScaleCountMismatch
        | BlockwiseQ8ValuesDecodeError::IndexOverflow => {
            CubeClDiagnosticCaptureError::RuntimeEvidenceMismatch
        }
        BlockwiseQ8ValuesDecodeError::AllocationFailed => {
            CubeClDiagnosticCaptureError::AllocationFailed
        }
        BlockwiseQ8ValuesDecodeError::Codec(codec) => CubeClDiagnosticCaptureError::from(codec),
    })
}

pub(crate) fn parameter_products(
    layout: CohortLayout,
    descriptor: &ParameterShapeDescriptor,
    first_products: &[f32],
    second_products: &[f32],
) -> Result<(DiagnosticNumericSeries, DiagnosticNumericSeries), CubeClDiagnosticCaptureError> {
    let count = usize::try_from(descriptor.shape().element_count())
        .map_err(|_| CubeClDiagnosticCaptureError::RuntimeEvidenceMismatch)?;
    let mut first = Vec::new();
    let mut second = Vec::new();
    first
        .try_reserve_exact(count)
        .map_err(|_| CubeClDiagnosticCaptureError::AllocationFailed)?;
    second
        .try_reserve_exact(count)
        .map_err(|_| CubeClDiagnosticCaptureError::AllocationFailed)?;
    for index in 0..count {
        let cohort = usize::try_from(layout.cohort_ordinal(descriptor, index as u64)?)
            .map_err(|_| CubeClDiagnosticCaptureError::RuntimeEvidenceMismatch)?;
        first.push(f64::from(
            *first_products
                .get(cohort)
                .ok_or(CubeClDiagnosticCaptureError::RuntimeEvidenceMismatch)?,
        ));
        second.push(f64::from(
            *second_products
                .get(cohort)
                .ok_or(CubeClDiagnosticCaptureError::RuntimeEvidenceMismatch)?,
        ));
    }
    Ok((
        DiagnosticNumericSeries::new(&first)?,
        DiagnosticNumericSeries::new(&second)?,
    ))
}

pub(crate) fn series(
    values: &[f32],
) -> Result<DiagnosticNumericSeries, CubeClDiagnosticCaptureError> {
    Ok(DiagnosticNumericSeries::from_binary32(values)?)
}

pub(crate) fn capture_first_codebook()
-> Result<DiagnosticNumericSeries, CubeClDiagnosticCaptureError> {
    let codebook = authenticated_q8_codebook(BlockwiseQ8MomentKind::First)
        .map_err(|_| CubeClDiagnosticCaptureError::RuntimeEvidenceMismatch)?;
    series(codebook)
}
