//! Frozen per-parameter-storage-block diagnostic formulas.

use super::evaluation::{self, FormulaRequest};
use super::registry;
use super::update_hypothesis;
use super::{
    DiagnosticError, DiagnosticNumericSeries, DiagnosticRawNumbers, DiagnosticRawValue,
    DiagnosticUnavailableReasonCode,
};

pub(crate) fn evaluate(
    request: &FormulaRequest<'_>,
) -> Result<super::DiagnosticMetric, DiagnosticError> {
    match request.field.field_id() {
        "diagnostics.raw.v1.per_weight_block.absolute_mean" => absolute_mean(request),
        "diagnostics.raw.v1.per_weight_block.absolute_max" => absolute_maximum(request),
        "diagnostics.raw.v1.per_weight_block.update_to_weight_ratio" => {
            update_to_weight_ratio(request)
        }
        "diagnostics.raw.v1.per_weight_block.moment_norms" => moment_norms(request),
        "diagnostics.raw.v1.per_weight_block.quantization_error" => quantization_error(request),
        _ => Err(DiagnosticError::InternalContract(
            "per-weight-block formula identity",
        )),
    }
}

fn absolute_mean(request: &FormulaRequest<'_>) -> Result<super::DiagnosticMetric, DiagnosticError> {
    let Some(block) = parameter_block(request)? else {
        return evaluation::no_evidence(request, missing_block_reason(request));
    };
    let values = [
        DiagnosticRawValue::finite(super::reductions::absolute_mean(
            block.parameter,
            block.start,
            block.count,
        )?)?,
        DiagnosticRawValue::finite(super::reductions::absolute_mean(
            block.gradient,
            block.start,
            block.count,
        )?)?,
    ];
    evaluation::observe_engine(request, DiagnosticRawNumbers::new(request.field, &values)?)
}

fn absolute_maximum(
    request: &FormulaRequest<'_>,
) -> Result<super::DiagnosticMetric, DiagnosticError> {
    let Some(block) = parameter_block(request)? else {
        return evaluation::no_evidence(request, missing_block_reason(request));
    };
    let values = [
        DiagnosticRawValue::finite(super::reductions::absolute_maximum(
            block.parameter,
            block.start,
            block.count,
        )?)?,
        DiagnosticRawValue::finite(super::reductions::absolute_maximum(
            block.gradient,
            block.start,
            block.count,
        )?)?,
    ];
    evaluation::observe_engine(request, DiagnosticRawNumbers::new(request.field, &values)?)
}

fn update_to_weight_ratio(
    request: &FormulaRequest<'_>,
) -> Result<super::DiagnosticMetric, DiagnosticError> {
    let parameter_index = parameter_index(request)?;
    let Some(parameter) = request.engine_snapshot.parameter(parameter_index) else {
        return evaluation::no_evidence(
            request,
            DiagnosticUnavailableReasonCode::ParameterSourceUnavailable,
        );
    };
    update_hypothesis::require_parameter_extent(request, parameter_index, parameter)?;
    let Some(hypothesis) = update_hypothesis::create(request, parameter_index)? else {
        return evaluation::no_evidence(
            request,
            DiagnosticUnavailableReasonCode::UpdateSourceUnavailable,
        );
    };
    let (start, count) = block_range(request)?;
    let weight_absolute_mean = super::reductions::absolute_mean(parameter, start, count)?;
    let update_absolute_mean = super::reductions::absolute_mean(&hypothesis.updates, start, count)?;
    let ratio =
        update_absolute_mean / (weight_absolute_mean + super::reductions::WEIGHT_RATIO_EPSILON);
    let values = [
        DiagnosticRawValue::finite(update_absolute_mean)?,
        DiagnosticRawValue::finite(ratio)?,
    ];
    evaluation::observe_combined(request, DiagnosticRawNumbers::new(request.field, &values)?)
}

fn moment_norms(request: &FormulaRequest<'_>) -> Result<super::DiagnosticMetric, DiagnosticError> {
    let parameter_index = parameter_index(request)?;
    let Some(state) = update_hypothesis::optimizer_state(request, parameter_index)? else {
        return evaluation::no_evidence(
            request,
            DiagnosticUnavailableReasonCode::OptimizerMomentSourceUnavailable,
        );
    };
    let (start, count) = block_range(request)?;
    let values = [
        DiagnosticRawValue::finite(super::reductions::l2_norm(
            state.first_moment(),
            start,
            count,
        )?)?,
        DiagnosticRawValue::finite(super::reductions::l2_norm(
            state.second_moment(),
            start,
            count,
        )?)?,
    ];
    evaluation::observe_optimizer(request, DiagnosticRawNumbers::new(request.field, &values)?)
}

fn quantization_error(
    request: &FormulaRequest<'_>,
) -> Result<super::DiagnosticMetric, DiagnosticError> {
    let parameter_index = parameter_index(request)?;
    let Some(state) = update_hypothesis::optimizer_state(request, parameter_index)? else {
        return quantization_unavailable(request);
    };
    let Some(optimizer_snapshot) = request.optimizer_snapshot else {
        return quantization_unavailable(request);
    };
    let Some(codebook) = optimizer_snapshot.first_moment_codebook() else {
        return quantization_unavailable(request);
    };
    if !state.uses_blockwise_q8() {
        return quantization_unavailable(request);
    }
    if codebook.len() != 256 {
        return Err(DiagnosticError::InvalidQ8Codebook);
    }
    let Some(hypothesis) = update_hypothesis::create(request, parameter_index)? else {
        return quantization_unavailable(request);
    };
    let (start, count) = block_range(request)?;
    let error =
        normalized_round_trip_error(&hypothesis.next_first_moments, start, count, codebook)?;
    let values = [DiagnosticRawValue::finite(error)?];
    evaluation::observe_combined(request, DiagnosticRawNumbers::new(request.field, &values)?)
}

fn normalized_round_trip_error(
    next_first_moments: &DiagnosticNumericSeries,
    start: usize,
    count: usize,
    codebook: &DiagnosticNumericSeries,
) -> Result<f64, DiagnosticError> {
    let mut logical_block = Vec::new();
    logical_block
        .try_reserve_exact(count)
        .map_err(|_| DiagnosticError::AllocationFailed)?;
    let mut scale = 0.0_f32;
    for block_offset in 0..count {
        let value = next_first_moments.value(start + block_offset)? as f32;
        if !value.is_finite() {
            return Err(DiagnosticError::InvalidOptimizerParameterSnapshot);
        }
        logical_block.push(value);
        scale = scale.max(value.abs());
    }
    if scale == 0.0 {
        return Ok(0.0);
    }
    let mut absolute_error_sum = 0.0;
    for value in logical_block {
        let normalized = value / scale;
        let nearest_code = nearest_code(normalized, codebook)?;
        let round_trip = scale * codebook.value(nearest_code)? as f32;
        absolute_error_sum += f64::from(round_trip - value).abs();
    }
    Ok(absolute_error_sum
        / count as f64
        / (f64::from(scale) + super::reductions::WEIGHT_RATIO_EPSILON))
}

fn nearest_code(
    normalized: f32,
    codebook: &DiagnosticNumericSeries,
) -> Result<usize, DiagnosticError> {
    let mut nearest_code = 0;
    let mut nearest_distance = (codebook.value(0)? - f64::from(normalized)).abs();
    for code in 1..codebook.len() {
        let distance = (codebook.value(code)? - f64::from(normalized)).abs();
        if distance < nearest_distance {
            nearest_code = code;
            nearest_distance = distance;
        }
    }
    Ok(nearest_code)
}

struct ParameterBlock<'snapshot> {
    parameter: &'snapshot DiagnosticNumericSeries,
    gradient: &'snapshot DiagnosticNumericSeries,
    start: usize,
    count: usize,
}

fn parameter_block<'snapshot>(
    request: &'snapshot FormulaRequest<'_>,
) -> Result<Option<ParameterBlock<'snapshot>>, DiagnosticError> {
    let parameter_index = parameter_index(request)?;
    let (start, count) = block_range(request)?;
    let Some(parameter) = request.engine_snapshot.parameter(parameter_index) else {
        return Ok(None);
    };
    update_hypothesis::require_parameter_extent(request, parameter_index, parameter)?;
    let Some(gradient) = request.engine_snapshot.parameter_gradient(parameter_index) else {
        return Ok(None);
    };
    update_hypothesis::require_parameter_extent(request, parameter_index, gradient)?;
    Ok(Some(ParameterBlock {
        parameter,
        gradient,
        start,
        count,
    }))
}

fn missing_block_reason(request: &FormulaRequest<'_>) -> DiagnosticUnavailableReasonCode {
    let parameter_index = request.subject_id.primary_ordinal() as usize;
    if request.engine_snapshot.parameter(parameter_index).is_none() {
        DiagnosticUnavailableReasonCode::ParameterSourceUnavailable
    } else {
        DiagnosticUnavailableReasonCode::GradientSourceUnavailable
    }
}

fn block_range(request: &FormulaRequest<'_>) -> Result<(usize, usize), DiagnosticError> {
    let descriptor = request
        .parameter_plan
        .descriptor(request.subject_id.primary_ordinal())?;
    registry::weight_block_range(
        &descriptor,
        request
            .subject_id
            .member_ordinal()
            .ok_or(DiagnosticError::ParameterExtentMismatch)?,
    )
}

fn parameter_index(request: &FormulaRequest<'_>) -> Result<usize, DiagnosticError> {
    usize::try_from(request.subject_id.primary_ordinal())
        .map_err(|_| DiagnosticError::ParameterExtentMismatch)
}

fn quantization_unavailable(
    request: &FormulaRequest<'_>,
) -> Result<super::DiagnosticMetric, DiagnosticError> {
    evaluation::no_evidence(
        request,
        DiagnosticUnavailableReasonCode::QuantizationSourceUnavailable,
    )
}
