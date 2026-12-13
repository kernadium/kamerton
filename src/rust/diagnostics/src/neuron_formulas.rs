//! Frozen per-neuron diagnostic formulas.

use kamerton_configuration::GraphParameterRole;

use super::evaluation::{self, FormulaRequest};
use super::reductions;
use super::{
    DiagnosticError, DiagnosticNeuronSignal, DiagnosticNumericSeries, DiagnosticRawNumbers,
    DiagnosticRawValue, DiagnosticUnavailableReasonCode,
};

pub(crate) fn evaluate(
    request: &FormulaRequest<'_>,
) -> Result<super::DiagnosticMetric, DiagnosticError> {
    match request.field.field_id() {
        "diagnostics.raw.v1.per_neuron.activation_statistics" => {
            statistics(request, DiagnosticNeuronSignal::Activation)
        }
        "diagnostics.raw.v1.per_neuron.gradient_statistics" => {
            statistics(request, DiagnosticNeuronSignal::Gradient)
        }
        "diagnostics.raw.v1.per_neuron.zero_fraction" => {
            fraction(request, reductions::ZERO_ABSOLUTE)
        }
        "diagnostics.raw.v1.per_neuron.near_zero_fraction" => {
            fraction(request, reductions::NEAR_ZERO_ABSOLUTE)
        }
        "diagnostics.raw.v1.per_neuron.contribution_score" => contribution(request),
        "diagnostics.raw.v1.per_neuron.error_correlation_score" => correlation(request),
        "diagnostics.raw.v1.per_neuron.gate_open_rate" => gate_rates(request),
        _ => Err(DiagnosticError::InternalContract(
            "per-neuron formula identity",
        )),
    }
}

fn statistics(
    request: &FormulaRequest<'_>,
    signal: DiagnosticNeuronSignal,
) -> Result<super::DiagnosticMetric, DiagnosticError> {
    let Some(values) = neuron_series(request, signal)? else {
        return evaluation::no_evidence(request, reason_for(signal));
    };
    let raw_numbers = if signal == DiagnosticNeuronSignal::Activation {
        reductions::activation_statistics(request.field, &values)?
    } else {
        reductions::gradient_statistics(request.field, &values)?
    };
    evaluation::observe_engine(request, raw_numbers)
}

fn fraction(
    request: &FormulaRequest<'_>,
    strict_absolute_threshold: f64,
) -> Result<super::DiagnosticMetric, DiagnosticError> {
    let Some(values) = neuron_series(request, DiagnosticNeuronSignal::Activation)? else {
        return evaluation::no_evidence(
            request,
            DiagnosticUnavailableReasonCode::ActivationSourceUnavailable,
        );
    };
    observe_number(
        request,
        reductions::strict_absolute_fraction(&values, strict_absolute_threshold)?,
    )
}

fn contribution(request: &FormulaRequest<'_>) -> Result<super::DiagnosticMetric, DiagnosticError> {
    let Some(activation) = neuron_series(request, DiagnosticNeuronSignal::Activation)? else {
        return evaluation::no_evidence(
            request,
            DiagnosticUnavailableReasonCode::ActivationSourceUnavailable,
        );
    };
    let Some(down_projection) = down_projection(request)? else {
        return evaluation::no_evidence(
            request,
            DiagnosticUnavailableReasonCode::ParameterSourceUnavailable,
        );
    };
    let intermediate_width = request
        .configuration
        .model_configuration()
        .intermediate_width() as usize;
    let output_rows = down_projection.len() / intermediate_width;
    let neuron_index = request
        .subject_id
        .member_ordinal()
        .and_then(|value| usize::try_from(value).ok())
        .ok_or(DiagnosticError::SnapshotShapeMismatch("neuron coordinate"))?;
    let mut outgoing_square_sum = 0.0;
    for output_row in 0..output_rows {
        let value_index = output_row
            .checked_mul(intermediate_width)
            .and_then(|value| value.checked_add(neuron_index))
            .ok_or(DiagnosticError::ParameterExtentMismatch)?;
        let weight = down_projection.value(value_index)?;
        outgoing_square_sum += weight * weight;
    }
    observe_number(
        request,
        reductions::mean_absolute(&activation)? * outgoing_square_sum.sqrt(),
    )
}

fn correlation(request: &FormulaRequest<'_>) -> Result<super::DiagnosticMetric, DiagnosticError> {
    let Some(activation) = neuron_series(request, DiagnosticNeuronSignal::Activation)? else {
        return evaluation::no_evidence(
            request,
            DiagnosticUnavailableReasonCode::ActivationSourceUnavailable,
        );
    };
    let Some(per_sample_losses) = request.engine_snapshot.per_sample_losses() else {
        return evaluation::no_evidence(
            request,
            DiagnosticUnavailableReasonCode::LossSourceUnavailable,
        );
    };
    if per_sample_losses.len() != request.batch_size()? {
        return Err(DiagnosticError::SnapshotShapeMismatch("per-sample loss"));
    }
    observe_number(
        request,
        reductions::error_correlation(&activation, per_sample_losses)?,
    )
}

fn gate_rates(request: &FormulaRequest<'_>) -> Result<super::DiagnosticMetric, DiagnosticError> {
    let Some(gate) = neuron_series(request, DiagnosticNeuronSignal::GatePreactivation)? else {
        return evaluation::no_evidence(
            request,
            DiagnosticUnavailableReasonCode::GateSourceUnavailable,
        );
    };
    let (open_rate, mean_sigmoid) = reductions::gate_rates(&gate)?;
    let values = [
        DiagnosticRawValue::finite(open_rate)?,
        DiagnosticRawValue::finite(mean_sigmoid)?,
    ];
    evaluation::observe_engine(request, DiagnosticRawNumbers::new(request.field, &values)?)
}

fn neuron_series(
    request: &FormulaRequest<'_>,
    signal: DiagnosticNeuronSignal,
) -> Result<Option<DiagnosticNumericSeries>, DiagnosticError> {
    let Some(matrix) = request.engine_snapshot.neuron_signal(
        usize::try_from(request.subject_id.primary_ordinal())
            .map_err(|_| DiagnosticError::SnapshotShapeMismatch("block coordinate"))?,
        signal,
    ) else {
        return Ok(None);
    };
    let model = request.configuration.model_configuration();
    if matrix.row_count() != request.batch_size()?
        || matrix.column_count() != model.intermediate_width() as usize
    {
        return Err(DiagnosticError::SnapshotShapeMismatch("neuron signal"));
    }
    let column_index = request
        .subject_id
        .member_ordinal()
        .and_then(|value| usize::try_from(value).ok())
        .ok_or(DiagnosticError::SnapshotShapeMismatch("neuron coordinate"))?;
    reductions::column(matrix, column_index).map(Some)
}

fn down_projection<'request>(
    request: &'request FormulaRequest<'_>,
) -> Result<Option<&'request DiagnosticNumericSeries>, DiagnosticError> {
    for parameter_index in 0..request.parameter_plan.parameter_count() {
        let descriptor = request.parameter_plan.descriptor(parameter_index)?;
        if descriptor.graph_role() != GraphParameterRole::BlockDownProjectionWeight
            || descriptor.block_ordinal() != Some(request.subject_id.primary_ordinal())
        {
            continue;
        }
        let native_index = usize::try_from(parameter_index)
            .map_err(|_| DiagnosticError::ParameterExtentMismatch)?;
        let Some(values) = request.engine_snapshot.parameter(native_index) else {
            return Ok(None);
        };
        if values.len() as u64 != descriptor.shape().element_count() {
            return Err(DiagnosticError::ParameterExtentMismatch);
        }
        return Ok(Some(values));
    }
    Err(DiagnosticError::InternalContract("block down projection"))
}

fn observe_number(
    request: &FormulaRequest<'_>,
    value: f64,
) -> Result<super::DiagnosticMetric, DiagnosticError> {
    let values = [DiagnosticRawValue::finite(value)?];
    evaluation::observe_engine(request, DiagnosticRawNumbers::new(request.field, &values)?)
}

const fn reason_for(signal: DiagnosticNeuronSignal) -> DiagnosticUnavailableReasonCode {
    match signal {
        DiagnosticNeuronSignal::Activation => {
            DiagnosticUnavailableReasonCode::ActivationSourceUnavailable
        }
        DiagnosticNeuronSignal::Gradient => {
            DiagnosticUnavailableReasonCode::GradientSourceUnavailable
        }
        DiagnosticNeuronSignal::GatePreactivation => {
            DiagnosticUnavailableReasonCode::GateSourceUnavailable
        }
    }
}
