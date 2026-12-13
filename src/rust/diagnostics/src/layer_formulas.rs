//! Frozen per-layer diagnostic formulas.

use kamerton_configuration::{GraphParameterRole, ParameterKind, ParameterShapeDescriptor};

use super::evaluation::{self, FormulaRequest};
use super::update_hypothesis;
use super::{
    DiagnosticError, DiagnosticLayerSignal, DiagnosticNeuronSignal, DiagnosticNumericMatrix,
    DiagnosticRawNumbers, DiagnosticRawValue, DiagnosticUnavailableReasonCode,
};

pub(crate) fn evaluate(
    request: &FormulaRequest<'_>,
) -> Result<super::DiagnosticMetric, DiagnosticError> {
    match request.field.field_id() {
        "diagnostics.raw.v1.per_layer.activation_norm" => {
            signal_norm(request, DiagnosticLayerSignal::Activation)
        }
        "diagnostics.raw.v1.per_layer.gradient_norm" => {
            signal_norm(request, DiagnosticLayerSignal::ActivationGradient)
        }
        "diagnostics.raw.v1.per_layer.weight_norm" => parameter_norm(request),
        "diagnostics.raw.v1.per_layer.update_norm" => update_norm(request),
        "diagnostics.raw.v1.per_layer.dead_neuron_count" => {
            neuron_count(request, NeuronCountKind::Dead)
        }
        "diagnostics.raw.v1.per_layer.high_error_neuron_count" => {
            neuron_count(request, NeuronCountKind::HighError)
        }
        "diagnostics.raw.v1.per_layer.saturation_count" => {
            neuron_count(request, NeuronCountKind::Saturated)
        }
        _ => Err(DiagnosticError::InternalContract(
            "per-layer formula identity",
        )),
    }
}

fn signal_norm(
    request: &FormulaRequest<'_>,
    signal: DiagnosticLayerSignal,
) -> Result<super::DiagnosticMetric, DiagnosticError> {
    let layer_ordinal = native_layer_ordinal(request)?;
    let Some(matrix) = request.engine_snapshot.layer_signal(layer_ordinal, signal) else {
        let reason = if signal == DiagnosticLayerSignal::Activation {
            DiagnosticUnavailableReasonCode::ActivationSourceUnavailable
        } else {
            DiagnosticUnavailableReasonCode::GradientSourceUnavailable
        };
        return evaluation::no_evidence(request, reason);
    };
    require_layer_signal_shape(request, signal, matrix)?;
    observe_number(
        request,
        super::reductions::root_mean_square(matrix.values())?,
        false,
    )
}

#[derive(Clone, Copy)]
enum LayerParameterScope {
    MatrixWeightsOnly,
    MatrixWeightsAndScales,
}

impl LayerParameterScope {
    const fn includes_block_scale(self) -> bool {
        matches!(self, Self::MatrixWeightsAndScales)
    }

    const fn missing_contract_label(self) -> &'static str {
        match self {
            Self::MatrixWeightsOnly => "layer graph weights",
            Self::MatrixWeightsAndScales => "layer graph parameters",
        }
    }
}

fn layer_parameters(
    request: &FormulaRequest<'_>,
    scope: LayerParameterScope,
) -> Result<Vec<(usize, ParameterShapeDescriptor)>, DiagnosticError> {
    let layer_ordinal = request.subject_id.primary_ordinal();
    let block_count = request.configuration.model_configuration().block_count() as u64;
    let mut parameters = Vec::new();
    for parameter_ordinal in 0..request.parameter_plan.parameter_count() {
        let descriptor = request.parameter_plan.descriptor(parameter_ordinal)?;
        if !belongs_to_layer(&descriptor, layer_ordinal, scope, block_count) {
            continue;
        }
        let parameter_index = usize::try_from(parameter_ordinal)
            .map_err(|_| DiagnosticError::ParameterExtentMismatch)?;
        parameters.push((parameter_index, descriptor));
    }
    if parameters.is_empty() {
        return Err(DiagnosticError::InternalContract(
            scope.missing_contract_label(),
        ));
    }
    Ok(parameters)
}

fn parameter_norm(
    request: &FormulaRequest<'_>,
) -> Result<super::DiagnosticMetric, DiagnosticError> {
    let mut square_sum = 0.0;
    for (parameter_index, descriptor) in
        layer_parameters(request, LayerParameterScope::MatrixWeightsOnly)?
    {
        let Some(values) = request.engine_snapshot.parameter(parameter_index) else {
            return evaluation::no_evidence(
                request,
                DiagnosticUnavailableReasonCode::ParameterSourceUnavailable,
            );
        };
        require_extent(&descriptor, values.len())?;
        square_sum += super::reductions::sum_of_squares(values, 0, values.len())?;
    }
    observe_number(request, square_sum.sqrt(), false)
}

fn update_norm(request: &FormulaRequest<'_>) -> Result<super::DiagnosticMetric, DiagnosticError> {
    let mut square_sum = 0.0;
    for (parameter_index, _descriptor) in
        layer_parameters(request, LayerParameterScope::MatrixWeightsAndScales)?
    {
        let Some(hypothesis) = update_hypothesis::create(request, parameter_index)? else {
            return evaluation::no_evidence(
                request,
                DiagnosticUnavailableReasonCode::UpdateSourceUnavailable,
            );
        };
        square_sum +=
            super::reductions::sum_of_squares(&hypothesis.updates, 0, hypothesis.updates.len())?;
    }
    observe_number(request, square_sum.sqrt(), true)
}

fn require_layer_signal_shape(
    request: &FormulaRequest<'_>,
    signal: DiagnosticLayerSignal,
    matrix: &DiagnosticNumericMatrix,
) -> Result<(), DiagnosticError> {
    let model = request.configuration.model_configuration();
    let layer_ordinal = request.subject_id.primary_ordinal();
    let block_count = model.block_count() as u64;
    let expected_columns =
        if signal == DiagnosticLayerSignal::ActivationGradient && layer_ordinal == block_count {
            model.output_width() as usize
        } else {
            model.model_width() as usize
        };
    if layer_ordinal > block_count
        || matrix.row_count() != request.batch_size()?
        || matrix.column_count() != expected_columns
    {
        return Err(DiagnosticError::SnapshotShapeMismatch("layer signal"));
    }
    Ok(())
}

fn belongs_to_layer(
    descriptor: &ParameterShapeDescriptor,
    layer_ordinal: u64,
    scope: LayerParameterScope,
    block_count: u64,
) -> bool {
    if layer_ordinal < block_count {
        return descriptor.block_ordinal() == Some(layer_ordinal)
            && (descriptor.kind() == ParameterKind::MatrixWeight
                || scope.includes_block_scale()
                    && descriptor.graph_role() == GraphParameterRole::BlockNormalizationScale);
    }
    layer_ordinal == block_count
        && matches!(
            descriptor.graph_role(),
            GraphParameterRole::FinalNormalizationScale
                | GraphParameterRole::OutputProjectionWeight
        )
}

#[derive(Clone, Copy)]
enum NeuronCountKind {
    Dead,
    HighError,
    Saturated,
}

fn neuron_count(
    request: &FormulaRequest<'_>,
    count_kind: NeuronCountKind,
) -> Result<super::DiagnosticMetric, DiagnosticError> {
    let layer_ordinal = request.subject_id.primary_ordinal();
    let block_count = request.configuration.model_configuration().block_count() as u64;
    if layer_ordinal == block_count {
        return observe_count(request, 0);
    }
    if layer_ordinal >= block_count {
        return Err(DiagnosticError::SnapshotShapeMismatch("layer coordinate"));
    }
    match count_kind {
        NeuronCountKind::Dead => count_dead(request, native_layer_ordinal(request)?),
        NeuronCountKind::HighError => count_high_error(request, native_layer_ordinal(request)?),
        NeuronCountKind::Saturated => count_saturated(request, native_layer_ordinal(request)?),
    }
}

fn count_dead(
    request: &FormulaRequest<'_>,
    block_number: usize,
) -> Result<super::DiagnosticMetric, DiagnosticError> {
    let Some(activation) =
        neuron_matrix(request, block_number, DiagnosticNeuronSignal::Activation)?
    else {
        return evaluation::no_evidence(
            request,
            DiagnosticUnavailableReasonCode::ActivationSourceUnavailable,
        );
    };
    let mut count = 0_u64;
    for neuron_index in 0..activation.column_count() {
        let values = super::reductions::column(activation, neuron_index)?;
        let fraction =
            super::reductions::strict_absolute_fraction(&values, super::reductions::ZERO_ABSOLUTE)?;
        count += u64::from(fraction > super::reductions::DEAD_ZERO_FRACTION);
    }
    observe_count(request, count)
}

fn count_high_error(
    request: &FormulaRequest<'_>,
    block_number: usize,
) -> Result<super::DiagnosticMetric, DiagnosticError> {
    let Some(activation) =
        neuron_matrix(request, block_number, DiagnosticNeuronSignal::Activation)?
    else {
        return evaluation::no_evidence(
            request,
            DiagnosticUnavailableReasonCode::ActivationSourceUnavailable,
        );
    };
    let Some(losses) = request.engine_snapshot.per_sample_losses() else {
        return evaluation::no_evidence(
            request,
            DiagnosticUnavailableReasonCode::LossSourceUnavailable,
        );
    };
    if losses.len() != request.batch_size()? {
        return Err(DiagnosticError::SnapshotShapeMismatch("per-sample loss"));
    }
    let mut count = 0_u64;
    for neuron_index in 0..activation.column_count() {
        let values = super::reductions::column(activation, neuron_index)?;
        let correlation = super::reductions::error_correlation(&values, losses)?;
        count += u64::from(correlation > super::reductions::HIGH_ERROR_CORRELATION);
    }
    observe_count(request, count)
}

fn count_saturated(
    request: &FormulaRequest<'_>,
    block_number: usize,
) -> Result<super::DiagnosticMetric, DiagnosticError> {
    let Some(gate) = neuron_matrix(
        request,
        block_number,
        DiagnosticNeuronSignal::GatePreactivation,
    )?
    else {
        return evaluation::no_evidence(
            request,
            DiagnosticUnavailableReasonCode::GateSourceUnavailable,
        );
    };
    let mut count = 0_u64;
    for neuron_index in 0..gate.column_count() {
        let values = super::reductions::column(gate, neuron_index)?;
        let (_, mean_sigmoid) = super::reductions::gate_rates(&values)?;
        count += u64::from(mean_sigmoid > super::reductions::SATURATED_OPEN_MEAN);
        count += u64::from(mean_sigmoid < super::reductions::SATURATED_CLOSED_MEAN);
    }
    observe_count(request, count)
}

fn neuron_matrix<'snapshot>(
    request: &'snapshot FormulaRequest<'_>,
    block_number: usize,
    signal: DiagnosticNeuronSignal,
) -> Result<Option<&'snapshot DiagnosticNumericMatrix>, DiagnosticError> {
    let Some(matrix) = request.engine_snapshot.neuron_signal(block_number, signal) else {
        return Ok(None);
    };
    let model = request.configuration.model_configuration();
    if matrix.row_count() != request.batch_size()?
        || matrix.column_count() != model.intermediate_width() as usize
    {
        return Err(DiagnosticError::SnapshotShapeMismatch("neuron signal"));
    }
    Ok(Some(matrix))
}

fn observe_number(
    request: &FormulaRequest<'_>,
    value: f64,
    combined: bool,
) -> Result<super::DiagnosticMetric, DiagnosticError> {
    let values = [DiagnosticRawValue::finite(value)?];
    let numbers = DiagnosticRawNumbers::new(request.field, &values)?;
    if combined {
        evaluation::observe_combined(request, numbers)
    } else {
        evaluation::observe_engine(request, numbers)
    }
}

fn observe_count(
    request: &FormulaRequest<'_>,
    value: u64,
) -> Result<super::DiagnosticMetric, DiagnosticError> {
    let values = [DiagnosticRawValue::unsigned(value)];
    evaluation::observe_engine(request, DiagnosticRawNumbers::new(request.field, &values)?)
}

fn require_extent(
    descriptor: &ParameterShapeDescriptor,
    observed_count: usize,
) -> Result<(), DiagnosticError> {
    if observed_count as u64 != descriptor.shape().element_count() {
        return Err(DiagnosticError::ParameterExtentMismatch);
    }
    Ok(())
}

fn native_layer_ordinal(request: &FormulaRequest<'_>) -> Result<usize, DiagnosticError> {
    usize::try_from(request.subject_id.primary_ordinal())
        .map_err(|_| DiagnosticError::SnapshotShapeMismatch("layer coordinate"))
}
