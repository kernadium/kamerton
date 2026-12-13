//! Frozen diagnostic field and configuration-derived subject registries.

use kamerton_configuration::{
    ModelConfiguration, ParameterKind, ParameterShapeDescriptor, ParameterShapePlan,
};

use super::{
    DiagnosticComponentDefinition, DiagnosticError, DiagnosticFieldDefinition, DiagnosticLevel,
    DiagnosticNumericKind, DiagnosticProvenanceClass, DiagnosticSubjectId,
};

/// Exact closed raw-field registry identity.
pub const DIAGNOSTIC_FIELD_CONTRACT_ID: &str = "kamerton:diagnostics-raw-fields:1.0";

pub(crate) const MAXIMUM_SUBJECT_COUNT: u64 = 1_000_000;
pub(crate) const WEIGHT_BLOCK_ELEMENT_COUNT: u64 = 256;

const fn finite(identity: &'static str) -> DiagnosticComponentDefinition {
    DiagnosticComponentDefinition::new(identity, DiagnosticNumericKind::FiniteNumber)
}

const fn count(identity: &'static str) -> DiagnosticComponentDefinition {
    DiagnosticComponentDefinition::new(identity, DiagnosticNumericKind::UnsignedCount)
}

const ACTIVATION_STATISTICS: &[DiagnosticComponentDefinition] = &[
    finite("activation_mean"),
    finite("activation_std"),
    finite("activation_min"),
    finite("activation_max"),
];
const GRADIENT_STATISTICS: &[DiagnosticComponentDefinition] = &[
    finite("gradient_mean"),
    finite("gradient_std"),
    finite("gradient_norm"),
];
const ZERO_FRACTION: &[DiagnosticComponentDefinition] = &[finite("zero_fraction")];
const NEAR_ZERO_FRACTION: &[DiagnosticComponentDefinition] = &[finite("near_zero_fraction")];
const CONTRIBUTION_SCORE: &[DiagnosticComponentDefinition] = &[finite("contribution_score")];
const ERROR_CORRELATION_SCORE: &[DiagnosticComponentDefinition] =
    &[finite("error_correlation_score")];
const GATE_OPEN_RATE: &[DiagnosticComponentDefinition] =
    &[finite("gate_open_rate"), finite("mean_sigmoid_gate")];
const ABSOLUTE_MEAN: &[DiagnosticComponentDefinition] =
    &[finite("weight_abs_mean"), finite("gradient_abs_mean")];
const ABSOLUTE_MAX: &[DiagnosticComponentDefinition] =
    &[finite("weight_abs_max"), finite("gradient_abs_max")];
const UPDATE_TO_WEIGHT_RATIO: &[DiagnosticComponentDefinition] =
    &[finite("update_abs_mean"), finite("update_to_weight_ratio")];
const MOMENT_NORMS: &[DiagnosticComponentDefinition] =
    &[finite("adamw_m_norm"), finite("adamw_v_norm")];
const QUANTIZATION_ERROR: &[DiagnosticComponentDefinition] =
    &[finite("normalized_mean_round_trip_error")];
const ACTIVATION_NORM: &[DiagnosticComponentDefinition] = &[finite("activation_norm")];
const GRADIENT_NORM: &[DiagnosticComponentDefinition] = &[finite("gradient_norm")];
const WEIGHT_NORM: &[DiagnosticComponentDefinition] = &[finite("weight_norm")];
const UPDATE_NORM: &[DiagnosticComponentDefinition] = &[finite("update_norm")];
const DEAD_NEURON_COUNT: &[DiagnosticComponentDefinition] = &[count("dead_neuron_count")];
const HIGH_ERROR_NEURON_COUNT: &[DiagnosticComponentDefinition] =
    &[count("high_error_neuron_count")];
const SATURATION_COUNT: &[DiagnosticComponentDefinition] = &[count("saturation_count")];

macro_rules! field {
    ($suffix:literal, $level:expr, $provenance:expr, $components:expr) => {
        DiagnosticFieldDefinition::new(
            concat!("diagnostics.raw.v1.", $suffix),
            $level,
            concat!("diagnostics.formula.v1.", $suffix),
            $provenance,
            $components,
        )
    };
}

const FIELDS: &[DiagnosticFieldDefinition] = &[
    field!(
        "per_neuron.activation_statistics",
        DiagnosticLevel::PerNeuron,
        DiagnosticProvenanceClass::EngineSnapshot,
        ACTIVATION_STATISTICS
    ),
    field!(
        "per_neuron.gradient_statistics",
        DiagnosticLevel::PerNeuron,
        DiagnosticProvenanceClass::EngineSnapshot,
        GRADIENT_STATISTICS
    ),
    field!(
        "per_neuron.zero_fraction",
        DiagnosticLevel::PerNeuron,
        DiagnosticProvenanceClass::EngineSnapshot,
        ZERO_FRACTION
    ),
    field!(
        "per_neuron.near_zero_fraction",
        DiagnosticLevel::PerNeuron,
        DiagnosticProvenanceClass::EngineSnapshot,
        NEAR_ZERO_FRACTION
    ),
    field!(
        "per_neuron.contribution_score",
        DiagnosticLevel::PerNeuron,
        DiagnosticProvenanceClass::EngineSnapshot,
        CONTRIBUTION_SCORE
    ),
    field!(
        "per_neuron.error_correlation_score",
        DiagnosticLevel::PerNeuron,
        DiagnosticProvenanceClass::EngineSnapshot,
        ERROR_CORRELATION_SCORE
    ),
    field!(
        "per_neuron.gate_open_rate",
        DiagnosticLevel::PerNeuron,
        DiagnosticProvenanceClass::EngineSnapshot,
        GATE_OPEN_RATE
    ),
    field!(
        "per_weight_block.absolute_mean",
        DiagnosticLevel::PerWeightBlock,
        DiagnosticProvenanceClass::EngineSnapshot,
        ABSOLUTE_MEAN
    ),
    field!(
        "per_weight_block.absolute_max",
        DiagnosticLevel::PerWeightBlock,
        DiagnosticProvenanceClass::EngineSnapshot,
        ABSOLUTE_MAX
    ),
    field!(
        "per_weight_block.update_to_weight_ratio",
        DiagnosticLevel::PerWeightBlock,
        DiagnosticProvenanceClass::EngineAndOptimizerSnapshots,
        UPDATE_TO_WEIGHT_RATIO
    ),
    field!(
        "per_weight_block.moment_norms",
        DiagnosticLevel::PerWeightBlock,
        DiagnosticProvenanceClass::OptimizerSnapshot,
        MOMENT_NORMS
    ),
    field!(
        "per_weight_block.quantization_error",
        DiagnosticLevel::PerWeightBlock,
        DiagnosticProvenanceClass::EngineAndOptimizerSnapshots,
        QUANTIZATION_ERROR
    ),
    field!(
        "per_layer.activation_norm",
        DiagnosticLevel::PerLayer,
        DiagnosticProvenanceClass::EngineSnapshot,
        ACTIVATION_NORM
    ),
    field!(
        "per_layer.gradient_norm",
        DiagnosticLevel::PerLayer,
        DiagnosticProvenanceClass::EngineSnapshot,
        GRADIENT_NORM
    ),
    field!(
        "per_layer.weight_norm",
        DiagnosticLevel::PerLayer,
        DiagnosticProvenanceClass::EngineSnapshot,
        WEIGHT_NORM
    ),
    field!(
        "per_layer.update_norm",
        DiagnosticLevel::PerLayer,
        DiagnosticProvenanceClass::EngineAndOptimizerSnapshots,
        UPDATE_NORM
    ),
    field!(
        "per_layer.dead_neuron_count",
        DiagnosticLevel::PerLayer,
        DiagnosticProvenanceClass::EngineSnapshot,
        DEAD_NEURON_COUNT
    ),
    field!(
        "per_layer.high_error_neuron_count",
        DiagnosticLevel::PerLayer,
        DiagnosticProvenanceClass::EngineSnapshot,
        HIGH_ERROR_NEURON_COUNT
    ),
    field!(
        "per_layer.saturation_count",
        DiagnosticLevel::PerLayer,
        DiagnosticProvenanceClass::EngineSnapshot,
        SATURATION_COUNT
    ),
];

/// Returns the immutable closed raw-field registry in evaluation order.
#[must_use]
pub const fn diagnostic_fields() -> &'static [DiagnosticFieldDefinition] {
    FIELDS
}

pub(crate) fn subjects(
    model: &ModelConfiguration,
    parameter_plan: &ParameterShapePlan,
) -> Result<Vec<DiagnosticSubjectId>, DiagnosticError> {
    let expected = subject_count(model, parameter_plan)?;
    let mut result = Vec::new();
    result
        .try_reserve_exact(expected)
        .map_err(|_| DiagnosticError::AllocationFailed)?;
    add_neurons(model, &mut result)?;
    add_weight_blocks(parameter_plan, &mut result)?;
    add_layers(model, &mut result)?;
    Ok(result)
}

pub(crate) fn weight_block_range(
    descriptor: &ParameterShapeDescriptor,
    block_ordinal: u64,
) -> Result<(usize, usize), DiagnosticError> {
    let element_count = usize::try_from(descriptor.shape().element_count())
        .map_err(|_| DiagnosticError::ParameterExtentMismatch)?;
    let block_count = weight_block_count(descriptor)?;
    if block_ordinal >= block_count {
        return Err(DiagnosticError::ParameterExtentMismatch);
    }
    if descriptor.kind() != ParameterKind::MatrixWeight {
        return Ok((0, element_count));
    }
    let start = block_ordinal
        .checked_mul(WEIGHT_BLOCK_ELEMENT_COUNT)
        .and_then(|value| usize::try_from(value).ok())
        .ok_or(DiagnosticError::ParameterExtentMismatch)?;
    Ok((
        start,
        (element_count - start).min(WEIGHT_BLOCK_ELEMENT_COUNT as usize),
    ))
}

fn subject_count(
    model: &ModelConfiguration,
    parameter_plan: &ParameterShapePlan,
) -> Result<usize, DiagnosticError> {
    let neurons = (model.block_count() as u64)
        .checked_mul(model.intermediate_width() as u64)
        .ok_or(DiagnosticError::SubjectRosterOverflow)?;
    let mut total = neurons
        .checked_add(model.block_count() as u64 + 1)
        .ok_or(DiagnosticError::SubjectRosterOverflow)?;
    for parameter_index in 0..parameter_plan.parameter_count() {
        total = total
            .checked_add(weight_block_count(
                &parameter_plan.descriptor(parameter_index)?,
            )?)
            .ok_or(DiagnosticError::SubjectRosterOverflow)?;
    }
    if total > MAXIMUM_SUBJECT_COUNT {
        return Err(DiagnosticError::SubjectRosterOverflow);
    }
    usize::try_from(total).map_err(|_| DiagnosticError::SubjectRosterOverflow)
}

fn weight_block_count(descriptor: &ParameterShapeDescriptor) -> Result<u64, DiagnosticError> {
    if descriptor.kind() != ParameterKind::MatrixWeight {
        return Ok(1);
    }
    descriptor
        .shape()
        .element_count()
        .checked_add(WEIGHT_BLOCK_ELEMENT_COUNT - 1)
        .map(|value| value / WEIGHT_BLOCK_ELEMENT_COUNT)
        .ok_or(DiagnosticError::SubjectRosterOverflow)
}

fn add_neurons(
    model: &ModelConfiguration,
    target: &mut Vec<DiagnosticSubjectId>,
) -> Result<(), DiagnosticError> {
    for block_number in 0..model.block_count() as u64 {
        for neuron_index in 0..model.intermediate_width() as u64 {
            target.push(DiagnosticSubjectId::new(
                DiagnosticLevel::PerNeuron,
                block_number,
                Some(neuron_index),
            )?);
        }
    }
    Ok(())
}

fn add_weight_blocks(
    parameter_plan: &ParameterShapePlan,
    target: &mut Vec<DiagnosticSubjectId>,
) -> Result<(), DiagnosticError> {
    for parameter_index in 0..parameter_plan.parameter_count() {
        let descriptor = parameter_plan.descriptor(parameter_index)?;
        for block_ordinal in 0..weight_block_count(&descriptor)? {
            target.push(DiagnosticSubjectId::new(
                DiagnosticLevel::PerWeightBlock,
                parameter_index,
                Some(block_ordinal),
            )?);
        }
    }
    Ok(())
}

fn add_layers(
    model: &ModelConfiguration,
    target: &mut Vec<DiagnosticSubjectId>,
) -> Result<(), DiagnosticError> {
    for layer_ordinal in 0..=model.block_count() as u64 {
        target.push(DiagnosticSubjectId::new(
            DiagnosticLevel::PerLayer,
            layer_ordinal,
            None,
        )?);
    }
    Ok(())
}
