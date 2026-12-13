//! Focused host observation helpers for the physical optimizer-step KATs.

use super::*;
use crate::runner::comparison_export::{
    BurnOptimizerComparisonExportError, export_optimizer_step_for_comparison,
};
use kamerton_contracts::v1::ElementDataType;
use kamerton_tensorpack::{
    TensorPackResourceBudget, TensorRecord, decode_tensorpack, tensorpack_sha256,
};

pub(super) fn assert_comparison_export(
    configuration: &AdmittedConfiguration,
    context: &BurnOptimizerContext<'_>,
    gradients: &crate::engine::BurnGradientRegistry,
    source_state: &crate::OptimizerState<BurnOptimizerAllocation>,
    candidate: &BurnOptimizerStepCandidate,
) -> Result<(), Box<dyn Error>> {
    let export = export_optimizer_step_for_comparison(
        configuration,
        context,
        gradients,
        source_state,
        candidate,
    )?;
    assert_eq!(export.configuration_bytes(), configuration.serialize()?);
    assert_eq!(
        export.configuration_sha256(),
        configuration.configuration_sha256()
    );
    assert_eq!(
        export.source_parameter_generation_id(),
        context.engine.parameter_generation_id().as_str()
    );
    assert_eq!(
        export.parameter_generation_id(),
        candidate.parameter_generation_id()
    );
    assert_eq!(export.batch_identity(), candidate.batch_identity());
    assert_eq!(
        export.optimizer_variant(),
        candidate.optimizer_state().optimizer_variant()
    );
    let source_parameter_records = decode_export(export.source_parameter_tensorpack())?;
    assert_eq!(
        source_parameter_records.len(),
        context.engine.parameter_registry().len()
    );
    for parameter in context.engine.parameter_registry().entries() {
        assert_exported_record(
            &source_parameter_records,
            parameter.canonical_name(),
            ElementDataType::Binary32,
            parameter.shape().dimensions(),
            &binary32_payload(&parameter_values(parameter)?),
        )?;
    }
    let gradient_records = decode_export(export.gradient_tensorpack())?;
    assert_eq!(gradient_records.len(), gradients.len());
    for gradient in gradients.entries() {
        assert_exported_record(
            &gradient_records,
            gradient.canonical_name(),
            ElementDataType::Binary32,
            gradient.shape().dimensions(),
            &binary32_payload(gradient.values()),
        )?;
    }
    let source_state_records = decode_export(export.source_optimizer_state_tensorpack())?;
    assert_exported_optimizer_state(&source_state_records, source_state)?;
    let parameter_records = decode_export(export.parameter_tensorpack())?;
    assert_eq!(parameter_records.len(), candidate.parameters().len());
    for parameter in candidate.parameters() {
        // This second read of the same resident candidate is independent of the export transaction,
        // so serialization, record ordering, or payload corruption cannot validate itself.
        assert_exported_record(
            &parameter_records,
            parameter.descriptor().canonical_name(),
            ElementDataType::Binary32,
            parameter.descriptor().shape().dimensions(),
            &allocation_payload(parameter.allocation())?,
        )?;
    }
    let state_records = decode_export(export.optimizer_state_tensorpack())?;
    assert_exported_optimizer_state(&state_records, candidate.optimizer_state())?;
    assert_foreign_export_refused(configuration, context, gradients, source_state, candidate)?;
    Ok(())
}

fn assert_foreign_export_refused(
    configuration: &AdmittedConfiguration,
    context: &BurnOptimizerContext<'_>,
    gradients: &crate::engine::BurnGradientRegistry,
    source_state: &crate::OptimizerState<BurnOptimizerAllocation>,
    candidate: &BurnOptimizerStepCandidate,
) -> Result<(), Box<dyn Error>> {
    let foreign = foreign_configuration(configuration)?;
    assert!(matches!(
        export_optimizer_step_for_comparison(&foreign, context, gradients, source_state, candidate),
        Err(BurnOptimizerComparisonExportError::InventoryMismatch)
    ));
    Ok(())
}

/// The training configuration of the other optimizer variant, whose state inventory the
/// fixture's own configuration must refuse.
pub(super) fn foreign_configuration(
    configuration: &AdmittedConfiguration,
) -> Result<AdmittedConfiguration, Box<dyn Error>> {
    let variant = configuration
        .optimizer_configuration()
        .ok_or_else(|| io::Error::other("fixture omitted optimizer"))?
        .optimizer_variant();
    let foreign_variant = match variant {
        OptimizerVariant::AdamW32 => OptimizerVariant::HybridBlockwiseAdamW8Bit,
        OptimizerVariant::HybridBlockwiseAdamW8Bit => OptimizerVariant::AdamW32,
    };
    training_configuration(foreign_variant)
}

fn assert_exported_optimizer_state(
    state_records: &[TensorRecord],
    state: &crate::OptimizerState<BurnOptimizerAllocation>,
) -> Result<(), Box<dyn Error>> {
    let mut expected_state_count = 3_usize;
    for parameter_state in state.parameter_states() {
        expected_state_count +=
            assert_exported_moment(state_records, parameter_state.first_moment())?;
        expected_state_count +=
            assert_exported_moment(state_records, parameter_state.second_moment())?;
    }
    let ages = state.cohort_ages();
    for tensor in [
        ages.first_beta_product(),
        ages.second_beta_product(),
        ages.update_count(),
    ] {
        assert_exported_state_tensor(state_records, tensor)?;
    }
    assert_eq!(state_records.len(), expected_state_count);
    Ok(())
}

fn binary32_payload(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_bits().to_le_bytes())
        .collect()
}

fn decode_export(bytes: &[u8]) -> Result<Vec<TensorRecord>, Box<dyn Error>> {
    Ok(decode_tensorpack(
        bytes,
        &tensorpack_sha256(bytes),
        TensorPackResourceBudget::new(u64::try_from(bytes.len())?, u32::MAX, u64::MAX),
    )?)
}

fn assert_exported_moment(
    records: &[TensorRecord],
    moment: &OptimizerMomentState<BurnOptimizerAllocation>,
) -> Result<usize, Box<dyn Error>> {
    match moment {
        OptimizerMomentState::Binary32(tensor) => {
            assert_exported_state_tensor(records, tensor)?;
            Ok(1)
        }
        OptimizerMomentState::BlockwiseQ8(moment) => {
            assert_exported_state_tensor(records, moment.moment_code())?;
            assert_exported_state_tensor(records, moment.moment_scale())?;
            Ok(2)
        }
    }
}

fn assert_exported_state_tensor(
    records: &[TensorRecord],
    tensor: &crate::OptimizerStateTensor<BurnOptimizerAllocation>,
) -> Result<(), Box<dyn Error>> {
    let descriptor = tensor.descriptor();
    assert_exported_record(
        records,
        descriptor.canonical_name(),
        descriptor.data_type(),
        descriptor.shape().dimensions(),
        &allocation_payload(tensor.allocation())?,
    )
}

fn assert_exported_record(
    records: &[TensorRecord],
    name: &str,
    data_type: ElementDataType,
    dimensions: &[u64],
    payload: &[u8],
) -> Result<(), Box<dyn Error>> {
    let record = records
        .binary_search_by(|record| record.name().as_str().cmp(name))
        .ok()
        .and_then(|index| records.get(index))
        .ok_or_else(|| io::Error::other(format!("comparison export omitted {name}")))?;
    assert_eq!(record.data_type(), data_type);
    assert_eq!(record.dimensions(), dimensions);
    assert_eq!(record.payload(), payload);
    Ok(())
}

fn allocation_payload(allocation: &BurnOptimizerAllocation) -> Result<Vec<u8>, Box<dyn Error>> {
    match &allocation.tensor {
        BurnOptimizerTensor::Binary32RankOne(_) | BurnOptimizerTensor::Binary32RankTwo(_) => {
            Ok(binary32_payload(&binary32_values(allocation)?))
        }
        BurnOptimizerTensor::Unsigned8RankTwo(_) => unsigned8_values(allocation),
        BurnOptimizerTensor::Unsigned64Scalar(_) => {
            Ok(unsigned64_value(allocation)?.to_le_bytes().to_vec())
        }
    }
}

pub(super) fn observe_moment(
    moment: &OptimizerMomentState<BurnOptimizerAllocation>,
) -> Result<MomentObservation, Box<dyn Error>> {
    match moment {
        OptimizerMomentState::Binary32(tensor) => Ok(MomentObservation::Binary32(binary32_values(
            tensor.allocation(),
        )?)),
        OptimizerMomentState::BlockwiseQ8(moment) => Ok(MomentObservation::BlockwiseQ8 {
            codes: unsigned8_values(moment.moment_code().allocation())?,
            scales: binary32_values(moment.moment_scale().allocation())?,
        }),
    }
}

pub(super) fn parameter_values(
    parameter: &crate::engine::BurnParameterRegistryEntry,
) -> Result<Vec<f32>, Box<dyn Error>> {
    let data = match (parameter.rank_one_tensor(), parameter.rank_two_tensor()) {
        (Some(tensor), None) => tensor.clone().try_into_data()?,
        (None, Some(tensor)) => tensor.clone().try_into_data()?,
        _ => return Err(io::Error::other("parameter rank mismatch").into()),
    };
    Ok(data.as_slice::<f32>()?.to_vec())
}

pub(super) fn source_observation(
    engine: &crate::engine::InitializedBurnEngine,
    state: &crate::OptimizerState<BurnOptimizerAllocation>,
) -> Result<(Vec<f32>, MomentObservation), Box<dyn Error>> {
    let parameter = engine
        .parameter_registry()
        .entries()
        .first()
        .ok_or_else(|| io::Error::other("missing first parameter"))?;
    let moment = state
        .parameter_states()
        .first()
        .ok_or_else(|| io::Error::other("missing first optimizer state"))?
        .first_moment();
    Ok((parameter_values(parameter)?, observe_moment(moment)?))
}

pub(super) fn binary32_values(
    allocation: &BurnOptimizerAllocation,
) -> Result<Vec<f32>, Box<dyn Error>> {
    let data = match &allocation.tensor {
        BurnOptimizerTensor::Binary32RankOne(tensor) => tensor.clone().try_into_data()?,
        BurnOptimizerTensor::Binary32RankTwo(tensor) => tensor.clone().try_into_data()?,
        BurnOptimizerTensor::Unsigned8RankTwo(_) | BurnOptimizerTensor::Unsigned64Scalar(_) => {
            return Err(io::Error::other("expected binary32 allocation").into());
        }
    };
    Ok(data.as_slice::<f32>()?.to_vec())
}

fn unsigned8_values(allocation: &BurnOptimizerAllocation) -> Result<Vec<u8>, Box<dyn Error>> {
    let BurnOptimizerTensor::Unsigned8RankTwo(tensor) = &allocation.tensor else {
        return Err(io::Error::other("expected unsigned8 allocation").into());
    };
    Ok(tensor.clone().try_into_data()?.as_slice::<u8>()?.to_vec())
}

pub(super) fn unsigned64_value(
    allocation: &BurnOptimizerAllocation,
) -> Result<u64, Box<dyn Error>> {
    let BurnOptimizerTensor::Unsigned64Scalar(tensor) = &allocation.tensor else {
        return Err(io::Error::other("expected unsigned64 allocation").into());
    };
    let data: TensorData = tensor.clone().try_into_data()?;
    Ok(*data
        .as_slice::<u64>()?
        .first()
        .ok_or_else(|| io::Error::other("empty update_count allocation"))?)
}

pub(super) fn report_q8_reference_differences(
    observed: &ParameterObservation,
    scalars: StepScalars,
) -> Result<(), Box<dyn Error>> {
    let (expected_first, expected_second, expected_parameters) =
        expected_first_step(observed, scalars, true);
    let (first_code, first_scale) = encoded_moment_reference_differences(
        &observed.first,
        BlockwiseQ8MomentKind::First,
        &expected_first,
    )?;
    let (second_code, second_scale) = encoded_moment_reference_differences(
        &observed.second,
        BlockwiseQ8MomentKind::Second,
        &expected_second,
    )?;
    let parameter = binary32_reference_difference_count(&observed.candidate, &expected_parameters)?;
    eprintln!(
        "reference-only hybrid-q8 trajectory differences: parameter={parameter}, \
         first_code={first_code}, first_scale={first_scale}, second_code={second_code}, \
         second_scale={second_scale}; acceptance requires the canonical comparator and route envelope"
    );
    Ok(())
}

pub(super) fn report_binary32_reference_differences(
    observed: &ParameterObservation,
    scalars: StepScalars,
    decayable: bool,
) -> Result<(), Box<dyn Error>> {
    let (expected_first, expected_second, expected_parameters) =
        expected_first_step(observed, scalars, decayable);
    let MomentObservation::Binary32(first) = &observed.first else {
        return Err(io::Error::other("expected binary32 first moment").into());
    };
    let MomentObservation::Binary32(second) = &observed.second else {
        return Err(io::Error::other("expected binary32 second moment").into());
    };
    let parameter = binary32_reference_difference_count(&observed.candidate, &expected_parameters)?;
    let first = binary32_reference_difference_count(first, &expected_first)?;
    let second = binary32_reference_difference_count(second, &expected_second)?;
    eprintln!(
        "reference-only output-bias trajectory differences: parameter={parameter}, first={first}, \
         second={second}; acceptance requires the canonical comparator and route envelope"
    );
    Ok(())
}

fn encoded_moment_reference_differences(
    observed: &MomentObservation,
    kind: BlockwiseQ8MomentKind,
    expected_values: &[f32],
) -> Result<(usize, usize), Box<dyn Error>> {
    let MomentObservation::BlockwiseQ8 { codes, scales } = observed else {
        return Err(io::Error::other("expected blockwise-q8 moment").into());
    };
    let (expected_codes, expected_scales) =
        crate::test_support::canonical_q8::encode(kind, expected_values)?;
    if codes.len() != expected_codes.len() || scales.len() != expected_scales.len() {
        return Err(io::Error::other("reference trajectory extent mismatch").into());
    }
    let code_differences = codes
        .iter()
        .zip(&expected_codes)
        .filter(|(actual, expected)| actual != expected)
        .count();
    let scale_differences = binary32_reference_difference_count(scales, &expected_scales)?;
    Ok((code_differences, scale_differences))
}

fn binary32_reference_difference_count(
    actual: &[f32],
    expected: &[f32],
) -> Result<usize, Box<dyn Error>> {
    if actual.len() != expected.len() {
        return Err(io::Error::other("reference trajectory extent mismatch").into());
    }
    Ok(actual
        .iter()
        .zip(expected)
        .filter(|(actual, expected)| actual.to_bits() != expected.to_bits())
        .count())
}

pub(super) fn assert_device_known_answers(
    device: &burn::tensor::Device,
    variant: OptimizerVariant,
    scalars: crate::optimizer::OptimizerStepScalars,
) -> Result<(), Box<dyn Error>> {
    match variant {
        OptimizerVariant::AdamW32 => {
            device_program::assert_adamw32_known_answer_on(device, scalars)
        }
        OptimizerVariant::HybridBlockwiseAdamW8Bit => {
            device_program::assert_signed_zero_encoding_on(device)?;
            Ok(())
        }
    }
}

pub(crate) use crate::test_support::training_configuration;
