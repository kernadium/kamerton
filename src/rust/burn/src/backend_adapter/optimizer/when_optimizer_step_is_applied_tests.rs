//! Physical KATs for complete private rust_burn resident optimizer candidates.

use std::{error::Error, io};

use burn::tensor::TensorData;
use kamerton_configuration::{AdmittedConfiguration, LossIdentity, OptimizerVariant};
use kamerton_contracts::v1::TensorShape;
use kamerton_dtypes::BlockwiseQ8MomentKind;

use super::*;
use crate::engine::{BurnGraphTarget, backward, forward, initialize_rocm_unregistered};
use crate::optimizer::{OptimizerMomentState, create_state};
use crate::runner::{BurnOptimizerStepCandidate, apply_step};

pub(crate) mod observation;
use observation::*;

const BATCH_IDENTITY: &str = "optimizer-step-batch";

#[derive(Debug, PartialEq)]
enum MomentObservation {
    Binary32(Vec<f32>),
    BlockwiseQ8 { codes: Vec<u8>, scales: Vec<f32> },
}

struct ParameterObservation {
    source: Vec<f32>,
    gradient: Vec<f32>,
    candidate: Vec<f32>,
    first: MomentObservation,
    second: MomentObservation,
}

struct StepObservation {
    first_parameter: ParameterObservation,
    output_bias: Option<ParameterObservation>,
    first_beta_products: Vec<f32>,
    second_beta_products: Vec<f32>,
    update_count: u64,
    parameter_count: usize,
    next_generation: String,
    source_generation: String,
    scalars: StepScalars,
}

#[derive(Clone, Copy)]
struct StepScalars {
    learning_rate: f32,
    beta_one: f32,
    beta_two: f32,
    epsilon: f32,
    weight_decay: f32,
}

#[test]
fn should_match_complete_resident_adamw32_candidate_on_rocm() -> Result<(), Box<dyn Error>> {
    // Given: a complete graph reverse and fresh state bound to one exact AdamW32 generation.
    let configuration = training_configuration(OptimizerVariant::AdamW32)?;

    // When: the host policy and Burn adapter build one complete private device candidate.
    let observed = execute_step(&configuration)?;

    // Then: inventory, age, generation, and independently reread export bytes are exact. The host
    // trajectory remains diagnostic until this route has its TOL-001 envelope.
    assert_eq!(observed.parameter_count, 7);
    assert_ne!(observed.next_generation, observed.source_generation);
    assert_eq!(observed.next_generation.len(), 64);
    assert!(observed.output_bias.is_none());
    assert_age_transition(&observed);
    report_binary32_reference_differences(&observed.first_parameter, observed.scalars, true)?;
    Ok(())
}

#[test]
fn should_match_complete_resident_hybrid_q8_candidate_on_rocm() -> Result<(), Box<dyn Error>> {
    // Given: a complete CE graph reverse whose canonical inventory includes q8 matrices and bias.
    let configuration = training_configuration(OptimizerVariant::HybridBlockwiseAdamW8Bit)?;

    // When: the same host policy selects q8 matrices and the fixed Burn device program executes.
    let observed = execute_step(&configuration)?;

    // Then: the complete candidate is independently reread through the comparison export. The
    // host trajectory remains diagnostic until this executed route has an admitted TOL-001
    // elementary-function envelope.
    assert_eq!(observed.parameter_count, 8);
    assert_ne!(observed.next_generation, observed.source_generation);
    assert_age_transition(&observed);
    report_q8_reference_differences(&observed.first_parameter, observed.scalars)?;
    let output_bias = observed
        .output_bias
        .as_ref()
        .ok_or_else(|| io::Error::other("hybrid fixture omitted output bias"))?;
    report_binary32_reference_differences(output_bias, observed.scalars, false)?;
    Ok(())
}

fn execute_step(configuration: &AdmittedConfiguration) -> Result<StepObservation, Box<dyn Error>> {
    let (engine, gradients, source_generation) = reverse_fixture(configuration)?;
    let context = BurnOptimizerContext::new(&engine)?;
    let state = create_state(configuration, &context, &context)?;
    let (source_before, state_before) = source_observation(&engine, &state)?;

    let candidate = apply_step(
        configuration,
        &context,
        gradients.gradient_registry(),
        &state,
    )?;
    assert_foreign_configuration_refused(
        configuration,
        &context,
        gradients.gradient_registry(),
        &state,
    )?;
    assert_comparison_export(
        configuration,
        &context,
        gradients.gradient_registry(),
        &state,
        &candidate,
    )?;

    assert_complete_inventory(&engine, &candidate)?;
    assert_eq!(candidate.batch_identity(), BATCH_IDENTITY);
    assert_eq!(
        parameter_values(&engine.parameter_registry().entries()[0])?,
        source_before
    );
    assert_eq!(
        observe_moment(state.parameter_states()[0].first_moment())?,
        state_before
    );
    let first_parameter = observe_parameter(0, &engine, gradients.gradient_registry(), &candidate)?;
    let output_bias = engine
        .parameter_registry()
        .entries()
        .iter()
        .position(|entry| entry.canonical_name() == "output_projection.bias")
        .map(|index| observe_parameter(index, &engine, gradients.gradient_registry(), &candidate))
        .transpose()?;
    let ages = candidate.optimizer_state().cohort_ages();
    let optimizer = configuration
        .optimizer_configuration()
        .ok_or_else(|| io::Error::other("fixture omitted optimizer"))?;
    let scalars = crate::optimizer::OptimizerStepScalars::new(optimizer);
    let optimizer_device = engine.device().clone().inner();
    assert_device_known_answers(&optimizer_device, optimizer.optimizer_variant(), scalars)?;
    Ok(StepObservation {
        first_parameter,
        output_bias,
        first_beta_products: binary32_values(ages.first_beta_product().allocation())?,
        second_beta_products: binary32_values(ages.second_beta_product().allocation())?,
        update_count: unsigned64_value(ages.update_count().allocation())?,
        parameter_count: candidate.parameters().len(),
        next_generation: candidate.parameter_generation_id().to_owned(),
        source_generation,
        scalars: StepScalars {
            learning_rate: optimizer.learning_rate(),
            beta_one: optimizer.beta_one(),
            beta_two: optimizer.beta_two(),
            epsilon: optimizer.optimizer_epsilon(),
            weight_decay: optimizer.weight_decay(),
        },
    })
}

fn reverse_fixture(
    configuration: &AdmittedConfiguration,
) -> Result<
    (
        crate::InitializedBurnEngine,
        crate::BurnGraphBackwardResult,
        String,
    ),
    Box<dyn Error>,
> {
    let model = configuration.model_configuration();
    let workload = configuration
        .workload_configuration()
        .ok_or("missing test workload")?;
    let batch_size = usize::try_from(workload.batch_size())?;
    let input_width = usize::try_from(model.input_width())?;
    let output_width = usize::try_from(model.output_width())?;
    let (input_shape, input) = input_batch(batch_size, input_width)?;
    let mut engine = initialize_rocm_unregistered(
        configuration,
        &crate::test_support::initialization_input(0x123)?,
        0,
    )?;
    let source_generation = engine.parameter_generation_id().as_str().to_owned();
    let forward_result = forward(&mut engine, &input_shape, &input, BATCH_IDENTITY)?;
    let gradients = reverse(configuration, &mut engine, &forward_result, output_width)?;
    Ok((engine, gradients, source_generation))
}

fn input_batch(
    batch_size: usize,
    input_width: usize,
) -> Result<(TensorShape, Vec<f32>), Box<dyn Error>> {
    let input_count = batch_size
        .checked_mul(input_width)
        .ok_or_else(|| io::Error::other("input extent overflow"))?;
    let input: Vec<f32> = (0..input_count)
        .map(|index| ((index % 7) as f32 - 3.0) * 0.125)
        .collect();
    let input_shape = TensorShape::new(&[u64::try_from(batch_size)?, u64::try_from(input_width)?])?;
    Ok((input_shape, input))
}

fn assert_foreign_configuration_refused(
    configuration: &AdmittedConfiguration,
    context: &BurnOptimizerContext<'_>,
    gradients: &crate::engine::BurnGradientRegistry,
    state: &crate::OptimizerState<BurnOptimizerAllocation>,
) -> Result<(), Box<dyn Error>> {
    let foreign = foreign_configuration(configuration)?;
    assert!(matches!(
        apply_step(&foreign, context, gradients, state),
        Err(OptimizerStepError::InventoryMismatch)
    ));
    Ok(())
}

fn reverse(
    configuration: &AdmittedConfiguration,
    engine: &mut crate::engine::InitializedBurnEngine,
    forward_result: &crate::engine::BurnGraphForwardResult,
    output_width: usize,
) -> Result<crate::engine::BurnGraphBackwardResult, Box<dyn Error>> {
    let batch_size = usize::try_from(
        configuration
            .workload_configuration()
            .ok_or("missing test workload")?
            .batch_size(),
    )?;
    match configuration
        .workload_configuration()
        .ok_or("missing test workload")?
        .loss_identity()
        .ok_or("missing test loss")?
    {
        LossIdentity::MeanSquaredError => {
            let output_count = batch_size
                .checked_mul(output_width)
                .ok_or_else(|| io::Error::other("target extent overflow"))?;
            let target: Vec<f32> = (0..output_count)
                .map(|index| ((index % 5) as f32 - 2.0) * 0.25)
                .collect();
            let shape =
                TensorShape::new(&[u64::try_from(batch_size)?, u64::try_from(output_width)?])?;
            Ok(backward(
                engine,
                forward_result,
                &BurnGraphTarget::MeanSquaredError {
                    shape: &shape,
                    values: &target,
                },
                BATCH_IDENTITY,
            )?)
        }
        LossIdentity::SoftmaxCrossEntropy => {
            let shape = TensorShape::new(&[u64::try_from(batch_size)?])?;
            let classes: Vec<u32> = (0..batch_size)
                .map(|index| u32::try_from(index % output_width))
                .collect::<Result<_, _>>()?;
            Ok(backward(
                engine,
                forward_result,
                &BurnGraphTarget::SoftmaxCrossEntropy {
                    shape: &shape,
                    class_index: &classes,
                },
                BATCH_IDENTITY,
            )?)
        }
    }
}

fn observe_parameter(
    index: usize,
    engine: &crate::engine::InitializedBurnEngine,
    gradients: &crate::engine::BurnGradientRegistry,
    candidate: &BurnOptimizerStepCandidate,
) -> Result<ParameterObservation, Box<dyn Error>> {
    let state = candidate
        .optimizer_state()
        .parameter_states()
        .get(index)
        .ok_or_else(|| io::Error::other("missing candidate state"))?;
    Ok(ParameterObservation {
        source: parameter_values(&engine.parameter_registry().entries()[index])?,
        gradient: gradients.entries()[index].values().to_vec(),
        candidate: binary32_values(candidate.parameters()[index].allocation())?,
        first: observe_moment(state.first_moment())?,
        second: observe_moment(state.second_moment())?,
    })
}

fn assert_complete_inventory(
    engine: &crate::engine::InitializedBurnEngine,
    candidate: &BurnOptimizerStepCandidate,
) -> Result<(), Box<dyn Error>> {
    assert_eq!(
        candidate.parameters().len(),
        engine.parameter_registry().len()
    );
    assert_eq!(
        candidate.optimizer_state().parameter_states().len(),
        engine.parameter_registry().len()
    );
    for (candidate, source) in candidate
        .parameters()
        .iter()
        .zip(engine.parameter_registry().entries())
    {
        assert_eq!(
            candidate.descriptor().canonical_name(),
            source.canonical_name()
        );
        assert_eq!(candidate.descriptor().shape(), source.shape());
    }
    Ok(())
}

fn assert_age_transition(observed: &StepObservation) {
    assert_eq!(observed.update_count, 1);
    assert!(
        observed
            .first_beta_products
            .iter()
            .all(|value| value.to_bits() == observed.scalars.beta_one.to_bits())
    );
    assert!(
        observed
            .second_beta_products
            .iter()
            .all(|value| value.to_bits() == observed.scalars.beta_two.to_bits())
    );
}

fn expected_first_step(
    observed: &ParameterObservation,
    scalars: StepScalars,
    decayable: bool,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let mut first = Vec::with_capacity(observed.gradient.len());
    let mut second = Vec::with_capacity(observed.gradient.len());
    let mut parameters = Vec::with_capacity(observed.gradient.len());
    for (parameter, gradient) in observed.source.iter().zip(&observed.gradient) {
        let (next_parameter, next_first, next_second) =
            first_step(*parameter, *gradient, scalars, decayable);
        parameters.push(next_parameter);
        first.push(next_first);
        second.push(next_second);
    }
    (first, second, parameters)
}

fn first_step(
    parameter: f32,
    gradient: f32,
    scalars: StepScalars,
    decayable: bool,
) -> (f32, f32, f32) {
    let first = 0.0_f32 * scalars.beta_one + gradient * (1.0 - scalars.beta_one);
    let second = 0.0_f32 * scalars.beta_two + (gradient * gradient) * (1.0 - scalars.beta_two);
    let corrected_first = first / (1.0 - scalars.beta_one);
    let corrected_second = second / (1.0 - scalars.beta_two);
    let adaptive = corrected_first / (corrected_second.sqrt() + scalars.epsilon);
    let decayed = if decayable {
        parameter * (1.0 - scalars.learning_rate * scalars.weight_decay)
    } else {
        parameter
    };
    (decayed - scalars.learning_rate * adaptive, first, second)
}
