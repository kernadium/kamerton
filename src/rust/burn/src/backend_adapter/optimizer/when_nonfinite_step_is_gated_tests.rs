//! Actual backend controls for the existing optimizer's mandatory device-data finite gate.

use super::*;
use crate::engine::{BurnGradientSourceError, InitializedBurnEngine};
use kamerton_configuration::OptimizerVariant;
use kamerton_contracts::v1::TensorShape;
#[cfg(feature = "cpu")]
use rstest::rstest;

// A complete canonical registry with one controlled value fault, not unsafe device input.
struct Gradients<'engine> {
    engine: &'engine InitializedBurnEngine,
    tensors: Vec<RankedTensor>,
    pass_finite: Option<Tensor<1, Bool>>,
}

impl BurnResidentGradientSource for Gradients<'_> {
    fn source_configuration_sha256(&self) -> &str {
        self.engine.configuration_sha256()
    }
    fn source_batch_identity(&self) -> &str {
        "mandatory-finite-gate"
    }
    fn source_generation_sha256(&self) -> &str {
        self.engine.parameter_generation_id().as_str()
    }
    fn resident_gradient_count(&self) -> u64 {
        self.tensors.len() as u64
    }
    fn resident_descriptor(
        &self,
        index: u64,
    ) -> Result<(String, TensorShape), BurnGradientSourceError> {
        let parameter = self
            .engine
            .parameter_registry()
            .entries()
            .get(index as usize)
            .ok_or(BurnGradientSourceError::IndexOutOfRange)?;
        Ok((parameter.canonical_name().into(), parameter.shape().clone()))
    }
    fn resident_tensor(&self, index: usize) -> Option<&RankedTensor> {
        self.tensors.get(index)
    }
    fn resident_pass_finite(&self) -> Option<Tensor<1, Bool>> {
        self.pass_finite.clone()
    }
}

#[cfg(feature = "cpu")]
#[rstest]
#[case::nan(f32::NAN, false)]
#[case::infinity(f32::INFINITY, false)]
#[case::produced_overflow(f32::MAX, false)]
#[case::nonfinite_loss(0.0, true)]
fn should_keep_actual_candidate_and_live_state_when_any_step_value_is_nonfinite(
    #[case] fault: f32,
    #[case] failed_loss: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    // Given: a late nonfinite gradient/produced moment or failed resident loss.
    for variant in [
        OptimizerVariant::AdamW32,
        OptimizerVariant::HybridBlockwiseAdamW8Bit,
    ] {
        // When: actual arithmetic, all candidate gates, and terminal authentication execute.
        let error = detected_step_failure(fault, failed_loss, variant)?;
        // Then: the real candidate masks and unchanged live state are both observed.
        assert_eq!(error, OptimizerStepError::NonFiniteStepValue);
    }
    Ok(())
}

mod observation;
#[cfg(feature = "rocm")]
mod rocm;

#[cfg(feature = "cpu")]
pub(crate) fn detected_step_failure(
    fault: f32,
    failed_loss: bool,
    variant: OptimizerVariant,
) -> Result<OptimizerStepError, Box<dyn std::error::Error>> {
    let configuration = crate::test_support::with_execution(
        crate::test_support::training_configuration(variant)?,
        &crate::engine::when_cpu_graph_is_executed_tests::execution("fp32"),
    )?;
    let engine = crate::engine::initialize_cpu_unregistered(
        &configuration,
        &crate::test_support::initialization_input(0x123)?,
    )?;
    detected_step_failure_on_engine(&configuration, engine, fault, failed_loss, variant)
}

fn detected_step_failure_on_engine(
    configuration: &kamerton_configuration::AdmittedConfiguration,
    engine: InitializedBurnEngine,
    fault: f32,
    failed_loss: bool,
    variant: OptimizerVariant,
) -> Result<OptimizerStepError, Box<dyn std::error::Error>> {
    let context = BurnOptimizerContext::new(&engine)?;
    let state = crate::optimizer::create_state(configuration, &context, &context)?;
    let before = crate::engine::dump_state(&engine)?.into_parts().0;
    let device = engine.device().clone().inner();
    let tensors = gradient_tensors(&engine, fault)?;
    let gradients = Gradients {
        engine: &engine,
        tensors,
        pass_finite: failed_loss
            .then(|| Tensor::<1>::zeros([1], (&device, DType::F32)).equal_elem(1.0)),
    };
    let port = BurnOptimizerStepPort::new(&context, &gradients)?;

    let port = observation::ObservedPort::new(port);
    let result = crate::optimizer::apply_resident_step(
        configuration,
        &context,
        &gradients,
        &state,
        &port,
        None,
    );
    let error = result.err().ok_or("nonfinite candidate was admitted")?;
    assert!(
        matches!(error, OptimizerStepError::NonFiniteStepValue),
        "{error:?}"
    );
    assert_eq!(crate::engine::dump_state(&engine)?.into_parts().0, before);
    assert_eq!(state.cohort_ages().update_count_value(), 0);
    port.assert_complete(parameters_count(&engine), variant)?;
    Ok(error)
}

fn parameters_count(engine: &InitializedBurnEngine) -> usize {
    engine.parameter_registry().entries().len()
}

fn gradient_tensors(
    engine: &InitializedBurnEngine,
    fault: f32,
) -> Result<Vec<RankedTensor>, OptimizerStepError> {
    let parameters = engine.parameter_registry().entries();
    parameters
        .iter()
        .enumerate()
        .map(|(index, parameter)| {
            // Earlier finite nonzero gradients make missing candidate gates observable.
            let value = if index + 1 == parameters.len() || (fault.is_finite() && index == 0) {
                fault
            } else {
                1.0
            };
            if let Some(tensor) = parameter.rank_one_tensor() {
                Ok(RankedTensor::RankOne(
                    tensor
                        .clone()
                        .without_autodiff()
                        .zeros_like()
                        .add_scalar(value),
                ))
            } else {
                Ok(RankedTensor::RankTwo(
                    parameter
                        .rank_two_tensor()
                        .ok_or(OptimizerStepError::InventoryMismatch)?
                        .clone()
                        .without_autodiff()
                        .zeros_like()
                        .add_scalar(value),
                ))
            }
        })
        .collect::<Result<Vec<_>, OptimizerStepError>>()
}

#[cfg(feature = "cpu")]
#[test]
fn should_keep_every_allocation_as_device_data_when_any_late_status_fails()
-> Result<(), Box<dyn std::error::Error>> {
    // Given: the same authenticated CPU adapter and a late failed aggregate receipt.
    let configuration = crate::test_support::with_execution(
        crate::test_support::training_configuration(OptimizerVariant::AdamW32)?,
        &crate::engine::when_cpu_graph_is_executed_tests::execution("fp32"),
    )?;
    let engine = crate::engine::initialize_cpu_unregistered(
        &configuration,
        &crate::test_support::initialization_input(0x123)?,
    )?;
    // When: the helper applies a late aggregate failure to real masked allocations.
    // Then: its float/U8/U64 assertions require every original allocation to survive.
    check_allocation_keep(engine)
}

fn check_allocation_keep(engine: InitializedBurnEngine) -> Result<(), Box<dyn std::error::Error>> {
    let context = BurnOptimizerContext::new(&engine)?;
    let device = engine.device().clone().inner();
    let gradients = Gradients {
        engine: &engine,
        tensors: Vec::new(),
        pass_finite: None,
    };
    let port = BurnOptimizerStepPort::new(&context, &gradients)?;
    let flag = Tensor::<1>::zeros([1], (&device, DType::F32)).equal_elem(1.0);
    let status = port.aggregate_status(&[BurnStepStatus {
        valid: flag.clone(),
        finite: flag,
    }]);
    let old_float = binary32_rank_one(Tensor::from_data(
        burn::tensor::TensorData::new(vec![-0.0_f32, 2.0], [2]),
        (&device, DType::F32),
    ));
    let mut next_float = binary32_rank_one(Tensor::full([2], f32::INFINITY, (&device, DType::F32)));
    let old_code = unsigned8_rank_two(Tensor::from_data(
        burn::tensor::TensorData::new(vec![127_u8, 0], [1, 2]),
        (&device, DType::U8),
    ));
    let mut next_code = unsigned8_rank_two(Tensor::full([1, 2], 255_u8, (&device, DType::U8)));
    let old_count = unsigned64_scalar(Tensor::from_data(
        burn::tensor::TensorData::new(vec![7_u64], [1]),
        (&device, DType::U64),
    ));
    let mut next_count = unsigned64_scalar(Tensor::from_data(
        burn::tensor::TensorData::new(vec![8_u64], [1]),
        (&device, DType::U64),
    ));
    // When: the SAME resident aggregate gates floating state/scales, q8 codes and root count.
    port.gate_state(&mut next_float, &old_float, &status)?;
    port.gate_state(&mut next_code, &old_code, &status)?;
    port.gate_state(&mut next_count, &old_count, &status)?;
    let data = Transaction::default()
        .register(next_float.binary32_rank_one()?)
        .register(next_code.unsigned8_rank_two()?)
        .register(next_count.unsigned64_scalar()?)
        .try_execute()?;
    // Then: keep is exact, including signed zero; no host flag was read before these writes.
    assert_eq!(
        data[0]
            .as_slice::<f32>()?
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>(),
        vec![(-0.0_f32).to_bits(), 2.0_f32.to_bits()]
    );
    assert_eq!(data[1].as_slice::<u8>()?, &[127, 0]);
    assert_eq!(data[2].as_slice::<u64>()?, &[7]);
    Ok(())
}
