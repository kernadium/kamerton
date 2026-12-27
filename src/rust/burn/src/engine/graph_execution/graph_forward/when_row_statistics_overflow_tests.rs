//! Finite rows whose squares overflow: the inverse of an infinite root is zero, so without a
//! refusal such a row would leave the pass as zeros that look like an ordinary result.

use std::error::Error;

use burn::tensor::{BoolStore, DType};
use kamerton_configuration::{LossIdentity, ParameterShapePlan, WorkloadConfiguration};
use rstest::rstest;

use super::super::prediction::{BurnResidentPredictionError, BurnResidentPredictionOwner};
use super::super::registry::HostParameter;
use super::super::{BurnGraphTarget, BurnParameterRegistry, RankedTensor, backward};
use super::*;
use crate::BurnGraphError;

/// 2^100 is finite in BF16 and in FP32, and its square is above the largest value of both.
const LARGE: f32 = 1.267_650_6e30;
/// The second row overflows; the zeros of the first one stay finite in every configuration here.
const REFUSED_ROW: usize = 1;
const ORDINARY_INPUT: [f32; 4] = [0.0, 0.0, 0.75, -0.5];
const LARGE_INPUT: [f32; 4] = [0.0, 0.0, LARGE, LARGE];

type EngineFixture = fn() -> Result<InitializedBurnEngine, Box<dyn Error>>;

#[cfg(feature = "cpu")]
fn cpu_bf16() -> Result<InitializedBurnEngine, Box<dyn Error>> {
    cpu_engine("bf16")
}

#[cfg(feature = "cpu")]
fn cpu_fp32() -> Result<InitializedBurnEngine, Box<dyn Error>> {
    cpu_engine("fp32")
}

#[cfg(feature = "cpu")]
fn cpu_engine(dtype: &str) -> Result<InitializedBurnEngine, Box<dyn Error>> {
    let configuration = super::super::when_cpu_graph_is_executed_tests::configuration(
        dtype,
        false,
        LossIdentity::MeanSquaredError,
    )?;
    Ok(super::super::initialize_cpu_unregistered(
        &configuration,
        &crate::test_support::initialization_input(7)?,
    )?)
}

#[cfg(feature = "rocm")]
fn rocm_bf16() -> Result<InitializedBurnEngine, Box<dyn Error>> {
    Ok(super::super::initialize_rocm_unregistered(
        &crate::test_support::configuration_with_loss(false, LossIdentity::MeanSquaredError)?,
        &crate::test_support::initialization_input(7)?,
        0,
    )?)
}

/// The place whose normalization is the first to meet a row that is too large to be squared.
#[derive(Clone, Copy, Debug)]
enum LargeRow {
    /// The input row itself, which the input projection hands to the first block.
    OfTheInput,
    /// What the block with this number adds to an ordinary row.
    OfBlock(usize),
}

impl LargeRow {
    fn input(self) -> [f32; 4] {
        match self {
            Self::OfTheInput => LARGE_INPUT,
            Self::OfBlock(_) => ORDINARY_INPUT,
        }
    }

    fn plant(self, engine: &mut InitializedBurnEngine) -> Result<(), Box<dyn Error>> {
        match self {
            Self::OfTheInput => Ok(()),
            Self::OfBlock(block) => edit_parameter(
                engine,
                &format!("blocks.{block:08}.down_projection.weight"),
                |weight| weight.fill(LARGE),
            ),
        }
    }
}

/// Uploads the parameters again after an edit of the values of the named one.
pub(in crate::engine) fn edit_parameter(
    engine: &mut InitializedBurnEngine,
    canonical_name: &str,
    edit: impl Fn(&mut [f32]),
) -> Result<(), Box<dyn Error>> {
    let plan = ParameterShapePlan::new(&engine.model_configuration);
    let mut parameters = Vec::new();
    for ordinal in 0..plan.parameter_count() {
        let descriptor = plan.descriptor(ordinal)?;
        let entry = engine
            .parameter_registry
            .get(descriptor.canonical_name())
            .ok_or("missing parameter")?;
        let tensor = match (entry.rank_one_tensor(), entry.rank_two_tensor()) {
            (Some(vector), _) => RankedTensor::RankOne(vector.clone()),
            (None, Some(matrix)) => RankedTensor::RankTwo(matrix.clone()),
            (None, None) => return Err("unsupported parameter rank".into()),
        };
        let data = tensor
            .without_tape()
            .register(Transaction::default())
            .execute();
        let mut values = data[0].as_slice::<f32>()?.to_vec();
        if descriptor.canonical_name() == canonical_name {
            edit(&mut values);
        }
        parameters.push(HostParameter::new(descriptor, values)?);
    }
    engine.parameter_registry = BurnParameterRegistry::upload(&engine.device, parameters)?;
    Ok(())
}

fn is_refusal_of_the_large_row(error: &BurnGraphForwardError) -> bool {
    matches!(
        error,
        BurnGraphForwardError::Graph {
            source: BurnGraphError::NonFiniteMaterialized {
                stage: BurnGraphStage::RmsRootArgument,
                index: REFUSED_ROW,
            },
        }
    )
}

#[rstest]
#[cfg_attr(feature = "cpu", case::cpu_bf16_input(cpu_bf16, LargeRow::OfTheInput))]
#[cfg_attr(feature = "cpu", case::cpu_bf16_block(cpu_bf16, LargeRow::OfBlock(0)))]
#[cfg_attr(
    feature = "cpu",
    case::cpu_bf16_last_block(cpu_bf16, LargeRow::OfBlock(1))
)]
#[cfg_attr(feature = "cpu", case::cpu_fp32_input(cpu_fp32, LargeRow::OfTheInput))]
#[cfg_attr(feature = "cpu", case::cpu_fp32_block(cpu_fp32, LargeRow::OfBlock(0)))]
#[cfg_attr(
    feature = "cpu",
    case::cpu_fp32_last_block(cpu_fp32, LargeRow::OfBlock(1))
)]
#[cfg_attr(
    feature = "rocm",
    case::rocm_bf16_input(rocm_bf16, LargeRow::OfTheInput)
)]
#[cfg_attr(
    feature = "rocm",
    case::rocm_bf16_block(rocm_bf16, LargeRow::OfBlock(0))
)]
#[cfg_attr(
    feature = "rocm",
    case::rocm_bf16_last_block(rocm_bf16, LargeRow::OfBlock(1))
)]
fn should_refuse_the_row_and_keep_the_live_pass_when_its_squares_overflow(
    #[case] fixture: EngineFixture,
    #[case] large_row: LargeRow,
    #[values(
        forward,
        forward_with_diagnostic_retention,
        forward_with_cache_retention
    )]
    evaluate: Evaluation,
) -> Result<(), Box<dyn Error>> {
    // Given: a two-block model in which one place meets the large row, and a live pass of zeros.
    let mut engine = fixture()?;
    large_row.plant(&mut engine)?;
    let shape = TensorShape::new(&[2, 2])?;
    let live = forward(&mut engine, &shape, &[0.0; 4], "live")?;

    // When: a pass runs whose second row is finite and whose squares are not.
    let observed = evaluate(&mut engine, &shape, &large_row.input(), "large-row");

    // Then: the refusal names the statistic and the row, and the live pass can still be reversed.
    let refusal = observed.err().ok_or("the row of zeros was published")?;
    assert!(is_refusal_of_the_large_row(&refusal), "{refusal}");
    let target = BurnGraphTarget::MeanSquaredError {
        shape: &shape,
        values: &[0.5; 4],
    };
    backward(&mut engine, &live, &target, "live")?;
    Ok(())
}

/// The square of 2^64 is 2^128, the first power of two above the FP32 range.
const FIRST_REFUSED_BITS: u32 = 0x5F80_0000;

#[rstest]
#[cfg_attr(feature = "cpu", case::cpu_bf16(cpu_bf16, 0x5F7F_0000))]
#[cfg_attr(feature = "cpu", case::cpu_fp32(cpu_fp32, 0x5F7F_FFFF))]
#[cfg_attr(feature = "rocm", case::rocm_bf16(rocm_bf16, 0x5F7F_0000))]
fn should_accept_the_largest_row_that_can_be_squared_when_the_next_one_is_refused(
    #[case] fixture: EngineFixture,
    #[case] last_accepted_bits: u32,
) -> Result<(), Box<dyn Error>> {
    // Given: a model whose input projection hands the input on, and the two neighbours in its
    // storage type between which the square leaves the FP32 range.
    let mut engine = fixture()?;
    edit_parameter(&mut engine, "input_projection.weight", |weight| {
        weight.copy_from_slice(&[1.0, 0.0, 0.0, 1.0]);
    })?;
    let shape = TensorShape::new(&[2, 2])?;
    let mut predict = |value: f32| {
        forward(&mut engine, &shape, &[0.0, 0.0, value, 0.0], "border")
            .map(|result| result.output_values().to_vec())
    };
    let last_accepted = f32::from_bits(last_accepted_bits);

    // When: both of them are predicted, and the smaller one also after a division by 2^20.
    let accepted = predict(last_accepted)?;
    let scaled = predict(last_accepted / 1_048_576.0)?;
    let refused = predict(f32::from_bits(FIRST_REFUSED_BITS));

    // Then: a normalization does not depend on the scale of a large row, so the last accepted row
    // has the bits of the scaled one, which is far from any overflow. The next one is refused.
    let bits = |values: &[f32]| {
        values
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>()
    };
    assert!(
        accepted[2..].iter().all(|value| *value != 0.0),
        "{accepted:?}"
    );
    assert_eq!(bits(&accepted), bits(&scaled));
    assert!(
        matches!(&refused, Err(refusal) if is_refusal_of_the_large_row(refusal)),
        "{refused:?}"
    );
    Ok(())
}

/// What keeps the truth values of two rows from calling both rows finite.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Fault {
    SecondRow,
    MissingRow,
    Encoding,
}

fn fault(refusal: &BurnGraphError) -> Option<Fault> {
    match refusal {
        BurnGraphError::NonFiniteMaterialized { index: 1, .. } => Some(Fault::SecondRow),
        BurnGraphError::TensorElementCountMismatch {
            expected: 2,
            actual: 1,
            ..
        } => Some(Fault::MissingRow),
        BurnGraphError::TensorRead { .. } => Some(Fault::Encoding),
        _ => None,
    }
}

#[rstest]
#[case::second_row(TensorData::new(vec![true, false], [2, 1]), Fault::SecondRow)]
#[case::missing_row(TensorData::new(vec![true], [1, 1]), Fault::MissingRow)]
#[case::numbers(TensorData::new(vec![1.0_f32, 1.0], [2, 1]), Fault::Encoding)]
#[case::word_two(
    TensorData::from_bytes_vec(vec![1, 2], [2, 1], DType::Bool(BoolStore::U8)),
    Fault::Encoding
)]
fn should_refuse_the_rows_when_the_device_does_not_call_each_of_them_finite(
    #[case] finite_rows: TensorData,
    #[case] expected: Fault,
) -> Result<(), Box<dyn Error>> {
    // Given: a statistic of two rows and what the device says about them.
    let stage = BurnGraphStage::RmsRootArgument;

    // When: this answer is read, and then one that calls both rows finite.
    let observed = require_finite_rows(&finite_rows, stage, 2);
    let both_finite = require_finite_rows(&TensorData::new(vec![true; 2], [2, 1]), stage, 2);

    // Then: only the second one lets the pass continue.
    let refusal = observed.err().ok_or("the rows were accepted")?;
    assert_eq!(fault(&refusal), Some(expected), "{refusal}");
    assert_eq!(both_finite, Ok(()));
    Ok(())
}

type Evaluation = fn(
    &mut InitializedBurnEngine,
    &TensorShape,
    &[f32],
    &str,
) -> Result<BurnGraphForwardResult, BurnGraphForwardError>;

#[rstest]
#[cfg_attr(feature = "cpu", case::cpu_bf16_input(cpu_bf16, LargeRow::OfTheInput))]
#[cfg_attr(
    feature = "cpu",
    case::cpu_bf16_last_block(cpu_bf16, LargeRow::OfBlock(1))
)]
#[cfg_attr(feature = "cpu", case::cpu_fp32_input(cpu_fp32, LargeRow::OfTheInput))]
#[cfg_attr(
    feature = "cpu",
    case::cpu_fp32_last_block(cpu_fp32, LargeRow::OfBlock(1))
)]
#[cfg_attr(
    feature = "rocm",
    case::rocm_bf16_input(rocm_bf16, LargeRow::OfTheInput)
)]
#[cfg_attr(
    feature = "rocm",
    case::rocm_bf16_last_block(rocm_bf16, LargeRow::OfBlock(1))
)]
fn should_refuse_the_prediction_and_serve_the_next_one_when_the_squares_of_a_row_overflow(
    #[case] fixture: EngineFixture,
    #[case] large_row: LargeRow,
) -> Result<(), Box<dyn Error>> {
    // Given: a loaded prediction owner with prepared parameters.
    let mut engine = fixture()?;
    large_row.plant(&mut engine)?;
    engine.workload_configuration = Some(WorkloadConfiguration::new(2, None)?);
    let mut owner = BurnResidentPredictionOwner::new(engine)?;
    let shape = TensorShape::new(&[2, 2])?;

    // When: it predicts a batch with the large row and then a batch without it.
    let observed = owner.predict(&shape, &large_row.input(), "large-row");
    let counted = owner.completed_forward_count();
    let next = owner.predict(&shape, &[0.0; 4], "zeros")?;

    // Then: only the first one is refused and not counted.
    assert!(
        matches!(
            &observed,
            Err(BurnResidentPredictionError::Graph(refusal)) if is_refusal_of_the_large_row(refusal)
        ),
        "{observed:?}"
    );
    assert_eq!(counted, 0);
    assert_eq!(next.output_values(), [0.0; 4]);
    Ok(())
}
