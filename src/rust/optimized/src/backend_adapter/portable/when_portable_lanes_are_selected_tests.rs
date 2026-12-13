//! Independent product-sum oracle, addressing, tails and explicit scalar selection.

use super::*;
use crate::kernels::{MatrixElement, MatrixLayout, MatrixView};
use kamerton_dtypes::BFloat16;
use rstest::rstest;

#[rstest]
#[case::detected_binary32(false, false)]
#[case::detected_bfloat16(false, true)]
#[case::scalar_binary32(true, false)]
#[case::scalar_bfloat16(true, true)]
fn should_preserve_target_rounding_when_selected_lanes_cross_strided_tails(
    #[case] scalar: bool,
    #[case] bfloat16: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    // Given: transposed right storage, offset rows, full-register and partial-register outputs.
    let lanes = if scalar {
        PortableOutputLanes {
            architecture: pulp::Arch::Scalar,
            lanes: 1,
        }
    } else {
        PortableOutputLanes::new()
    };
    assert!(matches!(lanes.physical_lanes(), 1 | 4 | 8 | 16));
    let left = [1.000_000_1_f32, -1.0, 0.25, 0.5];
    let right: Vec<f32> = (0..17)
        .flat_map(|column| [0.999_999_9, 1.0, column as f32 / 8.0, -0.5])
        .collect();
    let narrow_left = bfloat16_values(&left);
    let narrow_right = bfloat16_values(&right);
    let left_layout = MatrixLayout {
        rows: 1,
        columns: 4,
        row_stride: 4,
        column_stride: 1,
        offset: 0,
    };
    let right_layout = MatrixLayout {
        rows: 17,
        ..left_layout
    };
    let (left_operand, right_operand) = if bfloat16 {
        (
            MatrixOperand::BFloat16(MatrixView::new(&narrow_left, left_layout)?),
            MatrixOperand::BFloat16(MatrixView::new(&narrow_right, right_layout)?.transpose()),
        )
    } else {
        (
            MatrixOperand::Binary32(MatrixView::new(&left, left_layout)?),
            MatrixOperand::Binary32(MatrixView::new(&right, right_layout)?.transpose()),
        )
    };
    // When: the actual selected backend evaluates the logical outputs twice.
    let mut observed = [0.0; 17];
    lanes.evaluate(
        left_operand,
        right_operand,
        None,
        0,
        &mut OutputTileBuffer::Contiguous(&mut observed),
    )?;
    let mut repeated = [0.0; 17];
    lanes.evaluate(
        left_operand,
        right_operand,
        None,
        0,
        &mut OutputTileBuffer::Contiguous(&mut repeated),
    )?;
    // Then: each lane equals a separately addressed, ascending-K scalar oracle bit for bit.
    assert_eq!(observed.map(f32::to_bits), repeated.map(f32::to_bits));
    for (column, observed) in observed.iter().enumerate() {
        let mut expected = 0.0_f32;
        for term in 0..4 {
            let (left, right) = if bfloat16 {
                (
                    narrow_left[term].binary32(),
                    narrow_right[column * 4 + term].binary32(),
                )
            } else {
                (left[term], right[column * 4 + term])
            };
            expected = if cfg!(target_arch = "wasm32") {
                left * right + expected
            } else {
                left.mul_add(right, expected)
            };
        }
        assert_eq!(observed.to_bits(), expected.to_bits(), "column {column}");
    }
    Ok(())
}

#[test]
fn should_observe_target_rounding_when_product_cancellation_discriminates() {
    // Given: binary32 values whose fused product-sum differs from separate multiply/add.
    let arithmetic = VectorArithmetic(pulp::Scalar);
    let scale = f32::from_bits(0x3f80_0001);
    let strip = f32::from_bits(0x3f7f_fffe);
    // When: the same generic portable arithmetic body evaluates the cancellation.
    let actual = <VectorArithmetic<pulp::Scalar> as OutputLaneArithmetic<1>>::accumulate_product(
        &arithmetic,
        scale,
        strip,
        -1.0,
        1,
    );
    // Then: the exact product minus one is -2^-46; rounding the product first gives zero.
    let expected = if cfg!(target_arch = "wasm32") {
        0.0
    } else {
        -f32::EPSILON.powi(2)
    };
    assert_eq!(actual.to_bits(), expected.to_bits());
}

fn bfloat16_values(values: &[f32]) -> Vec<BFloat16> {
    values
        .iter()
        .map(|value| {
            BFloat16::from_bits(kamerton_dtypes::direct_round_binary64_to_bfloat16_bits(
                f64::from(*value),
            ))
        })
        .collect()
}

pub(super) fn portable_exec(
    portable_lanes: &std::sync::Arc<PortableOutputLanes>,
    workers: usize,
) -> Result<crate::kernels::MatrixProductExecution, Box<dyn std::error::Error>> {
    let executor: Option<std::sync::Arc<dyn crate::kernels::PartitionExecutor>> = if workers > 1 {
        Some(std::sync::Arc::new(
            crate::backend_adapter::PersistentWorkerPool::new(workers)?,
        ))
    } else {
        None
    };
    Ok(crate::kernels::MatrixProductExecution {
        workers,
        minimum_work_per_worker: 1,
        executor,
        output_lanes: Some(portable_lanes.clone()),
        completed_products: None,
    })
}

pub(super) fn raw_bits(values: &[f32]) -> Vec<u32> {
    values.iter().copied().map(f32::to_bits).collect()
}

pub(super) fn synthetic_packed_inputs(
    rows: usize,
    terms: usize,
    columns: usize,
) -> (Vec<BFloat16>, Vec<BFloat16>, Vec<f32>) {
    let left_raw: Vec<f32> = (0..rows * terms)
        .map(|i| ((i * 17 + 3) % 97) as f32 / 64.0 - 0.75)
        .collect();
    let weights_raw: Vec<f32> = (0..columns * terms)
        .map(|i| ((i * 31 + 7) % 89) as f32 / 64.0 - 0.7)
        .collect();
    let bias: Vec<f32> = (0..columns)
        .map(|i| ((i * 13 + 5) % 41) as f32 / 32.0 - 0.6)
        .collect();
    (
        bfloat16_values(&left_raw),
        bfloat16_values(&weights_raw),
        bias,
    )
}

pub(super) fn dense_view(
    values: &[BFloat16],
    rows: usize,
    columns: usize,
) -> Result<MatrixView<'_, BFloat16>, KernelError> {
    MatrixView::new(
        values,
        MatrixLayout {
            rows,
            columns,
            row_stride: columns,
            column_stride: 1,
            offset: 0,
        },
    )
}

#[rstest]
#[case::b1_single_col_multi_kc(1, 300, 1)]
#[case::b1_odd_tail_multi_kc(1, 513, 33)]
#[case::b1_over_nc_multi_kc(1, 513, 129)]
#[case::small_m_sub_tile(7, 300, 31)]
#[case::just_over_mr_over_nr(9, 513, 33)]
#[case::over_mc_nc_kc(97, 300, 129)]
fn should_match_scalar_bits_when_packed_and_blocked_gemm_cross_cache_and_tail_boundaries(
    #[case] rows: usize,
    #[case] terms: usize,
    #[case] columns: usize,
) -> Result<(), Box<dyn std::error::Error>> {
    // Given: varied BF16 operands and bias crossing MC=96, KC=256, NC=128, and micro-tile tails.
    let (left_bf16, weights_bf16, bias) = synthetic_packed_inputs(rows, terms, columns);
    let left_view = dense_view(&left_bf16, rows, terms)?;
    let weight_view = dense_view(&weights_bf16, columns, terms)?;
    let right_view = weight_view.transpose();
    let scalar_exec = crate::kernels::MatrixProductExecution {
        workers: 1,
        minimum_work_per_worker: 1,
        executor: None,
        output_lanes: Some(std::sync::Arc::new(crate::kernels::ScalarOutputLanes)),
        completed_products: None,
    };
    let lanes = std::sync::Arc::new(PortableOutputLanes::new());
    let width = lanes.packed_panel_width().ok_or("missing packed width")?;
    let (exec_1, exec_4, exec_16) = (
        portable_exec(&lanes, 1)?,
        portable_exec(&lanes, 4)?,
        portable_exec(&lanes, 16)?,
    );
    let packed = crate::kernels::PackedBFloat16Panel::pack_transposed(weight_view, width, &exec_4)?;

    // When: scalar oracle, unpacked blocked portable GEMM, and packed GEMM run at 1/4/16 workers.
    let expected = crate::kernels::matrix_product::<{ crate::kernels::SCALAR_OUTPUT_LANES }>(
        left_view,
        right_view,
        Some(&bias),
        scalar_exec,
    )?;
    let blocked_1 = crate::kernels::matrix_product::<{ crate::kernels::SCALAR_OUTPUT_LANES }>(
        left_view,
        right_view,
        Some(&bias),
        exec_1.clone(),
    )?;
    let packed_1 = crate::kernels::matrix_product_packed::<{ crate::kernels::SCALAR_OUTPUT_LANES }>(
        left_view,
        right_view,
        Some(&packed),
        Some(&bias),
        exec_1,
    )?;
    let packed_4 = crate::kernels::matrix_product_packed::<{ crate::kernels::SCALAR_OUTPUT_LANES }>(
        left_view,
        right_view,
        Some(&packed),
        Some(&bias),
        exec_4,
    )?;
    let mut packed_16 = vec![f32::NAN; rows * columns];
    crate::kernels::matrix_product_packed_into::<{ crate::kernels::SCALAR_OUTPUT_LANES }>(
        left_view,
        right_view,
        Some(&packed),
        Some(&bias),
        exec_16,
        &mut packed_16,
    )?;

    // Then: every raw IEEE-754 output bit agrees across scalar, blocked, packed, and 1/4/16 workers.
    let expected_bits = raw_bits(&expected);
    assert_eq!(raw_bits(&blocked_1), expected_bits);
    assert_eq!(raw_bits(&packed_1), expected_bits);
    assert_eq!(raw_bits(&packed_4), expected_bits);
    assert_eq!(raw_bits(&packed_16), expected_bits);
    Ok(())
}
