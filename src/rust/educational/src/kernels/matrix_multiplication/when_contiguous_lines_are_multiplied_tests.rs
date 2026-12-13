//! The dot product's contiguous-line route: which views offer a line, and that the route gives the
//! strided route's bits.

use std::error::Error;

use rstest::rstest;

use super::super::KernelStorage;
use super::matrix_multiplication;
use crate::data_type::{BFloat16, NormalizedLayoutTransform, Tensor, TensorViewError};
use kamerton_contracts::v1::TensorShape;

/// One [2, 3] view of the logical rows [1, 2, 3] and [4, 5, 6], the line requested from it, and
/// the expected borrow.
struct LineCase {
    case_id: &'static str,
    storage: &'static [f32],
    strides: [u64; 2],
    offset: u64,
    axis_order: [u8; 2],
    transform_axes: [u8; 2],
    axis: usize,
    fixed: u64,
    expected: Result<Option<&'static [f32]>, TensorViewError>,
}

const ROW_MAJOR: &[f32] = &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
const COLUMN_MAJOR: &[f32] = &[1.0, 4.0, 2.0, 5.0, 3.0, 6.0];

const LINE_CASES: [LineCase; 7] = [
    LineCase {
        case_id: "row_of_a_row_major_view",
        storage: ROW_MAJOR,
        strides: [3, 1],
        offset: 0,
        axis_order: [0, 1],
        transform_axes: [0, 1],
        axis: 1,
        fixed: 1,
        expected: Ok(Some(&[4.0, 5.0, 6.0])),
    },
    LineCase {
        case_id: "column_of_a_row_major_view",
        storage: ROW_MAJOR,
        strides: [3, 1],
        offset: 0,
        axis_order: [0, 1],
        transform_axes: [0, 1],
        axis: 0,
        fixed: 2,
        expected: Ok(None),
    },
    LineCase {
        case_id: "column_of_a_transposed_view",
        storage: COLUMN_MAJOR,
        strides: [1, 2],
        offset: 0,
        axis_order: [1, 0],
        transform_axes: [1, 0],
        axis: 0,
        fixed: 1,
        expected: Ok(Some(&[2.0, 5.0])),
    },
    LineCase {
        case_id: "row_of_a_transposed_view",
        storage: COLUMN_MAJOR,
        strides: [1, 2],
        offset: 0,
        axis_order: [1, 0],
        transform_axes: [1, 0],
        axis: 1,
        fixed: 0,
        expected: Ok(None),
    },
    LineCase {
        case_id: "row_of_an_offset_view",
        storage: &[99.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        strides: [3, 1],
        offset: 1,
        axis_order: [0, 1],
        transform_axes: [0, 1],
        axis: 1,
        fixed: 0,
        expected: Ok(Some(&[1.0, 2.0, 3.0])),
    },
    LineCase {
        case_id: "row_of_a_view_with_gaps_between_rows",
        storage: &[1.0, 2.0, 3.0, 99.0, 4.0, 5.0, 6.0],
        strides: [4, 1],
        offset: 0,
        axis_order: [0, 1],
        transform_axes: [0, 1],
        axis: 1,
        fixed: 1,
        expected: Ok(Some(&[4.0, 5.0, 6.0])),
    },
    LineCase {
        case_id: "row_past_the_last_row",
        storage: ROW_MAJOR,
        strides: [3, 1],
        offset: 0,
        axis_order: [0, 1],
        transform_axes: [0, 1],
        axis: 1,
        fixed: 2,
        expected: Err(TensorViewError::OutOfBounds),
    },
];

#[test]
fn should_borrow_a_line_only_when_its_elements_are_adjacent_in_storage()
-> Result<(), Box<dyn Error>> {
    for case in &LINE_CASES {
        // Given: one admitted [2, 3] view of the same logical values.
        let storage_extent = u64::try_from(case.storage.len())?;
        let storage = Tensor::new(case.storage.to_vec(), TensorShape::new(&[storage_extent])?)?;
        let view = storage.admit_view(
            TensorShape::new(&[2, 3])?,
            &case.strides,
            case.offset,
            &case.axis_order,
            NormalizedLayoutTransform::new(&case.transform_axes, &[1, 1])?,
        )?;

        // When: one line along an axis is requested.
        let line = view.contiguous_line(case.axis, case.fixed);

        // Then: a stride of one borrows the line in logical order; any other stride offers none.
        assert_eq!(line, case.expected, "{}", case.case_id);
    }
    Ok(())
}

#[rstest]
#[case::single_element(1, 1, 1)]
#[case::small(3, 5, 4)]
#[case::network_width(16, 768, 2)]
fn should_give_the_strided_bits_when_both_shared_axis_lines_are_contiguous(
    #[case] rows: u64,
    #[case] shared: u64,
    #[case] columns: u64,
) -> Result<(), Box<dyn Error>> {
    // Given: a matrix shape, with binary32 and bfloat16 value generators whose sums depend on the summation order.
    let shape = MatrixShape {
        rows,
        shared,
        columns,
    };

    // When: each pair is multiplied once with contiguous shared-axis lines (the input row and the
    // transposed weight row of the forward pass) and once with strided lines.
    let binary32 = both_layouts(shape, binary32_value)?;
    let bfloat16 = both_layouts(shape, bfloat16_value)?;

    // Then: both layouts give the same bits in both storage types.
    assert_eq!(
        bits(&binary32.contiguous, f32::to_bits),
        bits(&binary32.strided, f32::to_bits)
    );
    assert_eq!(
        bits(&bfloat16.contiguous, BFloat16::to_bits),
        bits(&bfloat16.strided, BFloat16::to_bits)
    );
    Ok(())
}

fn bits<Element: Copy, Bits>(values: &[Element], to_bits: fn(Element) -> Bits) -> Vec<Bits> {
    values.iter().copied().map(to_bits).collect()
}

#[derive(Clone, Copy)]
struct MatrixShape {
    rows: u64,
    shared: u64,
    columns: u64,
}

/// The results of one product computed with both operand layouts.
struct LayoutResults<Element> {
    contiguous: Vec<Element>,
    strided: Vec<Element>,
}

/// Multiplies `left[rows, shared] x right[shared, columns]` twice. The contiguous layout stores
/// the left operand row-major and the right one transposed; the strided layout stores the left
/// operand transposed and the right one row-major.
fn both_layouts<Element: KernelStorage>(
    shape: MatrixShape,
    value: fn(usize) -> Element,
) -> Result<LayoutResults<Element>, Box<dyn Error>> {
    let MatrixShape {
        rows,
        shared,
        columns,
    } = shape;
    let left: Vec<Element> = (0..usize::try_from(rows * shared)?).map(value).collect();
    let right_start = left.len();
    let right: Vec<Element> = (0..usize::try_from(shared * columns)?)
        .map(|index| value(right_start + index))
        .collect();
    let profile = Element::EXECUTION_PROFILE;

    let left_rows = Tensor::new(left.clone(), TensorShape::new(&[rows, shared])?)?;
    let right_columns = Tensor::new(
        transposed(&right, shared, columns)?,
        TensorShape::new(&[columns, shared])?,
    )?;
    let left_view = left_rows.view()?;
    let right_view = right_columns.view()?.transpose_rank_two()?;
    assert!(left_view.contiguous_line(1, 0)?.is_some());
    assert!(right_view.contiguous_line(0, 0)?.is_some());
    let contiguous = matrix_multiplication(&left_view, &right_view, profile)?;

    let left_columns = Tensor::new(
        transposed(&left, rows, shared)?,
        TensorShape::new(&[shared, rows])?,
    )?;
    let right_rows = Tensor::new(right, TensorShape::new(&[shared, columns])?)?;
    let strided = matrix_multiplication(
        &left_columns.view()?.transpose_rank_two()?,
        &right_rows.view()?,
        profile,
    )?;
    Ok(LayoutResults {
        contiguous: contiguous.result().values().to_vec(),
        strided: strided.result().values().to_vec(),
    })
}

/// Returns the row-major `[columns, rows]` transpose of row-major `[rows, columns]` values.
fn transposed<Element: Copy>(
    values: &[Element],
    rows: u64,
    columns: u64,
) -> Result<Vec<Element>, Box<dyn Error>> {
    let (rows, columns) = (usize::try_from(rows)?, usize::try_from(columns)?);
    Ok((0..columns)
        .flat_map(|column| (0..rows).map(move |row| values[row * columns + column]))
        .collect())
}

/// Finite binary32 values over three binades and both signs, so the order of the sum matters.
fn binary32_value(index: usize) -> f32 {
    let magnitude = 0.5 + (index * 7_919 % 1_997) as f32 / 64.0;
    let scale = [1.0, 1_024.0, 1.0 / 1_024.0][index % 3];
    if index.is_multiple_of(2) {
        magnitude * scale
    } else {
        -magnitude * scale
    }
}

/// Finite bfloat16 encodings over sixteen binades and both signs.
fn bfloat16_value(index: usize) -> BFloat16 {
    let sign = u16::from(!index.is_multiple_of(2)) << 15;
    let exponent = 120 + (index * 5 % 16) as u16;
    let fraction = (index * 37 % 128) as u16;
    BFloat16::from_bits(sign | (exponent << 7) | fraction)
}
