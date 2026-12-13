//! Architecture-selected output lanes, preserving the kernel's ascending products.

use crate::kernels::{
    KernelError, MatrixOperand, MatrixView, OutputLaneEvaluator, OutputLaneMechanism,
    OutputTileBuffer, PackedBFloat16Slice,
};
use kamerton_dtypes::BFloat16;
use pulp::{Simd, WithSimd};

mod blocked_gemm;
mod microkernel;
mod panel_pack;
#[cfg(test)]
mod when_panel_scratch_allocation_fails_tests;
#[cfg(test)]
mod when_portable_lanes_are_selected_tests;

#[cfg(test)]
use crate::kernels::OutputLaneArithmetic;

/// Pulp's checked architecture selection, including its explicitly observable scalar choice.
#[derive(Debug)]
pub struct PortableOutputLanes {
    architecture: pulp::Arch,
    lanes: usize,
}

impl Default for PortableOutputLanes {
    fn default() -> Self {
        Self::new()
    }
}

impl PortableOutputLanes {
    /// Selects supported x86, ARM or compile-target WASM operations; never relaxed SIMD.
    #[must_use]
    pub fn new() -> Self {
        let architecture = pulp::Arch::new();
        Self {
            lanes: architecture.dispatch(LaneCount),
            architecture,
        }
    }

    /// Reports the selected physical lane count; one means scalar, not SIMD evidence.
    #[must_use]
    pub const fn physical_lanes(&self) -> usize {
        self.lanes
    }
}

struct LaneCount;

impl WithSimd for LaneCount {
    type Output = usize;

    #[inline(always)]
    fn with_simd<Vector: Simd>(self, _vector: Vector) -> usize {
        Vector::F32_LANES
    }
}

impl OutputLaneEvaluator for PortableOutputLanes {
    fn mechanism(&self) -> OutputLaneMechanism {
        OutputLaneMechanism::Portable
    }

    fn lanes(&self) -> usize {
        self.lanes
    }

    fn packed_panel_width(&self) -> Option<usize> {
        Some(2 * self.lanes)
    }

    fn evaluate(
        &self,
        left: MatrixOperand<'_>,
        right: MatrixOperand<'_>,
        bias: Option<&[f32]>,
        first_row: usize,
        output: &mut OutputTileBuffer<'_, f32>,
    ) -> Result<(), KernelError> {
        self.architecture.dispatch(VectorJob {
            left,
            right,
            bias,
            first_row,
            output,
        })
    }

    fn evaluate_packed(
        &self,
        left: MatrixOperand<'_>,
        right_packed: PackedBFloat16Slice<'_>,
        right_fallback: MatrixView<'_, BFloat16>,
        bias: Option<&[f32]>,
        first_row: usize,
        output: &mut OutputTileBuffer<'_, f32>,
    ) -> Result<(), KernelError> {
        if right_packed.panel_width() != 2 * self.lanes {
            return self.evaluate(
                left,
                MatrixOperand::BFloat16(right_fallback),
                bias,
                first_row,
                output,
            );
        }
        self.architecture.dispatch(PackedVectorJob {
            left,
            right_packed,
            bias,
            first_row,
            output,
        })
    }
}

struct VectorJob<'work, 'output> {
    left: MatrixOperand<'work>,
    right: MatrixOperand<'work>,
    bias: Option<&'work [f32]>,
    first_row: usize,
    output: &'work mut OutputTileBuffer<'output, f32>,
}

impl WithSimd for VectorJob<'_, '_> {
    type Output = Result<(), KernelError>;

    #[inline(always)]
    fn with_simd<Vector: Simd>(self, vector: Vector) -> Result<(), KernelError> {
        match Vector::F32_LANES {
            1 => blocked_gemm::evaluate_blocked::<4, 1, _>(
                vector,
                self.left,
                self.right,
                self.bias,
                self.first_row,
                self.output,
            ),
            4 => blocked_gemm::evaluate_blocked::<4, 4, _>(
                vector,
                self.left,
                self.right,
                self.bias,
                self.first_row,
                self.output,
            ),
            8 => blocked_gemm::evaluate_blocked::<6, 8, _>(
                vector,
                self.left,
                self.right,
                self.bias,
                self.first_row,
                self.output,
            ),
            16 => blocked_gemm::evaluate_blocked::<8, 16, _>(
                vector,
                self.left,
                self.right,
                self.bias,
                self.first_row,
                self.output,
            ),
            _ => unreachable!("pinned pulp exposes only scalar/128/256/512-bit f32"),
        }
    }
}

struct PackedVectorJob<'work, 'output> {
    left: MatrixOperand<'work>,
    right_packed: PackedBFloat16Slice<'work>,
    bias: Option<&'work [f32]>,
    first_row: usize,
    output: &'work mut OutputTileBuffer<'output, f32>,
}

impl WithSimd for PackedVectorJob<'_, '_> {
    type Output = Result<(), KernelError>;

    #[inline(always)]
    fn with_simd<Vector: Simd>(self, vector: Vector) -> Result<(), KernelError> {
        match Vector::F32_LANES {
            1 => blocked_gemm::evaluate_packed_bf16::<4, 1, _>(
                vector,
                self.left,
                self.right_packed,
                self.bias,
                self.first_row,
                self.output,
            ),
            4 => blocked_gemm::evaluate_packed_bf16::<4, 4, _>(
                vector,
                self.left,
                self.right_packed,
                self.bias,
                self.first_row,
                self.output,
            ),
            8 => blocked_gemm::evaluate_packed_bf16::<6, 8, _>(
                vector,
                self.left,
                self.right_packed,
                self.bias,
                self.first_row,
                self.output,
            ),
            16 => blocked_gemm::evaluate_packed_bf16::<8, 16, _>(
                vector,
                self.left,
                self.right_packed,
                self.bias,
                self.first_row,
                self.output,
            ),
            _ => unreachable!("pinned pulp exposes only scalar/128/256/512-bit f32"),
        }
    }
}

#[cfg(test)]
struct VectorArithmetic<Vector>(Vector);

#[cfg(test)]
impl<const LANES: usize, Vector: Simd> OutputLaneArithmetic<LANES> for VectorArithmetic<Vector> {
    type Vector = Vector::f32s;

    #[inline(always)]
    fn zero(&self) -> Self::Vector {
        self.0.splat_f32s(0.0)
    }

    #[inline(always)]
    fn load(&self, values: &[f32; LANES]) -> Self::Vector {
        self.0.partial_load_f32s(values)
    }

    #[inline(always)]
    fn contiguous(&self, values: &[f32]) -> Self::Vector {
        self.0.partial_load_f32s(values)
    }

    #[inline(always)]
    fn accumulate_product(
        &self,
        scale: f32,
        strip: Self::Vector,
        sum: Self::Vector,
        _active: usize,
    ) -> Self::Vector {
        microkernel::fma_f32s(self.0, self.0.splat_f32s(scale), strip, sum)
    }

    #[inline(always)]
    fn values(&self, vector: Self::Vector) -> [f32; LANES] {
        let mut values = [0.0; LANES];
        self.0.partial_store_f32s(&mut values, vector);
        values
    }
}
