//! Reconstruction of the original RMS primitive sequence, not a fused RMS adjoint.

use burn::tensor::{DType, Tensor};

use super::{ActivationCacheError, Restorer};
use crate::engine::cached_primitives::{BinaryKind, UnaryKind, restore_binary, restore_unary};

impl Restorer<'_> {
    pub(super) fn normalization(
        &mut self,
        residual: Tensor<2>,
        prefix: &str,
        parameter: &str,
    ) -> Result<Tensor<2>, ActivationCacheError> {
        // y = store(widen(x) * rsqrt(mean(x*x) + epsilon) * widen(store(scale))).
        // Restore the original primitive adjoints and aliases; execute no forward arithmetic.
        let width = self.dimensions.model_width;
        let scale = self.parameter_vector(parameter, width)?;
        let _compute_scale = self.vector(
            &format!("{prefix}.compute_scale"),
            width,
            DType::from(self.engine.compute_dtype()),
        )?;
        let wide_scale = self.vector(&format!("{prefix}.compute_scale_wide"), width, DType::F32)?;
        let wide_scale = restore_unary(scale, wide_scale, UnaryKind::ParameterRoundIn);
        let wide_input = self.matrix(&format!("{prefix}.wide_input"), width, DType::F32)?;
        let wide_input = restore_unary(residual, wide_input, UnaryKind::Cast);
        let squared = self.matrix(&format!("{prefix}.squared"), width, DType::F32)?;
        // Burn square is float_powi_scalar(...,2), which dispatches Mul(input,input).
        let squared = restore_binary(
            wide_input.clone(),
            wide_input.clone(),
            squared,
            BinaryKind::Multiply,
        );
        let mean_square = self.matrix(&format!("{prefix}.mean_square"), 1, DType::F32)?;
        let mean_square = restore_unary(squared, mean_square, UnaryKind::MeanRows);
        let shifted = self.matrix(&format!("{prefix}.shifted"), 1, DType::F32)?;
        let shifted = restore_unary(mean_square, shifted, UnaryKind::AddScalar);
        let root = self.matrix(&format!("{prefix}.root"), 1, DType::F32)?;
        let root = restore_unary(shifted, root, UnaryKind::Sqrt);
        let inverse = self.matrix(&format!("{prefix}.inverse_root_mean_square"), 1, DType::F32)?;
        let inverse = restore_unary(root, inverse, UnaryKind::Recip);
        let scaled = self.matrix(&format!("{prefix}.scaled"), width, DType::F32)?;
        let scaled = restore_binary(wide_input, inverse, scaled, BinaryKind::Multiply);
        let normalized_wide =
            self.matrix(&format!("{prefix}.normalized_wide"), width, DType::F32)?;
        let normalized_wide = restore_binary(
            scaled,
            wide_scale.unsqueeze::<2>(),
            normalized_wide,
            BinaryKind::Multiply,
        );
        let normalized = self.matrix(
            &format!("{prefix}.normalized"),
            width,
            DType::from(self.engine.compute_dtype()),
        )?;
        Ok(restore_unary(normalized_wide, normalized, UnaryKind::Cast))
    }
}
