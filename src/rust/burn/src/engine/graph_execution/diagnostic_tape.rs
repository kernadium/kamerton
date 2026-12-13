//! Opt-in resident handles for exact GRAPH-001 diagnostic activation stores.

use burn::tensor::{DType, Tensor};

#[derive(Debug)]
pub(crate) struct DiagnosticBlockTape {
    pub(crate) activation: Tensor<2>,
    pub(crate) gate_preactivation: Tensor<2>,
    pub(crate) residual_output: Tensor<2>,
}

#[derive(Debug)]
pub(crate) struct DiagnosticTape {
    pub(crate) blocks: Box<[DiagnosticBlockTape]>,
    pub(crate) final_activation: Tensor<2>,
}

impl DiagnosticTape {
    pub(crate) fn require_shapes(
        &self,
        batch: usize,
        model: usize,
        intermediate: usize,
        blocks: usize,
        storage_dtype: DType,
    ) -> bool {
        matches!(storage_dtype, DType::BF16 | DType::F32)
            && self.blocks.len() == blocks
            && matrix_matches(&self.final_activation, [batch, model], storage_dtype)
            && self.blocks.iter().all(|block| {
                matrix_matches(&block.activation, [batch, intermediate], storage_dtype)
                    && matrix_matches(
                        &block.gate_preactivation,
                        [batch, intermediate],
                        storage_dtype,
                    )
                    && matrix_matches(&block.residual_output, [batch, model], storage_dtype)
            })
    }
}

fn matrix_matches(tensor: &Tensor<2>, shape: [usize; 2], storage_dtype: DType) -> bool {
    tensor.dtype() == storage_dtype && tensor.dims() == shape
}
