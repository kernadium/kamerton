//! Device-resident immutable optimizer-program constants.

use std::cell::OnceCell;

use burn::tensor::{DType, Tensor, TensorData};

/// Device views of the authenticated OPT-STATE-001 codebooks, uploaded at most once per context.
#[derive(Debug, Default)]
pub(crate) struct BurnOptimizerProgramCache {
    codebooks: OnceCell<(Tensor<1>, Tensor<1>)>,
}

impl BurnOptimizerProgramCache {
    pub(super) fn codebooks(
        &self,
        device: &burn::tensor::Device,
        signed: &[f32; 256],
        unsigned: &[f32; 256],
    ) -> (Tensor<1>, Tensor<1>) {
        let (signed, unsigned) = self
            .codebooks
            .get_or_init(|| (upload(device, signed), upload(device, unsigned)));
        (signed.clone(), unsigned.clone())
    }
}

fn upload(device: &burn::tensor::Device, values: &[f32; 256]) -> Tensor<1> {
    #[cfg(test)]
    crate::transfer_observation::host_upload();
    Tensor::from_data(
        TensorData::new(values.to_vec(), [values.len()]),
        (device, DType::F32),
    )
}
