//! Opt-in exact outputs needed to restore rust_burn's native primitive backward graph.
//!
//! Handles clone already-produced tensors only. No forward calculation, dtype conversion,
//! extra rounding or backward execution occurs when recording a cache.

use burn::tensor::Tensor;

use super::graph_forward::retained::RankedTensor;

#[derive(Debug, Default)]
pub(super) struct CacheTape {
    pub(super) records: Vec<(String, RankedTensor)>,
}

impl CacheTape {
    pub(super) fn matrix(&mut self, name: &str, tensor: &Tensor<2>) {
        self.records.push((
            name.to_owned(),
            RankedTensor::RankTwo(tensor.clone().without_autodiff()),
        ));
    }

    pub(super) fn vector(&mut self, name: &str, tensor: &Tensor<1>) {
        self.records.push((
            name.to_owned(),
            RankedTensor::RankOne(tensor.clone().without_autodiff()),
        ));
    }
}
