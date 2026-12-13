//! Optional copies of the exact intermediate gradients already produced by ordinary reverse.

use crate::data_type::{BFloat16, Tensor};
use crate::kernels::KernelStorage;

#[derive(Debug)]
pub(in crate::engine) struct ReverseDiagnosticSignals<Element: KernelStorage> {
    pub(in crate::engine) neuron_gradients: Vec<Tensor<Element>>,
    pub(in crate::engine) layer_gradients: Vec<Tensor<Element>>,
    pub(in crate::engine) per_sample_losses: Vec<f32>,
}

impl<Element: KernelStorage> ReverseDiagnosticSignals<Element> {
    pub(in crate::engine) const fn new() -> Self {
        Self {
            neuron_gradients: Vec::new(),
            layer_gradients: Vec::new(),
            per_sample_losses: Vec::new(),
        }
    }

    pub(in crate::engine) fn canonicalize(&mut self) {
        self.neuron_gradients.reverse();
        self.layer_gradients.reverse();
    }
}

#[derive(Debug)]
pub(in crate::engine) enum RetainedReverseDiagnosticSignals {
    Binary32(ReverseDiagnosticSignals<f32>),
    BFloat16(ReverseDiagnosticSignals<BFloat16>),
}
