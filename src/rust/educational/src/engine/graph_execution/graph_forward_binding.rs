//! One shared numerical forward path with explicitly optional native cache recording.

use super::super::ActivationCache;
use crate::data_type::{Tensor, TensorView};
use crate::kernels::{
    ActivationCacheInvocation, DenseForwardResult, EducationalExecutionProfile, KernelStorage,
    MatrixMultiplicationResult, OperatorError, RmsNormForwardResult, dense_forward,
    dense_forward_raw, matrix_multiplication, rms_norm_forward, rms_norm_forward_raw,
    swiglu_forward, swiglu_forward_raw,
};

pub(in crate::engine) struct ForwardBinding<'binding> {
    pub(in crate::engine) generation_id: &'binding str,
    pub(in crate::engine) batch_identity: &'binding str,
    pub(in crate::engine) profile: EducationalExecutionProfile,
    pub(in crate::engine) activation_cache: Option<&'binding mut ActivationCache>,
    /// Successful matrix and dense projections, counted when each kernel returns.
    pub(in crate::engine) completed_projections: u64,
}

impl ForwardBinding<'_> {
    pub(in crate::engine) fn project<Element: KernelStorage>(
        &mut self,
        input: &Tensor<Element>,
        weight: &Tensor<Element>,
    ) -> Result<MatrixMultiplicationResult<Element>, OperatorError> {
        let input = input
            .view()
            .map_err(|_| OperatorError::UnsupportedViewOrDType)?;
        let transposed_weight = weight
            .view()
            .and_then(|view| view.transpose_rank_two())
            .map_err(|_| OperatorError::UnsupportedViewOrDType)?;
        let result = matrix_multiplication(&input, &transposed_weight, self.profile)?;
        self.completed_projection()?;
        Ok(result)
    }

    fn completed_projection(&mut self) -> Result<(), OperatorError> {
        self.completed_projections = self
            .completed_projections
            .checked_add(1)
            .ok_or(OperatorError::ExtentOverflow)?;
        Ok(())
    }

    fn invocation<'call>(
        &'call mut self,
        identity: &'call str,
    ) -> Option<ActivationCacheInvocation<'call, ActivationCache>> {
        self.activation_cache.as_deref_mut().map(|cache| {
            ActivationCacheInvocation::new(cache, self.generation_id, self.batch_identity, identity)
        })
    }

    pub(in crate::engine) fn normalize<Element: KernelStorage>(
        &mut self,
        input: &TensorView<'_, Element>,
        scale: &TensorView<'_, Element>,
        epsilon: f64,
        identity: &str,
    ) -> Result<RmsNormForwardResult<Element>, OperatorError> {
        let profile = self.profile;
        match self.invocation(identity) {
            Some(invocation) => rms_norm_forward(input, scale, epsilon, invocation, profile),
            None => rms_norm_forward_raw(input, scale, epsilon, profile),
        }
    }

    pub(in crate::engine) fn swiglu<Element: KernelStorage>(
        &mut self,
        up: &TensorView<'_, Element>,
        gate: &TensorView<'_, Element>,
        identity: &str,
    ) -> Result<Tensor<Element>, OperatorError> {
        let profile = self.profile;
        match self.invocation(identity) {
            Some(invocation) => swiglu_forward(up, gate, invocation, profile),
            None => swiglu_forward_raw(up, gate, profile),
        }
    }

    pub(in crate::engine) fn dense<Element: KernelStorage>(
        &mut self,
        input: &TensorView<'_, Element>,
        weight: &TensorView<'_, Element>,
        bias: &TensorView<'_, Element>,
    ) -> Result<DenseForwardResult<Element>, OperatorError> {
        let profile = self.profile;
        let result = match self.invocation("output_projection") {
            Some(invocation) => dense_forward(input, weight, bias, invocation, profile),
            None => dense_forward_raw(input, weight, bias, profile),
        }?;
        self.completed_projection()?;
        Ok(result)
    }
}
