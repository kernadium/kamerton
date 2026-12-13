//! Consumer-owned activation-cache port used by authenticated kernel wrappers.

/// Sealing support for the engine-owned activation-cache implementation.
pub(crate) mod sealed {
    use crate::data_type::TensorView;

    use super::super::super::{KernelStorage, OperatorError};

    /// Crate-private semantic port implemented only by the engine-owned activation cache.
    pub trait Sealed {
        /// Records the input retained by one successful dense forward invocation.
        fn record_dense<Element: KernelStorage>(
            &mut self,
            parameter_generation_id: &str,
            batch_identity: &str,
            invocation_identity: &str,
            input: &TensorView<'_, Element>,
        ) -> Result<(), OperatorError>;

        /// Consumes the exact input retained by one matching dense forward invocation.
        fn consume_dense<Element: KernelStorage>(
            &mut self,
            parameter_generation_id: &str,
            batch_identity: &str,
            invocation_identity: &str,
            input: &TensorView<'_, Element>,
        ) -> Result<(), OperatorError>;

        /// Records the prediction and target retained by one mean-squared-error forward call.
        fn record_mean_squared_error<Element: KernelStorage>(
            &mut self,
            parameter_generation_id: &str,
            batch_identity: &str,
            invocation_identity: &str,
            prediction: &TensorView<'_, Element>,
            target: &TensorView<'_, Element>,
        ) -> Result<(), OperatorError>;

        /// Consumes the exact prediction and target retained by the matching forward call.
        fn consume_mean_squared_error<Element: KernelStorage>(
            &mut self,
            parameter_generation_id: &str,
            batch_identity: &str,
            invocation_identity: &str,
            prediction: &TensorView<'_, Element>,
            target: &TensorView<'_, Element>,
        ) -> Result<(), OperatorError>;

        /// Records the probabilities produced by one softmax-cross-entropy forward call.
        fn record_softmax_cross_entropy(
            &mut self,
            parameter_generation_id: &str,
            batch_identity: &str,
            invocation_identity: &str,
            softmax_probability: &TensorView<'_, f32>,
        ) -> Result<(), OperatorError>;

        /// Consumes the exact probabilities retained by the matching forward call.
        fn consume_softmax_cross_entropy(
            &mut self,
            parameter_generation_id: &str,
            batch_identity: &str,
            invocation_identity: &str,
            softmax_probability: &TensorView<'_, f32>,
        ) -> Result<(), OperatorError>;

        /// Records the retained values produced or borrowed by one RMSNorm forward invocation.
        fn record_rms_norm<Element: KernelStorage>(
            &mut self,
            parameter_generation_id: &str,
            batch_identity: &str,
            invocation_identity: &str,
            residual_stream: &TensorView<'_, Element>,
            normalization_scale: &TensorView<'_, Element>,
            inverse_root_mean_square: &TensorView<'_, f32>,
        ) -> Result<(), OperatorError>;

        /// Consumes the exact retained values from one matching RMSNorm forward invocation.
        fn consume_rms_norm<Element: KernelStorage>(
            &mut self,
            parameter_generation_id: &str,
            batch_identity: &str,
            invocation_identity: &str,
            residual_stream: &TensorView<'_, Element>,
            normalization_scale: &TensorView<'_, Element>,
            inverse_root_mean_square: &TensorView<'_, f32>,
        ) -> Result<(), OperatorError>;

        /// Records the gate projection retained by one successful SiLU forward invocation.
        fn record_silu<Element: KernelStorage>(
            &mut self,
            parameter_generation_id: &str,
            batch_identity: &str,
            invocation_identity: &str,
            gate_projection: &TensorView<'_, Element>,
        ) -> Result<(), OperatorError>;

        /// Consumes the exact gate projection from one matching SiLU forward invocation.
        fn consume_silu<Element: KernelStorage>(
            &mut self,
            parameter_generation_id: &str,
            batch_identity: &str,
            invocation_identity: &str,
            gate_projection: &TensorView<'_, Element>,
        ) -> Result<(), OperatorError>;

        /// Records both values retained by one successful SwiGLU forward invocation.
        fn record_swiglu<Element: KernelStorage>(
            &mut self,
            parameter_generation_id: &str,
            batch_identity: &str,
            invocation_identity: &str,
            up_projection: &TensorView<'_, Element>,
            gate_projection: &TensorView<'_, Element>,
        ) -> Result<(), OperatorError>;

        /// Consumes both exact values from one matching SwiGLU forward invocation.
        fn consume_swiglu<Element: KernelStorage>(
            &mut self,
            parameter_generation_id: &str,
            batch_identity: &str,
            invocation_identity: &str,
            up_projection: &TensorView<'_, Element>,
            gate_projection: &TensorView<'_, Element>,
        ) -> Result<(), OperatorError>;
    }
}

/// Narrow semantic port through which graph kernels use an engine-owned activation cache.
///
/// The lifecycle operations belong to a crate-private supertrait, so external callers can pass
/// an engine cache to public kernel wrappers but cannot forge cache records or consumption.
pub trait ActivationCachePort: sealed::Sealed {}

/// Immutable call context binding one cache use to generation, batch, and invocation identities.
///
/// This context allocates nothing and owns no cache state. It only bundles one temporary mutable
/// cache borrow with the three immutable identities validated by the engine-owned implementation.
pub struct ActivationCacheInvocation<'cache, Cache: ActivationCachePort> {
    activation_cache: &'cache mut Cache,
    parameter_generation_id: &'cache str,
    batch_identity: &'cache str,
    invocation_identity: &'cache str,
}

impl<'cache, Cache: ActivationCachePort> ActivationCacheInvocation<'cache, Cache> {
    /// Binds one forward or backward wrapper call to its authenticated cache identities.
    #[must_use]
    pub const fn new(
        activation_cache: &'cache mut Cache,
        parameter_generation_id: &'cache str,
        batch_identity: &'cache str,
        invocation_identity: &'cache str,
    ) -> Self {
        Self {
            activation_cache,
            parameter_generation_id,
            batch_identity,
            invocation_identity,
        }
    }

    pub(crate) fn into_parts(self) -> (&'cache mut Cache, &'cache str, &'cache str, &'cache str) {
        (
            self.activation_cache,
            self.parameter_generation_id,
            self.batch_identity,
            self.invocation_identity,
        )
    }
}
